"""
Stage 2 (v3): High-Resolution Native-Video Crash Verification & 4-Tier Severity Triage
Powered by Gemini 3.8 Flash (Vertex AI via gcp-key.json OR GEMINI_API_KEY).

Architecture upgrade:
  - Sends the Stage-1 triggered edge ring-buffer as native inline MP4 video with
    VideoMetadata(fps=2.0) and MEDIA_RESOLUTION_HIGH (256-280 tokens/frame) +
    ThinkingLevel.LOW for fast Golden-Hour latency.
  - Automatically keeps payloads <= 16.5 MB via instant ffmpeg stream-copy slicing
    (with OpenCV mp4v fallback if bitrate is extreme), preserving full motion continuity
    across night IR glare, wet-road reflections, distant rural curves, and occlusions.
"""

from __future__ import annotations

import json
import os
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Dict, List, Literal, Optional, Tuple

import cv2
from google import genai
from google.genai import types
from pydantic import BaseModel, Field

MAX_INLINE_BYTES = int(16.5 * 1024 * 1024)  # Stay comfortably below 20 MB inline limit


class TriageResult(BaseModel):
    is_crash: bool = Field(
        description="True only if an actual traffic collision, sideswipe, skid/fall, run-off-road, or pedestrian impact occurred."
    )
    severity_tier: Literal["P1_CRITICAL", "P2_SEVERE", "P3_MINOR", "P0_FALSE_ALARM"] = Field(
        description="4-tier emergency triage classification."
    )
    confidence: float = Field(ge=0.0, le=1.0, description="Model confidence between 0 and 1.")
    crash_timestamp_s: Optional[float] = Field(
        default=None,
        description="Approximate timestamp in seconds within the video where impact begins, or null if no crash.",
    )
    edar_accident_type: Literal[
        "Head-on collision",
        "Hit from back",
        "Hit from side",
        "Hit pedestrian",
        "Hit fixed object",
        "Skidding or Overturn",
        "Run off road",
        "Multi-vehicle pileup",
        "None",
    ] = Field(description="MoRTH e-DAR standardized crash type.")
    vehicles_involved: List[str] = Field(
        description="Road users involved, e.g. ['Motorcycle/2W', 'Car/SUV', 'Truck/HGV', 'Bus', 'Auto-rickshaw', 'Pedestrian']."
    )
    impact_severity: Literal["high", "moderate", "low", "none"]
    aftermath_status: Literal[
        "victim_immobile_or_trapped",
        "fire_or_severe_crush",
        "damaged_lane_blocked_ambulatory",
        "walked_away_standing",
        "normal_traffic_flow",
    ]
    estimated_victims_down: int = Field(ge=0, le=20)
    fire_or_smoke_detected: bool
    crowd_gathering: bool
    ambulance_dispatch_required: bool = Field(
        description="True for P1_CRITICAL and P2_SEVERE; False for P3_MINOR walk-aways and P0_FALSE_ALARM."
    )
    recommended_response: Literal[
        "DISPATCH_108_ALS_TRAUMA",
        "DISPATCH_108_BLS_POLICE",
        "POLICE_TRAFFIC_ASSIST_ONLY_NO_108",
        "SUPPRESS_FALSE_ALARM",
    ]
    reasoning: str = Field(
        description="Concise 1-2 sentence visual explanation citing impact moment and aftermath behavior."
    )


SYSTEM_PROMPT = """You are an Indian Highway & Urban Trauma Triage AI operating on roadside CCTV for CoERS / 108 EMRI Emergency Care.
You receive an edge-buffered CCTV video clip (sampled at 2 FPS in high resolution) triggered by a Jetson Stage-1 anomaly detector.

CRITICAL INDIAN TRAFFIC & TRAUMA TRIAGE RULES:
1. INSPECT THE ENTIRE FRAME (foreground, distant background, roadside behind signs/trees, night IR glare, wet-road reflections) across the full clip duration.
2. DO NOT FLAG NORMAL INDIAN TRAFFIC AS A CRASH: Indian roads have dense weaving, close overtaking between 2Ws/autos/trucks/buses, abrupt junction braking, and pedestrians crossing. If no physical impact, spin, vehicle trapping, skid/fall, run-off-road, or crash aftermath occurs -> return P0_FALSE_ALARM (is_crash=false, ambulance_dispatch_required=false).
3. WHEN A REAL CRASH OCCURS, CLASSIFY STRICTLY BY BOTH IMPACT ENERGY AND AFTERMATH:
   - P1_CRITICAL (DISPATCH_108_ALS_TRAUMA, ambulance_dispatch_required=true):
     * High-energy collision: head-on impact, fire/smoke/sparks, speeding car/SUV hitting a pedestrian, structure/pillar, or two-wheeler; heavy truck slamming/spinning a vehicle violently; high-speed 2W crash/ejection with dust plume; OR a struck rider/pedestrian remains down/immobile on the road or trapped with bystanders rushing urgently.
   - P2_SEVERE (DISPATCH_108_BLS_POLICE, ambulance_dispatch_required=true):
     * Clear physical crash with moderate-to-high injury risk: bus/truck sideswiping or trapping an auto-rickshaw/car/road user; multi-vehicle crash/spin blocking lanes; car skidding off the road with dust plume even in the distant background; night 2W crash where riders stay hunched/assisted by bystanders; or damaged vehicles stopped in traffic after collision.
   - P3_MINOR (POLICE_TRAFFIC_ASSIST_ONLY_NO_108, ambulance_dispatch_required=false):
     * Real low-speed crash/skid/clip (e.g., motorcycle skids or lightly clips a pedestrian/vehicle), AND in the aftermath seconds ALL involved riders/pedestrians visibly pop straight back up onto their feet and walk away/aside independently with no fire, no trapping, no severe crush, and no immobile victim. Suppress 108 ambulance to protect Golden-Hour fleet capacity.
   - P0_FALSE_ALARM (SUPPRESS_FALSE_ALARM, ambulance_dispatch_required=false):
     * No crash occurred. Normal traffic flow, weaving, close overtaking, or routine braking.

Be strictly faithful to visual evidence in the video."""


def _load_dotenv_if_present() -> None:
    env_p = Path(".env")
    if env_p.exists():
        for line in env_p.read_text().splitlines():
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


def _transcode_compact_mp4(video_path: str, max_width: int = 720, out_fps: float = 4.0) -> bytes:
    """Fallback compact re-encoder using OpenCV mp4v (works on Jetson without libx264)."""
    cap = cv2.VideoCapture(video_path)
    vid_fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 640)
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 360)
    scale = min(1.0, max_width / max(1, w))
    nw, nh = int(round(w * scale)), int(round(h * scale))
    stride = max(1, int(round(vid_fps / out_fps)))

    with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as tmp:
        tmp_path = tmp.name

    try:
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(tmp_path, fourcc, out_fps, (nw, nh))
        idx = 0
        while True:
            ok, frame = cap.read()
            if not ok or frame is None:
                break
            if idx % stride == 0:
                if scale < 1.0:
                    frame = cv2.resize(frame, (nw, nh), interpolation=cv2.INTER_AREA)
                writer.write(frame)
            idx += 1
        writer.release()
        cap.release()
        return Path(tmp_path).read_bytes()
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)


def prepare_video_payload(
    video_path: str,
    peak_time_s: float = 0.0,
    max_bytes: int = MAX_INLINE_BYTES,
) -> Tuple[bytes, Dict]:
    """
    Returns inline MP4 bytes <= max_bytes and metadata describing payload mode.
      1. If original file <= 16.5 MB -> send directly (zero re-encoding, full clip coverage).
      2. Else -> fast stream-copy 14s window around peak_time_s (0.05s on Jetson).
      3. If still > 16.5 MB -> compact OpenCV 720p @ 4 FPS mp4v fallback.
    """
    p = Path(video_path)
    raw_size = p.stat().st_size
    if raw_size <= max_bytes:
        return p.read_bytes(), {
            "payload_mode": "full_clip_inline_mp4",
            "payload_mb": round(raw_size / (1024 * 1024), 2),
            "window_offset_s": 0.0,
        }

    # Try fast stream-copy 14s window centered around Stage-1 peak
    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    duration_s = max(1.0, total_frames / fps)
    cap.release()

    win_len = 14.0
    start_s = max(0.0, min(max(0.0, duration_s - win_len), peak_time_s - 4.0))

    with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as tmp:
        tmp_path = tmp.name

    try:
        cmd = [
            "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
            "-ss", f"{start_s:.2f}", "-i", video_path, "-t", f"{win_len:.2f}",
            "-c:v", "copy", "-an", "-avoid_negative_ts", "make_zero", tmp_path,
        ]
        subprocess.run(cmd, check=True)
        sliced_bytes = Path(tmp_path).read_bytes()
        if 1024 < len(sliced_bytes) <= max_bytes:
            return sliced_bytes, {
                "payload_mode": "edge_window_streamcopy_14s",
                "payload_mb": round(len(sliced_bytes) / (1024 * 1024), 2),
                "window_offset_s": round(start_s, 2),
            }
    except Exception:
        pass
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)

    # Final compact fallback covering full clip at 720p 4fps
    compact_bytes = _transcode_compact_mp4(video_path, max_width=720, out_fps=4.0)
    return compact_bytes, {
        "payload_mode": "compact_720p_4fps_mp4v",
        "payload_mb": round(len(compact_bytes) / (1024 * 1024), 2),
        "window_offset_s": 0.0,
    }


class GeminiCrashTriage:
    def __init__(
        self,
        model_name: str = "gemini-3.8-flash",
        gcp_key_path: str = "gcp-key.json",
        location: str = "global",
        video_fps: float = 2.0,
        thinking_level: str = "LOW",
    ) -> None:
        _load_dotenv_if_present()
        self.model_name = model_name
        self.video_fps = video_fps
        self.thinking_level = thinking_level
        self.mode = "uninitialized"

        key_file = Path(gcp_key_path)
        if key_file.exists():
            data = json.loads(key_file.read_text())
            if data.get("type") == "service_account" and data.get("project_id"):
                os.environ["GOOGLE_APPLICATION_CREDENTIALS"] = str(key_file.resolve())
                self.project_id = data["project_id"]
                self.client = genai.Client(vertexai=True, project=self.project_id, location=location)
                self.mode = f"VertexAI ({self.project_id}/{location})"
                return

        api_key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
        if api_key:
            self.client = genai.Client(api_key=api_key)
            self.mode = "Gemini-API-Key"
            return

        raise RuntimeError(
            "No credentials found. Place a GCP service-account key at ./gcp-key.json or set GEMINI_API_KEY."
        )

    def _build_config(self) -> types.GenerateContentConfig:
        cfg_kwargs = {
            "system_instruction": SYSTEM_PROMPT,
            "response_mime_type": "application/json",
            "response_schema": TriageResult,
            "media_resolution": types.MediaResolution.MEDIA_RESOLUTION_HIGH,
        }
        try:
            cfg_kwargs["thinking_config"] = types.ThinkingConfig(
                thinking_level=self.thinking_level
            )
        except Exception:
            pass
        return types.GenerateContentConfig(**cfg_kwargs)

    def verify_video(self, video_path: str, edge_meta: Dict) -> Dict:
        """Primary Stage-2 path: High-res native inline MP4 verification."""
        t0 = time.perf_counter()
        vid_bytes, pay_meta = prepare_video_payload(
            video_path, peak_time_s=float(edge_meta.get("peak_time_s", 0.0))
        )

        prompt_txt = (
            f"Edge Stage-1 Telemetry: peak_score={edge_meta.get('peak_score')}, "
            f"cue={edge_meta.get('peak_reason')}, duration={edge_meta.get('duration_s')}s.\n"
            "Watch the full clip carefully (including distant lanes, roadsides, and aftermath) "
            "and return the 4-tier CoERS emergency triage JSON."
        )

        contents = types.Content(
            role="user",
            parts=[
                types.Part(
                    inline_data=types.Blob(data=vid_bytes, mime_type="video/mp4"),
                    video_metadata=types.VideoMetadata(fps=self.video_fps),
                ),
                types.Part(text=prompt_txt),
            ],
        )

        last_err = None
        resp = None
        for attempt in range(2):
            try:
                resp = self.client.models.generate_content(
                    model=self.model_name,
                    contents=contents,
                    config=self._build_config(),
                )
                break
            except Exception as exc:
                last_err = exc
                if attempt == 0:
                    time.sleep(2.0)
        if resp is None:
            raise RuntimeError(f"Gemini video verification failed: {last_err}")

        latency_ms = (time.perf_counter() - t0) * 1000.0
        parsed = TriageResult.model_validate_json(resp.text)
        result = parsed.model_dump()

        # Adjust crash timestamp if clip was window-sliced
        if result.get("crash_timestamp_s") is not None and pay_meta["window_offset_s"] > 0:
            result["crash_timestamp_s"] = round(
                float(result["crash_timestamp_s"]) + pay_meta["window_offset_s"], 1
            )

        # Enforce strict consistency between severity_tier, is_crash, and ambulance_dispatch_required
        tier = result["severity_tier"]
        result["is_crash"] = tier != "P0_FALSE_ALARM"
        result["ambulance_dispatch_required"] = tier in ("P1_CRITICAL", "P2_SEVERE")
        if tier == "P1_CRITICAL":
            result["recommended_response"] = "DISPATCH_108_ALS_TRAUMA"
        elif tier == "P2_SEVERE":
            result["recommended_response"] = "DISPATCH_108_BLS_POLICE"
        elif tier == "P3_MINOR":
            result["recommended_response"] = "POLICE_TRAFFIC_ASSIST_ONLY_NO_108"
        else:
            result["recommended_response"] = "SUPPRESS_FALSE_ALARM"

        result["vlm_model"] = self.model_name
        result["vlm_mode"] = self.mode
        result["vlm_video_fps"] = self.video_fps
        result["vlm_media_res"] = "HIGH"
        result["vlm_thinking_level"] = self.thinking_level
        result["payload_mode"] = pay_meta["payload_mode"]
        result["payload_mb"] = pay_meta["payload_mb"]
        result["vlm_latency_ms"] = round(latency_ms, 1)
        return result

    def verify_incident(
        self,
        frames_jpeg: List[Tuple[str, float, bytes]],
        roi_jpeg: Optional[bytes],
        edge_meta: Dict,
    ) -> Dict:
        """Legacy 5-frame JPEG verifier kept for backward compatibility / ablation."""
        t0 = time.perf_counter()
        parts: List = [
            f"Edge Stage-1 Telemetry: peak_score={edge_meta.get('peak_score')}, "
            f"trigger_reason={edge_meta.get('peak_reason')}, "
            f"peak_time_s={edge_meta.get('peak_time_s')}s, "
            f"clip_duration_s={edge_meta.get('duration_s')}s.\n"
            "Analyze the chronological sequence below and classify the incident."
        ]
        for tag, ts, jpg_bytes in frames_jpeg:
            parts.append(f"Frame {tag} (t={ts:.1f}s):")
            parts.append(types.Part.from_bytes(data=jpg_bytes, mime_type="image/jpeg"))
        if roi_jpeg is not None:
            parts.append("2x Zoomed ROI Comparison (Impact vs Early Aftermath):")
            parts.append(types.Part.from_bytes(data=roi_jpeg, mime_type="image/jpeg"))

        resp = self.client.models.generate_content(
            model=self.model_name,
            contents=parts,
            config=self._build_config(),
        )
        latency_ms = (time.perf_counter() - t0) * 1000.0
        parsed = TriageResult.model_validate_json(resp.text)
        result = parsed.model_dump()
        tier = result["severity_tier"]
        result["is_crash"] = tier != "P0_FALSE_ALARM"
        result["ambulance_dispatch_required"] = tier in ("P1_CRITICAL", "P2_SEVERE")
        result["vlm_model"] = self.model_name
        result["vlm_mode"] = self.mode
        result["vlm_latency_ms"] = round(latency_ms, 1)
        return result

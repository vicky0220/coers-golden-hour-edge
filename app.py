"""
Headless FastAPI Command Deck Server for Jetson Orin Nano (http://192.168.0.103:8000)
"""

from __future__ import annotations

import base64
import json
import threading
import time
from pathlib import Path
from typing import Dict, Optional

import cv2
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles

from dispatch_router import build_dispatch_packet
from edge_detector import (
    KinematicCrashAnalyzer,
    annotate_frame,
    extract_temporal_evidence,
    load_edge_detector,
    scan_video_edge,
)
from vlm_triage import GeminiCrashTriage

app = FastAPI(title="CoERS Golden-Hour Edge Command Deck")
app.mount("/static", StaticFiles(directory="static"), name="static")

_lock = threading.Lock()
_detector = load_edge_detector()
try:
    _vlm: Optional[GeminiCrashTriage] = GeminiCrashTriage(
        model_name="gemini-3.8-flash",
        video_fps=2.0,
        thinking_level="LOW",
    )
    _vlm_error = None
except Exception as exc:
    _vlm = None
    _vlm_error = str(exc)

UPLOAD_DIR = Path("outputs/uploads")
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)


def _load_gt() -> list[Dict]:
    p = Path("data/ground_truth.json")
    return json.loads(p.read_text()) if p.exists() else []


@app.get("/")
def index():
    return FileResponse("static/index.html", headers={"Cache-Control": "no-store"})


@app.get("/api/status")
def status():
    return {
        "edge_backend": _detector.backend_name,
        "vlm_ready": _vlm is not None,
        "vlm_mode": f"{_vlm.mode} | MP4@2fps HIGH-RES" if _vlm else None,
        "vlm_model": _vlm.model_name if _vlm else None,
        "vlm_error": _vlm_error,
        "clips_count": len(_load_gt()),
    }


@app.get("/api/clips")
def list_clips():
    return _load_gt()


@app.get("/api/benchmark")
def get_benchmark():
    p = Path("outputs/benchmark_report.json")
    if not p.exists():
        return {"available": False}
    return {"available": True, "report": json.loads(p.read_text())}


@app.post("/api/analyze/{clip_id}")
def analyze_clip(clip_id: str, threshold: float = 0.42, force_vlm: bool = False):
    gt = {g["clip_id"]: g for g in _load_gt()}
    if clip_id in gt:
        fpath = gt[clip_id]["file"]
        cond = gt[clip_id]["condition"]
        gt_tier = gt[clip_id]["ground_truth_tier"]
    else:
        up = UPLOAD_DIR / clip_id
        if not up.exists():
            raise HTTPException(status_code=404, detail=f"Clip not found: {clip_id}")
        fpath = str(up)
        cond = "day"
        gt_tier = "CUSTOM_UPLOAD"

    # Per-frame lock sharing keeps MJPEG stream responsive while scanning
    edge_res = scan_video_edge(
        fpath, _detector, sample_fps=6.0, trigger_threshold=threshold, infer_lock=_lock
    )

    if _vlm is not None and (edge_res["triggered"] or force_vlm):
        triage_res = _vlm.verify_video(fpath, edge_res)
    else:
        triage_res = {
            "is_crash": False,
            "severity_tier": "P0_FALSE_ALARM",
            "confidence": round(1.0 - edge_res["peak_score"], 2),
            "crash_timestamp_s": None,
            "edar_accident_type": "None",
            "vehicles_involved": [],
            "impact_severity": "none",
            "aftermath_status": "normal_traffic_flow",
            "estimated_victims_down": 0,
            "fire_or_smoke_detected": False,
            "crowd_gathering": False,
            "ambulance_dispatch_required": False,
            "recommended_response": "SUPPRESS_FALSE_ALARM",
            "reasoning": "Filtered at Edge Stage 1 (below shock threshold; zero cloud bandwidth used)."
            if _vlm is not None
            else f"VLM unavailable ({_vlm_error})",
            "vlm_latency_ms": 0.0,
        }

    # Anchor snapshots to VLM's exact impact second when detected.
    # If VLM impact second differs by > 1.2s from Stage-1 peak, let extract_temporal_evidence
    # auto-center the 2x ROI zoom on the actual impact region instead of a stale ROI.
    vlm_ts = triage_res.get("crash_timestamp_s")
    if vlm_ts is not None:
        anchor_t = float(vlm_ts)
        roi_for_zoom = (
            edge_res["peak_roi"]
            if abs(anchor_t - float(edge_res["peak_time_s"])) <= 1.2
            else None
        )
    else:
        anchor_t = float(edge_res["peak_time_s"])
        roi_for_zoom = edge_res["peak_roi"]

    ev = extract_temporal_evidence(
        fpath, anchor_t, roi_bbox=roi_for_zoom, max_width=960, stamp_header=False
    )
    dispatch_pkt = build_dispatch_packet(clip_id, cond, edge_res, triage_res)

    evidence_b64 = [
        {
            "label": label,
            "t": round(ts, 1),
            "jpg_b64": base64.b64encode(raw).decode("ascii"),
        }
        for label, ts, raw in ev["frames_jpeg"]
    ]
    roi_b64 = base64.b64encode(ev["roi_jpeg"]).decode("ascii") if ev["roi_jpeg"] else None

    return JSONResponse(
        {
            "clip_id": clip_id,
            "ground_truth_tier": gt_tier,
            "condition": cond,
            "edge": edge_res,
            "triage": triage_res,
            "dispatch": dispatch_pkt,
            "evidence_strip": evidence_b64,
            "roi_zoom_b64": roi_b64,
        }
    )


@app.post("/api/upload")
async def upload_clip(file: UploadFile = File(...)):
    safe_name = Path(file.filename or "custom.mp4").name.replace(" ", "_")
    dst = UPLOAD_DIR / safe_name
    dst.write_bytes(await file.read())
    return {"clip_id": safe_name, "saved": str(dst)}


@app.get("/stream/{clip_id}")
def stream_clip(clip_id: str, threshold: float = 0.42):
    gt = {g["clip_id"]: g for g in _load_gt()}
    if clip_id in gt:
        fpath = gt[clip_id]["file"]
    else:
        up = UPLOAD_DIR / clip_id
        if not up.exists():
            raise HTTPException(status_code=404, detail="Clip not found")
        fpath = str(up)

    def gen():
        cap = cv2.VideoCapture(fpath)
        vid_fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 640)
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 360)
        stride = max(1, int(round(vid_fps / 10.0)))
        analyzer = KinematicCrashAnalyzer(w, h, sample_fps=vid_fps / stride)

        idx = 0
        last_tracks, last_score, peak_score, last_ms = [], 0.0, 0.0, 16.0
        try:
            while True:
                ok, frame = cap.read()
                if not ok or frame is None:
                    break
                if idx % stride == 0:
                    with _lock:
                        dets, last_ms = _detector.detect(frame)
                    res = analyzer.step(frame, dets)
                    last_tracks = res["tracks"]
                    last_score = res["score"]
                    if idx >= stride * 2 and last_score > peak_score:
                        peak_score = last_score
                vis = annotate_frame(
                    frame, last_tracks, last_score, peak_score, threshold, last_ms, _detector.backend_name
                )
                if vis.shape[1] > 900:
                    scale = 900.0 / vis.shape[1]
                    vis = cv2.resize(vis, (900, int(vis.shape[0] * scale)))
                ok_enc, buf = cv2.imencode(".jpg", vis, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
                if ok_enc:
                    yield b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + buf.tobytes() + b"\r\n"
                idx += 1
                time.sleep(0.03)
        finally:
            cap.release()

    return StreamingResponse(gen(), media_type="multipart/x-mixed-replace; boundary=frame")

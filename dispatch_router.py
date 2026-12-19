"""
Stage 3: MoRTH e-DAR Auto-Fill + 108 EMRI / Level-1 Trauma Hospital Router + Edge Privacy Blur
"""

from __future__ import annotations

import json
import math
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Dict, List, Optional

import cv2
import numpy as np

IST = timezone(timedelta(hours=5, minutes=30))

# Realistic NH-48 / Chennai corridor camera nodes for demo geocoding
DEFAULT_CAMERA_NODES = {
    "day": {"camera_id": "NH48-TN-CAM-04", "location": "NH-48 Porur Bypass Flyover, Chennai", "lat": 13.0365, "lon": 80.1565},
    "night": {"camera_id": "NH48-TN-CAM-11", "location": "NH-48 Poonamallee Outer Ring Rd, Chennai", "lat": 13.0472, "lon": 80.0954},
    "rural": {"camera_id": "NH48-TN-CAM-19", "location": "NH-48 Sriperumbudur - Thandalam Stretch", "lat": 13.0082, "lon": 79.9874},
    "rain": {"camera_id": "NH48-TN-CAM-07", "location": "NH-48 Guindy - Kathipara Wet Junction", "lat": 13.0074, "lon": 80.2063},
}


def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    r = 6371.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = math.radians(lat2 - lat1)
    dl = math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * r * math.asin(math.sqrt(a))


def load_hospitals(path: str = "data/hospitals_tn.json") -> List[Dict]:
    p = Path(path)
    if not p.exists():
        return []
    return json.loads(p.read_text())


def select_trauma_hospital(lat: float, lon: float, severity_tier: str, hospitals: List[Dict]) -> Optional[Dict]:
    if not hospitals or severity_tier not in ("P1_CRITICAL", "P2_SEVERE"):
        return None

    candidates = []
    for h in hospitals:
        dist_km = haversine_km(lat, lon, h["lat"], h["lon"])
        # For P1_CRITICAL prioritize Level-1 ALS trauma centres even if slightly farther
        level1_bonus = 0.0 if (severity_tier == "P1_CRITICAL" and h.get("als_ready")) else (6.0 if severity_tier == "P1_CRITICAL" else 0.0)
        eta_min = max(3, int(round((dist_km / 34.0) * 60.0 + 2.0)))  # ~34 km/h avg Indian urban/highway 108 speed
        candidates.append((dist_km + level1_bonus, dist_km, eta_min, h))

    candidates.sort(key=lambda x: x[0])
    _, dist_km, eta_min, best = candidates[0]
    return {
        **best,
        "distance_km": round(dist_km, 2),
        "estimated_ambulance_eta_min": eta_min,
    }


def build_dispatch_packet(
    clip_id: str,
    condition: str,
    edge_result: Dict,
    triage_result: Dict,
    hospitals_path: str = "data/hospitals_tn.json",
) -> Dict:
    now_ist = datetime.now(IST)
    cam = DEFAULT_CAMERA_NODES.get(condition, DEFAULT_CAMERA_NODES["day"])
    tier = triage_result["severity_tier"]
    hospitals = load_hospitals(hospitals_path)
    assigned_hospital = select_trauma_hospital(cam["lat"], cam["lon"], tier, hospitals)

    # Golden Hour impact estimation (manual 108 call discovery averages ~8–12 min in rural/night corridors)
    total_detect_s = round((edge_result.get("mean_infer_ms", 15.0) / 1000.0) + (triage_result.get("vlm_latency_ms", 1500.0) / 1000.0) + 4.5, 1)

    packet = {
        "incident_id": f"COERS-{now_ist.strftime('%Y%m%d-%H%M%S')}-{uuid.uuid4().hex[:4].upper()}",
        "timestamp_ist": now_ist.isoformat(),
        "clip_id": clip_id,
        "camera_node": cam,
        "triage": {
            "severity_tier": tier,
            "recommended_response": triage_result["recommended_response"],
            "ambulance_dispatched": triage_result["ambulance_dispatch_required"],
            "confidence": triage_result["confidence"],
            "reasoning": triage_result["reasoning"],
        },
        "edar_prefill": {
            "accident_type": triage_result["edar_accident_type"],
            "vehicles_involved": triage_result["vehicles_involved"],
            "estimated_victims_down": triage_result["estimated_victims_down"],
            "fire_or_smoke": triage_result["fire_or_smoke_detected"],
            "aftermath_status": triage_result["aftermath_status"],
            "road_condition_tag": condition,
            "gps_lat": cam["lat"],
            "gps_lon": cam["lon"],
        },
        "hospital_routing": assigned_hospital,
        "golden_hour_telemetry": {
            "edge_backend": edge_result.get("backend"),
            "edge_infer_ms": edge_result.get("mean_infer_ms"),
            "vlm_latency_ms": triage_result.get("vlm_latency_ms"),
            "detection_to_dispatch_s": total_detect_s,
            "baseline_bystander_call_delay_min": 8.5,
            "pmjay_cashless_preauth_triggered": bool(assigned_hospital and assigned_hospital.get("cashless_pmjay")),
        },
        "privacy_compliance": {
            "standard": "DPDP Act 2023 Edge-First Privacy",
            "pii_stored": False,
            "evidence_redaction": "Person heads and lower-vehicle plate regions blurred prior to archival",
        },
    }
    return packet


def redact_evidence_frame(frame: np.ndarray, tracks: List[Dict]) -> np.ndarray:
    """Apply fast edge privacy blur on person head regions & lower vehicle plate regions."""
    out = frame.copy()
    h, w = out.shape[:2]
    for tr in tracks:
        x1, y1, x2, y2 = [int(v) for v in tr["bbox"]]
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(w, x2), min(h, y2)
        bw, bh = x2 - x1, y2 - y1
        if bw < 12 or bh < 12:
            continue
        if tr["cls_id"] == 0:
            # Blur upper 35% of person bbox (face/head)
            by2 = min(h, y1 + max(10, int(bh * 0.35)))
            roi = out[y1:by2, x1:x2]
            if roi.size > 0:
                out[y1:by2, x1:x2] = cv2.GaussianBlur(roi, (19, 19), 0)
        elif tr["cls_id"] in (2, 3, 5, 7):
            # Blur lower-middle band (license plate region)
            by1 = max(0, y1 + int(bh * 0.62))
            by2 = min(h, y1 + int(bh * 0.92))
            bx1 = max(0, x1 + int(bw * 0.2))
            bx2 = min(w, x2 - int(bw * 0.2))
            roi = out[by1:by2, bx1:bx2]
            if roi.size > 0:
                out[by1:by2, bx1:bx2] = cv2.GaussianBlur(roi, (15, 15), 0)
    return out

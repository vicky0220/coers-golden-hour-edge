"""
Stage 1 (v4): Calibrated Edge Crash Candidate Detector
Jetson Orin Nano TensorRT 11.4.1 (ctypes libcudart) + OpenCV DNN ONNX CPU Fallback.

Upgrades in v4:
  1. Fixes motorcycle-as-car misclassifications on fallen/angled Indian 2Ws via:
     - Per-anchor road-class score arbitration (prefers motorcycle over low-conf car
       on small/horizontal silhouettes when motorcycle score is competitive).
     - Rider-overlap disambiguation (small low-conf car beneath a person -> motorcycle).
     - Per-track temporal majority voting so a tracked 2W doesn't flip to car mid-crash.
  2. Impact-centered ROI zoom: if VLM's exact crash timestamp differs from Stage 1's peak
     timestamp, computes a localized T-2s vs T0..T+3s motion-energy box so the 2x ROI zoom
     always frames the actual impact rather than stale dust/background.
  3. Clean pill-labeled HUD with peak-hold shock meter & crisp 960px clickable snapshots.
"""

from __future__ import annotations

import ctypes
import math
import threading
import time
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

ROAD_CLASSES = {
    0: "person",
    1: "bicycle",
    2: "car",
    3: "motorcycle",
    5: "bus",
    7: "truck",
    8: "auto-rickshaw",  # Indian 3-wheeler refinement (absent in COCO-80)
}
MOTOR_VEHICLES = {2, 3, 5, 7, 8}


# ---------------------------------------------------------------------------
# Pure ctypes CUDA Runtime wrapper (aarch64-safe explicit 64-bit argtypes)
# ---------------------------------------------------------------------------
class _CudaRT:
    cudaMemcpyHostToDevice = 1
    cudaMemcpyDeviceToHost = 2

    def __init__(self) -> None:
        self.lib = ctypes.CDLL("libcudart.so")
        self.lib.cudaMalloc.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_size_t]
        self.lib.cudaMalloc.restype = ctypes.c_int

        self.lib.cudaFree.argtypes = [ctypes.c_void_p]
        self.lib.cudaFree.restype = ctypes.c_int

        self.lib.cudaMemcpyAsync.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_size_t,
            ctypes.c_int,
            ctypes.c_void_p,
        ]
        self.lib.cudaMemcpyAsync.restype = ctypes.c_int

        self.lib.cudaStreamCreate.argtypes = [ctypes.POINTER(ctypes.c_void_p)]
        self.lib.cudaStreamCreate.restype = ctypes.c_int

        self.lib.cudaStreamSynchronize.argtypes = [ctypes.c_void_p]
        self.lib.cudaStreamSynchronize.restype = ctypes.c_int

        self.lib.cudaStreamDestroy.argtypes = [ctypes.c_void_p]
        self.lib.cudaStreamDestroy.restype = ctypes.c_int

    def _check(self, err: int, fn: str) -> None:
        if err != 0:
            raise RuntimeError(f"CUDA error {err} in {fn}")

    def malloc(self, nbytes: int) -> ctypes.c_void_p:
        ptr = ctypes.c_void_p()
        self._check(self.lib.cudaMalloc(ctypes.byref(ptr), nbytes), "cudaMalloc")
        return ptr

    def free(self, ptr: ctypes.c_void_p) -> None:
        if ptr and ptr.value:
            self.lib.cudaFree(ptr)

    def create_stream(self) -> ctypes.c_void_p:
        stream = ctypes.c_void_p()
        self._check(self.lib.cudaStreamCreate(ctypes.byref(stream)), "cudaStreamCreate")
        return stream

    def sync_stream(self, stream: ctypes.c_void_p) -> None:
        self._check(self.lib.cudaStreamSynchronize(stream), "cudaStreamSynchronize")

    def destroy_stream(self, stream: ctypes.c_void_p) -> None:
        if stream and stream.value:
            self.lib.cudaStreamDestroy(stream)

    def memcpy_h2d_async(self, dev_ptr: ctypes.c_void_p, host_arr: np.ndarray, stream: ctypes.c_void_p) -> None:
        self._check(
            self.lib.cudaMemcpyAsync(
                dev_ptr,
                ctypes.c_void_p(host_arr.ctypes.data),
                host_arr.nbytes,
                self.cudaMemcpyHostToDevice,
                stream,
            ),
            "cudaMemcpyAsync H2D",
        )

    def memcpy_d2h_async(self, host_arr: np.ndarray, dev_ptr: ctypes.c_void_p, stream: ctypes.c_void_p) -> None:
        self._check(
            self.lib.cudaMemcpyAsync(
                ctypes.c_void_p(host_arr.ctypes.data),
                dev_ptr,
                host_arr.nbytes,
                self.cudaMemcpyDeviceToHost,
                stream,
            ),
            "cudaMemcpyAsync D2H",
        )


def _letterbox(img: np.ndarray, new_size: int = 640) -> Tuple[np.ndarray, float, Tuple[float, float]]:
    h, w = img.shape[:2]
    scale = min(new_size / w, new_size / h)
    nw, nh = int(round(w * scale)), int(round(h * scale))
    resized = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
    pad_w = (new_size - nw) / 2.0
    pad_h = (new_size - nh) / 2.0
    top, bottom = int(round(pad_h - 0.1)), int(round(pad_h + 0.1))
    left, right = int(round(pad_w - 0.1)), int(round(pad_w + 0.1))
    padded = cv2.copyMakeBorder(resized, top, bottom, left, right, cv2.BORDER_CONSTANT, value=(114, 114, 114))
    rgb = cv2.cvtColor(padded, cv2.COLOR_BGR2RGB)
    chw = np.transpose(rgb, (2, 0, 1)).astype(np.float32) * (1.0 / 255.0)
    return np.ascontiguousarray(chw[None, ...]), scale, (left, top)


def _bbox_iou(a: List[float], b: List[float]) -> float:
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0:
        return 0.0
    area_a = max(1.0, (a[2] - a[0]) * (a[3] - a[1]))
    area_b = max(1.0, (b[2] - b[0]) * (b[3] - b[1]))
    return inter / (area_a + area_b - inter)



def _is_indian_auto_rickshaw(
    frame_bgr: np.ndarray,
    bbox: List[float],
    orig_cls_id: int,
    conf: float,
    area_frac: float,
) -> bool:
    """
    COCO-80 has no auto-rickshaw class, so YOLO11n maps Indian 3-wheelers onto
    car / truck / motorcycle depending on viewing angle.
    This lightweight (<0.2 ms) HSV two-tone + geometry check identifies standard
    Indian yellow/black and green/yellow auto-rickshaws without touching:
      - monochrome Night-IR frames (low saturation -> returns False safely)
      - white/dark/silver passenger cars or full-size buses
      - narrow motorcycles without a dark canopy roof
    """
    # Only refine vehicle classes that COCO confuses with auto-rickshaws
    if orig_cls_id not in (2, 3, 7) and not (orig_cls_id == 5 and conf < 0.42):
        return False
    # Reasonable auto-rickshaw frame coverage (reject tiny distant specks & huge sheds)
    if area_frac < 0.0045 or area_frac > 0.16:
        return False

    oh, ow = frame_bgr.shape[:2]
    x1 = max(0, min(ow - 1, int(bbox[0])))
    y1 = max(0, min(oh - 1, int(bbox[1])))
    x2 = max(x1 + 1, min(ow, int(bbox[2])))
    y2 = max(y1 + 1, min(oh, int(bbox[3])))
    bw, bh = x2 - x1, y2 - y1
    if bw < 22 or bh < 24:
        return False

    ar = bw / float(bh)
    if ar < 0.44 or ar > 1.48:
        return False

    crop = frame_bgr[y1:y2, x1:x2]
    if crop.size == 0:
        return False
    # Downscale large crops for sub-millisecond HSV analysis
    if bw > 96 or bh > 96:
        crop = cv2.resize(crop, (min(96, bw), min(96, bh)), interpolation=cv2.INTER_AREA)

    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    # Skip grayscale / monochrome Night-IR frames
    if float(np.mean(hsv[..., 1])) < 18.0:
        return False

    ch = hsv.shape[0]
    top = hsv[: max(1, int(ch * 0.45)), :]
    bot = hsv[int(ch * 0.38) :, :]

    # OpenCV HSV: yellow/amber H in [13, 36], green H in [38, 86]
    y_bot = float(np.mean((bot[..., 0] >= 13) & (bot[..., 0] <= 36) & (bot[..., 1] >= 65) & (bot[..., 2] >= 70)))
    y_top = float(np.mean((top[..., 0] >= 13) & (top[..., 0] <= 36) & (top[..., 1] >= 65) & (top[..., 2] >= 70)))
    g_bot = float(np.mean((bot[..., 0] >= 38) & (bot[..., 0] <= 86) & (bot[..., 1] >= 65) & (bot[..., 2] >= 55)))
    g_top = float(np.mean((top[..., 0] >= 38) & (top[..., 0] <= 86) & (top[..., 1] >= 65) & (top[..., 2] >= 55)))
    dark_top = float(np.mean((top[..., 2] <= 98) & (top[..., 1] <= 115)))

    # Classic yellow/amber body + dark canvas canopy (AP, TS, TN, KA, MH, GJ)
    if dark_top >= 0.24 and y_bot >= 0.14 and y_bot >= max(0.08, y_top * 1.55):
        return True
    # Green-and-yellow or green-and-black Indian autos (Delhi NCR, KL, KA, TN)
    if (dark_top >= 0.22 or g_top >= 0.24) and (g_bot >= 0.18 and y_bot >= 0.08):
        return True
    return False


def _postprocess_yolo11(
    raw_out: np.ndarray,
    orig_shape: Tuple[int, int],
    scale: float,
    pad: Tuple[float, float],
    conf_thresh: float = 0.28,
    iou_thresh: float = 0.45,
    frame_bgr: Optional[np.ndarray] = None,
) -> List[Dict]:
    """Decode YOLO11 output (1, 84, 8400) with Indian 2W-vs-car disambiguation."""
    preds = raw_out[0] if raw_out.ndim == 3 else raw_out
    if preds.shape[0] == 84:
        preds = preds.T  # (8400, 84)

    boxes_xywh = preds[:, :4]
    cls_scores = preds[:, 4:]
    cls_ids = np.argmax(cls_scores, axis=1)
    confs = cls_scores[np.arange(len(cls_ids)), cls_ids]

    road_mask = np.isin(cls_ids, list(ROAD_CLASSES.keys())) & (confs >= conf_thresh)
    if not np.any(road_mask):
        return []

    boxes_xywh = boxes_xywh[road_mask]
    sel_scores = cls_scores[road_mask]
    cls_ids = cls_ids[road_mask].copy()
    confs = confs[road_mask].copy()

    pad_x, pad_y = pad
    oh, ow = orig_shape
    frame_area = float(max(1, oh * ow))

    cx, cy, bw, bh = boxes_xywh[:, 0], boxes_xywh[:, 1], boxes_xywh[:, 2], boxes_xywh[:, 3]
    x1 = np.clip((cx - bw * 0.5 - pad_x) / scale, 0, ow - 1)
    y1 = np.clip((cy - bh * 0.5 - pad_y) / scale, 0, oh - 1)
    x2 = np.clip((cx + bw * 0.5 - pad_x) / scale, 0, ow - 1)
    y2 = np.clip((cy + bh * 0.5 - pad_y) / scale, 0, oh - 1)

    # Disambiguate COCO YOLO11n false "car" predictions on Indian 2-wheelers / fallen bikes:
    # When a small/medium box wins "car" with low-to-moderate confidence (<0.62) while
    # "motorcycle" (3) or "bicycle" (1) also has meaningful probability, prefer motorcycle.
    box_areas_frac = ((x2 - x1) * (y2 - y1)) / frame_area
    moto_scores = sel_scores[:, 3]
    bike_scores = sel_scores[:, 1]
    two_w_scores = np.maximum(moto_scores, bike_scores)

    reclass_to_moto = (
        (cls_ids == 2)
        & (confs < 0.62)
        & (box_areas_frac < 0.08)
        & (two_w_scores >= 0.12)
        & (two_w_scores >= confs * 0.32)
    )
    cls_ids[reclass_to_moto] = 3
    confs[reclass_to_moto] = np.maximum(confs[reclass_to_moto], two_w_scores[reclass_to_moto])

    # Suppress low-conf fallen-bike false cars and static roadside awning/shed false trucks
    keep = (
        ((cls_ids != 2) | (confs >= 0.36))
        & ((cls_ids != 7) | (confs >= 0.38))
        & ((cls_ids != 5) | (confs >= 0.35))
        & ((box_areas_frac <= 0.12) | (confs >= 0.46))
    )
    if not np.any(keep):
        return []

    x1, y1, x2, y2 = x1[keep], y1[keep], x2[keep], y2[keep]
    cls_ids, confs = cls_ids[keep], confs[keep]
    box_areas_frac = box_areas_frac[keep]

    nms_boxes = np.stack([x1, y1, x2 - x1, y2 - y1], axis=1).tolist()
    idxs = cv2.dnn.NMSBoxes(nms_boxes, confs.tolist(), conf_thresh, iou_thresh)
    if len(idxs) == 0:
        return []

    dets = []
    for i in np.array(idxs).flatten():
        cid = int(cls_ids[i])
        dets.append(
            {
                "bbox": [float(x1[i]), float(y1[i]), float(x2[i]), float(y2[i])],
                "cls_id": cid,
                "label": ROAD_CLASSES[cid],
                "conf": float(confs[i]),
                "area_frac": float(box_areas_frac[i]),
            }
        )

    # Rider-overlap refinement: if a small, low-confidence "car" sits directly beneath/overlapping
    # a "person" (typical Indian rider on scooter/bike), relabel it as motorcycle.
    persons = [d for d in dets if d["cls_id"] == 0]
    for d in dets:
        if d["cls_id"] == 2 and d["conf"] < 0.58 and d["area_frac"] < 0.055:
            bx1, by1, bx2, by2 = d["bbox"]
            for p in persons:
                px1, py1, px2, py2 = p["bbox"]
                pcx = 0.5 * (px1 + px2)
                pcy = 0.5 * (py1 + py2)
                if _bbox_iou(d["bbox"], p["bbox"]) > 0.15 or (
                    bx1 - 12 <= pcx <= bx2 + 12 and by1 - (by2 - by1) * 0.6 <= pcy <= by2
                ):
                    d["cls_id"] = 3
                    d["label"] = "motorcycle"
                    break

    # Indian auto-rickshaw visual refinement (reclassifies yellow/black & green/yellow 3-wheelers)
    if frame_bgr is not None:
        for d in dets:
            if _is_indian_auto_rickshaw(frame_bgr, d["bbox"], d["cls_id"], d["conf"], d["area_frac"]):
                d["cls_id"] = 8
                d["label"] = "auto-rickshaw"

    return dets


class TensorRTYOLODetector:
    def __init__(self, engine_path: str, imgsz: int = 640) -> None:
        import tensorrt as trt

        self.backend_name = f"TensorRT-{trt.__version__}-Native"
        self.imgsz = imgsz
        self.cudart = _CudaRT()
        self.stream = self.cudart.create_stream()

        logger = trt.Logger(trt.Logger.ERROR)
        runtime = trt.Runtime(logger)
        with open(engine_path, "rb") as f:
            self.engine = runtime.deserialize_cuda_engine(f.read())
        if self.engine is None:
            raise RuntimeError(f"Failed to deserialize TensorRT engine: {engine_path}")

        self.context = self.engine.create_execution_context()
        self.input_name = None
        self.output_name = None
        self.dev_buffers: Dict[str, ctypes.c_void_p] = {}
        self.host_outputs: Dict[str, np.ndarray] = {}

        for i in range(self.engine.num_io_tensors):
            name = self.engine.get_tensor_name(i)
            mode = self.engine.get_tensor_mode(name)
            shape = tuple(self.engine.get_tensor_shape(name))
            dtype = np.dtype(trt.nptype(self.engine.get_tensor_dtype(name)))
            nbytes = int(np.prod(shape)) * dtype.itemsize
            dev_ptr = self.cudart.malloc(nbytes)
            self.dev_buffers[name] = dev_ptr
            self.context.set_tensor_address(name, int(dev_ptr.value))
            if mode == trt.TensorIOMode.INPUT:
                self.input_name = name
                self.input_dtype = dtype
            else:
                self.output_name = name
                self.host_outputs[name] = np.empty(shape, dtype=dtype)

    def detect(self, frame: np.ndarray, conf_thresh: float = 0.28) -> Tuple[List[Dict], float]:
        t0 = time.perf_counter()
        inp, scale, pad = _letterbox(frame, self.imgsz)
        if inp.dtype != self.input_dtype:
            inp = np.ascontiguousarray(inp.astype(self.input_dtype))

        self.cudart.memcpy_h2d_async(self.dev_buffers[self.input_name], inp, self.stream)
        self.context.execute_async_v3(int(self.stream.value))
        out_arr = self.host_outputs[self.output_name]
        self.cudart.memcpy_d2h_async(out_arr, self.dev_buffers[self.output_name], self.stream)
        self.cudart.sync_stream(self.stream)

        dets = _postprocess_yolo11(out_arr.astype(np.float32), frame.shape[:2], scale, pad, conf_thresh=conf_thresh, frame_bgr=frame)
        infer_ms = (time.perf_counter() - t0) * 1000.0
        return dets, infer_ms

    def close(self) -> None:
        for ptr in self.dev_buffers.values():
            self.cudart.free(ptr)
        self.dev_buffers.clear()
        self.cudart.destroy_stream(self.stream)

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass


class OpenCVONNXYOLODetector:
    def __init__(self, onnx_path: str, imgsz: int = 640) -> None:
        self.backend_name = f"OpenCV-DNN-ONNX-{cv2.__version__}"
        self.imgsz = imgsz
        self.net = cv2.dnn.readNetFromONNX(onnx_path)
        self.net.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)
        self.net.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)

    def detect(self, frame: np.ndarray, conf_thresh: float = 0.28) -> Tuple[List[Dict], float]:
        t0 = time.perf_counter()
        inp, scale, pad = _letterbox(frame, self.imgsz)
        self.net.setInput(inp)
        out = self.net.forward()
        dets = _postprocess_yolo11(out.astype(np.float32), frame.shape[:2], scale, pad, conf_thresh=conf_thresh, frame_bgr=frame)
        infer_ms = (time.perf_counter() - t0) * 1000.0
        return dets, infer_ms

    def close(self) -> None:
        pass


def load_edge_detector(
    engine_path: str = "models/yolo11n.engine",
    onnx_path: str = "models/yolo11n.onnx",
    force_cpu: bool = False,
):
    if not force_cpu and Path(engine_path).exists():
        try:
            return TensorRTYOLODetector(engine_path)
        except Exception as exc:
            print(f"[WARN] TensorRT init failed ({exc}); falling back to OpenCV DNN ONNX.")
    if Path(onnx_path).exists():
        return OpenCVONNXYOLODetector(onnx_path)
    raise FileNotFoundError(f"Neither {engine_path} nor {onnx_path} found.")


# ---------------------------------------------------------------------------
# Calibrated Kinematic Tracker & Flow-Chaos Analyzer
# ---------------------------------------------------------------------------
def _smooth_01(raw: float, midpoint: float = 2.0) -> float:
    if raw <= 0.0:
        return 0.0
    return float(raw / (raw + midpoint))


@dataclass
class TrackState:
    track_id: int
    cls_id: int
    label: str
    bbox: List[float]
    last_seen_idx: int
    age: int = 1
    cls_votes: List[int] = field(default_factory=list)
    history: List[Tuple[float, float, float, float]] = field(default_factory=list)
    speeds: List[float] = field(default_factory=list)
    angles: List[float] = field(default_factory=list)


class KinematicCrashAnalyzer:
    def __init__(self, frame_w: int, frame_h: int, sample_fps: float = 6.0) -> None:
        self.w = max(1, frame_w)
        self.h = max(1, frame_h)
        self.diag = math.hypot(self.w, self.h)
        self.sample_fps = sample_fps
        self.next_id = 1
        self.tracks: Dict[int, TrackState] = {}
        self.prev_small_gray: Optional[np.ndarray] = None
        self.prev_grid_flow: Optional[np.ndarray] = None
        self.grid_baseline_chaos: Optional[np.ndarray] = None
        self.frame_idx = 0

    def _update_tracks(self, dets: List[Dict]) -> List[TrackState]:
        stale = [tid for tid, t in self.tracks.items() if self.frame_idx - t.last_seen_idx > 6]
        for tid in stale:
            del self.tracks[tid]

        matched_tracks, matched_dets = set(), set()
        active_now: List[TrackState] = []

        pairs = []
        for di, d in enumerate(dets):
            dcx = 0.5 * (d["bbox"][0] + d["bbox"][2])
            dcy = 0.5 * (d["bbox"][1] + d["bbox"][3])
            for tid, tr in self.tracks.items():
                if (d["cls_id"] == 0) != (tr.cls_id == 0):
                    continue
                iou = _bbox_iou(d["bbox"], tr.bbox)
                tcx, tcy = tr.history[-1][0], tr.history[-1][1]
                dist_norm = math.hypot(dcx - tcx, dcy - tcy) / self.diag
                score = iou - 0.6 * dist_norm
                if iou > 0.18 or dist_norm < 0.07:
                    pairs.append((score, di, tid))

        pairs.sort(reverse=True, key=lambda x: x[0])
        for _, di, tid in pairs:
            if di in matched_dets or tid in matched_tracks:
                continue
            matched_dets.add(di)
            matched_tracks.add(tid)
            d = dets[di]
            tr = self.tracks[tid]
            x1, y1, x2, y2 = d["bbox"]
            cx, cy, bw, bh = 0.5 * (x1 + x2), 0.5 * (y1 + y2), max(1.0, x2 - x1), max(1.0, y2 - y1)
            prev_cx, prev_cy = tr.history[-1][0], tr.history[-1][1]
            vx, vy = (cx - prev_cx) / self.diag, (cy - prev_cy) / self.diag
            spd = math.hypot(vx, vy) * self.sample_fps
            ang = math.atan2(vy, vx) if spd > 0.015 else (tr.angles[-1] if tr.angles else 0.0)

            # Temporal majority class voting prevents motorcycle->car flicker during tumbles
            tr.cls_votes.append(d["cls_id"])
            if len(tr.cls_votes) > 12:
                tr.cls_votes.pop(0)
            # Slightly favor motorcycle/bicycle if it was seen consistently before a fall
            counts = Counter(tr.cls_votes)
            if counts.get(8, 0) >= 2 and counts.get(8, 0) >= max(counts.get(2, 0), counts.get(7, 0)) - 1:
                best_cls = 8
            elif counts.get(3, 0) >= 2 and counts.get(3, 0) >= counts.get(2, 0) - 1:
                best_cls = 3
            else:
                best_cls = counts.most_common(1)[0][0]
            tr.cls_id = best_cls
            tr.label = ROAD_CLASSES[best_cls]

            tr.bbox = d["bbox"]
            tr.last_seen_idx = self.frame_idx
            tr.age += 1
            tr.history.append((cx, cy, bw, bh))
            tr.speeds.append(spd)
            tr.angles.append(ang)
            if len(tr.history) > 20:
                tr.history.pop(0)
                tr.speeds.pop(0)
                tr.angles.pop(0)
            active_now.append(tr)

        for di, d in enumerate(dets):
            if di in matched_dets:
                continue
            x1, y1, x2, y2 = d["bbox"]
            cx, cy, bw, bh = 0.5 * (x1 + x2), 0.5 * (y1 + y2), max(1.0, x2 - x1), max(1.0, y2 - y1)
            tr = TrackState(
                track_id=self.next_id,
                cls_id=d["cls_id"],
                label=d["label"],
                bbox=d["bbox"],
                last_seen_idx=self.frame_idx,
                cls_votes=[d["cls_id"]],
                history=[(cx, cy, bw, bh)],
                speeds=[0.0],
                angles=[0.0],
            )
            self.tracks[self.next_id] = tr
            self.next_id += 1
            active_now.append(tr)

        return active_now

    def _compute_flow_chaos(self, small_gray: np.ndarray) -> Tuple[float, List[float], str, Tuple[int, int]]:
        if self.prev_small_gray is None:
            self.prev_small_gray = small_gray
            return 0.0, [0.0, 0.0, float(self.w), float(self.h)], "init", (0, 0)

        flow = cv2.calcOpticalFlowFarneback(
            self.prev_small_gray, small_gray, None, 0.5, 2, 11, 2, 5, 1.1, 0
        )
        diff = cv2.absdiff(small_gray, self.prev_small_gray).astype(np.float32)
        self.prev_small_gray = small_gray

        rows, cols = 4, 6
        rh, cw = 180 // rows, 320 // cols
        grid_mean = np.zeros((rows, cols, 2), dtype=np.float32)
        grid_chaos = np.zeros((rows, cols), dtype=np.float32)
        grid_diff = np.zeros((rows, cols), dtype=np.float32)

        for r in range(rows):
            for c in range(cols):
                pf = flow[r * rh : (r + 1) * rh, c * cw : (c + 1) * cw]
                pd = diff[r * rh : (r + 1) * rh, c * cw : (c + 1) * cw]
                mx, my = float(np.mean(pf[..., 0])), float(np.mean(pf[..., 1]))
                grid_mean[r, c, 0], grid_mean[r, c, 1] = mx, my
                grid_chaos[r, c] = float(np.sqrt(np.var(pf[..., 0]) + np.var(pf[..., 1])))
                grid_diff[r, c] = float(np.percentile(pd, 95))

        if self.prev_grid_flow is None:
            self.prev_grid_flow = grid_mean
            self.grid_baseline_chaos = np.maximum(grid_chaos, 0.8)
            return 0.0, [0.0, 0.0, float(self.w), float(self.h)], "warmup", (0, 0)

        accel = np.hypot(
            grid_mean[..., 0] - self.prev_grid_flow[..., 0],
            grid_mean[..., 1] - self.prev_grid_flow[..., 1],
        )
        local_accel = np.maximum(0.0, accel - np.median(accel))
        local_chaos = np.maximum(0.0, grid_chaos - np.median(grid_chaos))

        ratio_chaos = (0.55 * local_chaos + 0.45 * local_accel) / (self.grid_baseline_chaos + 1.1)
        diff_gate = np.clip(grid_diff / 35.0, 0.15, 1.8)
        cell_raw = ratio_chaos * diff_gate

        self.prev_grid_flow = grid_mean
        self.grid_baseline_chaos = 0.90 * self.grid_baseline_chaos + 0.10 * np.maximum(grid_chaos, 0.8)

        best_idx = int(np.argmax(cell_raw))
        br, bc = divmod(best_idx, cols)
        raw_peak = float(cell_raw[br, bc])

        sx, sy = self.w / cols, self.h / rows
        x1 = max(0.0, (bc - 0.35) * sx)
        y1 = max(0.0, (br - 0.35) * sy)
        x2 = min(float(self.w), (bc + 1.35) * sx)
        y2 = min(float(self.h), (br + 1.35) * sy)
        return raw_peak, [x1, y1, x2, y2], f"flow_chaos({br},{bc})={raw_peak:.2f}", (br, bc)

    def step(self, frame: np.ndarray, dets: List[Dict]) -> Dict:
        self.frame_idx += 1
        active_tracks = self._update_tracks(dets)

        small = cv2.resize(frame, (320, 180), interpolation=cv2.INTER_AREA)
        small_gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)

        kin_raw = 0.0
        kin_reason = "normal"
        kin_roi: Optional[List[float]] = None

        for tr in active_tracks:
            if tr.cls_id not in MOTOR_VEHICLES or tr.age < 5 or len(tr.speeds) < 5:
                continue
            prev_spd = float(np.mean(tr.speeds[-5:-2]))
            curr_spd = float(np.mean(tr.speeds[-2:]))
            decel = prev_spd - curr_spd

            ang_diff = abs(tr.angles[-1] - tr.angles[-4])
            if ang_diff > math.pi:
                ang_diff = 2 * math.pi - ang_diff

            if prev_spd > 0.24 and decel > 0.18 and curr_spd < 0.05:
                raw = (decel / 0.18) * 1.45
                if raw > kin_raw:
                    kin_raw = raw
                    kin_roi = tr.bbox
                    kin_reason = f"hard_stop({tr.label}#{tr.track_id},d={decel:.2f})"

            if prev_spd > 0.20 and curr_spd > 0.06 and ang_diff > 1.35:
                raw = (ang_diff / 1.4) * (prev_spd / 0.20) * 1.15
                if raw > kin_raw:
                    kin_raw = raw
                    kin_roi = tr.bbox
                    kin_reason = f"spin_snap({tr.label}#{tr.track_id})"

            if tr.cls_id == 3 and prev_spd > 0.10:
                _, _, w0, h0 = tr.history[-5]
                _, _, w1, h1 = tr.history[-1]
                ar0, ar1 = w0 / max(1.0, h0), w1 / max(1.0, h1)
                if ar1 > ar0 * 1.75 and ar1 > 1.25:
                    raw = (ar1 / max(0.5, ar0)) * 1.1
                    if raw > kin_raw:
                        kin_raw = raw
                        kin_roi = tr.bbox
                        kin_reason = f"2w_tipover(#{tr.track_id})"

        n = len(active_tracks)
        for i in range(n):
            ti = active_tracks[i]
            for j in range(i + 1, n):
                tj = active_tracks[j]
                c_pair = {ti.cls_id, tj.cls_id}
                if ti.cls_id == 0 and tj.cls_id == 0:
                    continue
                if c_pair in ({0, 3}, {0, 1}):
                    continue
                if not (ti.cls_id in MOTOR_VEHICLES or tj.cls_id in MOTOR_VEHICLES):
                    continue
                if min(ti.age, tj.age) < 3:
                    continue

                iou = _bbox_iou(ti.bbox, tj.bbox)
                if iou < 0.20:
                    continue

                si = float(np.mean(ti.speeds[-3:])) if len(ti.speeds) >= 3 else 0.0
                sj = float(np.mean(tj.speeds[-3:])) if len(tj.speeds) >= 3 else 0.0
                di = (max(ti.speeds[-5:-1]) - ti.speeds[-1]) if len(ti.speeds) >= 5 else 0.0
                dj = (max(tj.speeds[-5:-1]) - tj.speeds[-1]) if len(tj.speeds) >= 5 else 0.0
                shock = max(di, dj)

                if (si + sj) > 0.18 and shock > 0.10:
                    raw = 1.2 + 2.0 * iou + 3.5 * shock
                    if raw > kin_raw:
                        kin_raw = raw
                        kin_roi = [
                            min(ti.bbox[0], tj.bbox[0]),
                            min(ti.bbox[1], tj.bbox[1]),
                            max(ti.bbox[2], tj.bbox[2]),
                            max(ti.bbox[3], tj.bbox[3]),
                        ]
                        kin_reason = f"impact_overlap({ti.label}#{ti.track_id}+{tj.label}#{tj.track_id},iou={iou:.2f},shk={shock:.2f})"

        flow_raw, flow_roi, flow_reason, best_cell = self._compute_flow_chaos(small_gray)

        if kin_raw >= 1.2 and flow_raw >= 1.0:
            total_raw = kin_raw + 0.85 * flow_raw
            reason = f"{kin_reason} + {flow_reason}"
            roi = kin_roi or flow_roi
        elif kin_raw >= flow_raw:
            total_raw = kin_raw
            reason = kin_reason
            roi = kin_roi or flow_roi
        else:
            total_raw = flow_raw
            reason = flow_reason
            roi = flow_roi

        return {
            "raw_energy": float(total_raw),
            "score": _smooth_01(total_raw, midpoint=2.2),
            "kinematic_raw": float(kin_raw),
            "flow_raw": float(flow_raw),
            "reason": reason,
            "roi": roi,
            "best_cell": best_cell,
            "small_gray": small_gray,
            "tracks": [
                {"id": t.track_id, "label": t.label, "cls_id": t.cls_id, "bbox": t.bbox}
                for t in active_tracks
            ],
        }


# ---------------------------------------------------------------------------
# Temporal Evidence Extraction (Clean High-Res Frames + Auto-Centered ROI Zoom)
# ---------------------------------------------------------------------------
def _auto_impact_roi(raw_by_tag: Dict[str, np.ndarray]) -> Optional[List[float]]:
    """Find the strongest persistent visual change region between Pre-Impact and Impact/Aftermath."""
    f_pre = raw_by_tag.get("PRE_IMPACT")
    f_imp = raw_by_tag.get("IMPACT_PEAK")
    f_aft = raw_by_tag.get("EARLY_AFTERMATH")
    if f_aft is None:
        f_aft = raw_by_tag.get("IMMEDIATE")
    if f_imp is None:
        return None
    h, w = f_imp.shape[:2]
    if f_pre is None or f_aft is None:
        return [w * 0.25, h * 0.25, w * 0.75, h * 0.75]

    g_pre = cv2.GaussianBlur(cv2.cvtColor(cv2.resize(f_pre, (320, 180)), cv2.COLOR_BGR2GRAY), (7, 7), 0).astype(np.float32)
    g_imp = cv2.GaussianBlur(cv2.cvtColor(cv2.resize(f_imp, (320, 180)), cv2.COLOR_BGR2GRAY), (7, 7), 0).astype(np.float32)
    g_aft = cv2.GaussianBlur(cv2.cvtColor(cv2.resize(f_aft, (320, 180)), cv2.COLOR_BGR2GRAY), (7, 7), 0).astype(np.float32)

    # Combine impact energy + aftermath persistence (ignores transient normal traffic elsewhere)
    energy = 0.55 * np.abs(g_imp - g_pre) + 0.45 * np.abs(g_aft - g_pre)
    # Ignore top 10% OSD timestamp banners if present
    energy[:18, :] *= 0.25

    rows, cols = 4, 6
    rh, cw = 180 // rows, 320 // cols
    best_val, br, bc = -1.0, 1, 2
    for r in range(rows):
        for c in range(cols):
            val = float(np.percentile(energy[r * rh : (r + 1) * rh, c * cw : (c + 1) * cw], 90))
            if val > best_val:
                best_val, br, bc = val, r, c

    sx, sy = w / cols, h / rows
    return [
        max(0.0, (bc - 0.5) * sx),
        max(0.0, (br - 0.5) * sy),
        min(float(w), (bc + 1.5) * sx),
        min(float(h), (br + 1.5) * sy),
    ]


def extract_temporal_evidence(
    video_path: str,
    peak_time_s: float,
    roi_bbox: Optional[List[float]] = None,
    max_width: int = 960,
    stamp_header: bool = False,
) -> Dict:
    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    duration_s = max(1.0, total_frames / fps)

    offsets = [
        ("PRE_IMPACT", "Pre-Impact (-2.0s)", -2.0),
        ("IMPACT_PEAK", "Impact (T0)", 0.0),
        ("IMMEDIATE", "Immediate (+1.5s)", 1.5),
        ("EARLY_AFTERMATH", "Aftermath (+4.5s)", 4.5),
        ("LATE_AFTERMATH", "Late (+8.0s)", 8.0),
    ]

    frames_jpeg: List[Tuple[str, float, bytes]] = []
    raw_by_tag: Dict[str, np.ndarray] = {}

    for key, label, dt in offsets:
        ts = max(0.15, min(duration_s - 0.15, peak_time_s + dt))
        cap.set(cv2.CAP_PROP_POS_MSEC, ts * 1000.0)
        ok, frm = cap.read()
        if not ok or frm is None:
            continue
        raw_by_tag[key] = frm.copy()
        h, w = frm.shape[:2]
        if w > max_width:
            scale = max_width / w
            frm = cv2.resize(frm, (max_width, int(h * scale)), interpolation=cv2.INTER_AREA)

        out_frm = frm
        if stamp_header:
            out_frm = frm.copy()
            cv2.rectangle(out_frm, (0, 0), (out_frm.shape[1], 30), (15, 18, 24), -1)
            cv2.putText(out_frm, f"{label} | t={ts:.1f}s", (10, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (0, 230, 255), 2, cv2.LINE_AA)

        ok_enc, buf = cv2.imencode(".jpg", out_frm, [int(cv2.IMWRITE_JPEG_QUALITY), 88])
        if ok_enc:
            frames_jpeg.append((label, ts, buf.tobytes()))

    cap.release()

    # Use provided ROI if valid; otherwise auto-center on impact/aftermath energy
    active_roi = roi_bbox if roi_bbox is not None else _auto_impact_roi(raw_by_tag)

    roi_jpeg: Optional[bytes] = None
    if active_roi and "IMPACT_PEAK" in raw_by_tag:
        f0 = raw_by_tag["IMPACT_PEAK"]
        f1 = raw_by_tag.get("EARLY_AFTERMATH", raw_by_tag.get("IMMEDIATE", f0))
        h, w = f0.shape[:2]
        x1, y1, x2, y2 = active_roi
        bw, bh = max(90.0, x2 - x1), max(70.0, y2 - y1)
        cx, cy = 0.5 * (x1 + x2), 0.5 * (y1 + y2)
        rw = max(bw * 1.85, w * 0.34)
        rh = max(bh * 1.85, h * 0.34)
        rx1, ry1 = int(max(0, cx - rw / 2)), int(max(0, cy - rh / 2))
        rx2, ry2 = int(min(w, cx + rw / 2)), int(min(h, cy + rh / 2))
        if rx2 - rx1 > 40 and ry2 - ry1 > 40:
            c0 = cv2.resize(f0[ry1:ry2, rx1:rx2], (480, 320), interpolation=cv2.INTER_CUBIC)
            c1 = cv2.resize(f1[ry1:ry2, rx1:rx2], (480, 320), interpolation=cv2.INTER_CUBIC)
            # Clean dark label strips at top of each crop
            cv2.rectangle(c0, (0, 0), (480, 30), (14, 19, 28), -1)
            cv2.rectangle(c1, (0, 0), (480, 30), (14, 19, 28), -1)
            cv2.putText(c0, "T0 IMPACT (2x ROI)", (12, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.54, (255, 185, 70), 1, cv2.LINE_AA)
            cv2.putText(c1, "T+4.5s AFTERMATH (2x ROI)", (12, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.54, (80, 235, 165), 1, cv2.LINE_AA)
            sep = np.full((320, 4, 3), (35, 48, 70), dtype=np.uint8)
            pair = np.hstack([c0, sep, c1])
            ok_enc, buf = cv2.imencode(".jpg", pair, [int(cv2.IMWRITE_JPEG_QUALITY), 88])
            if ok_enc:
                roi_jpeg = buf.tobytes()

    return {
        "duration_s": round(duration_s, 2),
        "peak_time_s": round(peak_time_s, 2),
        "frames_jpeg": frames_jpeg,
        "roi_jpeg": roi_jpeg,
    }


def _compute_roi_persistence(
    grays: List[np.ndarray],
    idx: int,
    roi: List[float],
    frame_w: int,
    frame_h: int,
    eff_fps: float,
) -> float:
    n = len(grays)
    pre_step = max(2, int(round(1.5 * eff_fps)))
    post1 = min(n - 1, idx + max(4, int(round(2.0 * eff_fps))))
    post2 = min(n - 1, idx + max(6, int(round(4.0 * eff_fps))))
    pre_idx = max(0, idx - pre_step)

    if post1 <= idx:
        return 1.0

    sx, sy = 320.0 / max(1, frame_w), 180.0 / max(1, frame_h)
    rx1 = max(0, min(310, int(roi[0] * sx)))
    ry1 = max(0, min(170, int(roi[1] * sy)))
    rx2 = max(rx1 + 10, min(320, int(roi[2] * sx)))
    ry2 = max(ry1 + 10, min(180, int(roi[3] * sy)))

    pre_patch = grays[pre_idx][ry1:ry2, rx1:rx2].astype(np.float32)
    p1_patch = grays[post1][ry1:ry2, rx1:rx2].astype(np.float32)
    p2_patch = grays[post2][ry1:ry2, rx1:rx2].astype(np.float32)

    diff_pre_p1 = float(np.mean(np.abs(p1_patch - pre_patch)))
    diff_pre_p2 = float(np.mean(np.abs(p2_patch - pre_patch)))
    diff_p1_p2 = float(np.mean(np.abs(p2_patch - p1_patch)))

    persistent_change = min(diff_pre_p1, diff_pre_p2)
    stillness_bonus = 0.20 if (persistent_change > 12.0 and diff_p1_p2 < persistent_change * 0.85) else 0.0
    mult = 0.55 + min(0.80, persistent_change / 22.0) + stillness_bonus
    return float(mult)


def scan_video_edge(
    video_path: str,
    detector,
    sample_fps: float = 6.0,
    trigger_threshold: float = 0.45,
    infer_lock: Optional[threading.Lock] = None,
) -> Dict:
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {video_path}")

    vid_fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 640)
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 360)
    stride = max(1, int(round(vid_fps / sample_fps)))
    eff_fps = vid_fps / stride

    analyzer = KinematicCrashAnalyzer(w, h, sample_fps=eff_fps)

    samples: List[Dict] = []
    grays: List[np.ndarray] = []
    infer_times_ms: List[float] = []

    frame_num = 0
    t_wall0 = time.perf_counter()
    while True:
        ok, frame = cap.read()
        if not ok or frame is None:
            break
        if frame_num % stride == 0:
            ts = frame_num / vid_fps
            if infer_lock is not None:
                with infer_lock:
                    dets, infer_ms = detector.detect(frame)
            else:
                dets, infer_ms = detector.detect(frame)
            infer_times_ms.append(infer_ms)
            res = analyzer.step(frame, dets)
            grays.append(res["small_gray"])
            samples.append(
                {
                    "t": ts,
                    "raw_energy": res["raw_energy"],
                    "kin_raw": res["kinematic_raw"],
                    "flow_raw": res["flow_raw"],
                    "reason": res["reason"],
                    "roi": res["roi"],
                }
            )
        frame_num += 1

    wall_s = time.perf_counter() - t_wall0
    cap.release()

    warmup_samples = max(3, int(round(1.0 * eff_fps)))
    best_combined_raw = 0.0
    best_score = 0.0
    best_time_s = 0.0
    best_reason = "none"
    best_roi: Optional[List[float]] = None
    first_trigger_s: Optional[float] = None
    timeline: List[Dict] = []

    n = len(samples)
    for i, s in enumerate(samples):
        if i < warmup_samples:
            eff_raw = 0.0
            persist_mult = 1.0
        else:
            nbr = max(
                samples[i - 1]["raw_energy"] if i > 0 else 0.0,
                samples[i + 1]["raw_energy"] if i + 1 < n else 0.0,
            )
            sustained_raw = 0.65 * s["raw_energy"] + 0.35 * nbr
            persist_mult = _compute_roi_persistence(grays, i, s["roi"], w, h, eff_fps)
            eff_raw = sustained_raw * persist_mult

        sc = _smooth_01(eff_raw, midpoint=2.3)
        timeline.append({"t": round(s["t"], 2), "score": round(sc, 3), "raw": round(eff_raw, 2), "reason": s["reason"]})

        if eff_raw > best_combined_raw:
            best_combined_raw = eff_raw
            best_score = sc
            best_time_s = s["t"]
            best_reason = f"{s['reason']} | persist={persist_mult:.2f}x"
            best_roi = s["roi"]

        if first_trigger_s is None and sc >= trigger_threshold:
            first_trigger_s = s["t"]

    mean_infer_ms = float(np.mean(infer_times_ms)) if infer_times_ms else 0.0
    triggered = best_score >= trigger_threshold

    return {
        "backend": detector.backend_name,
        "video_path": video_path,
        "duration_s": round(total_frames / vid_fps, 2) if vid_fps else 0.0,
        "frames_sampled": len(infer_times_ms),
        "mean_infer_ms": round(mean_infer_ms, 2),
        "effective_edge_fps": round(1000.0 / mean_infer_ms, 1) if mean_infer_ms > 0 else 0.0,
        "wall_scan_s": round(wall_s, 2),
        "triggered": triggered,
        "threshold": trigger_threshold,
        "peak_raw": round(best_combined_raw, 2),
        "peak_score": round(best_score, 3),
        "peak_time_s": round(best_time_s, 2),
        "first_trigger_s": round(first_trigger_s, 2) if first_trigger_s is not None else None,
        "peak_reason": best_reason,
        "peak_roi": best_roi,
        "timeline": timeline,
    }


def annotate_frame(
    frame: np.ndarray,
    tracks: List[Dict],
    score: float,
    peak_score: float,
    threshold: float,
    infer_ms: float,
    backend: str,
) -> np.ndarray:
    """Clean control-room HUD overlay with readable label pills and peak-hold shock readout."""
    vis = frame.copy()
    palette = {
        0: (255, 210, 45),   # person -> cyan-gold (BGR)
        1: (40, 175, 255),   # bicycle -> amber
        3: (40, 175, 255),   # motorcycle -> amber
        2: (110, 225, 130),  # car -> emerald
        5: (240, 140, 120),  # bus -> periwinkle
        7: (240, 140, 120),  # truck -> periwinkle
        8: (40, 230, 255),   # auto-rickshaw -> bright auto-yellow (BGR)
    }

    for tr in tracks:
        x1, y1, x2, y2 = [int(v) for v in tr["bbox"]]
        color = palette.get(tr["cls_id"], (120, 225, 140))
        cv2.rectangle(vis, (x1, y1), (x2, y2), color, 2, cv2.LINE_AA)
        tag = f"{tr['label']} #{tr['id']}"
        (tw, th), _ = cv2.getTextSize(tag, cv2.FONT_HERSHEY_SIMPLEX, 0.44, 1)
        ly = max(36 + th + 4, y1)
        cv2.rectangle(vis, (x1, ly - th - 6), (x1 + tw + 8, ly), (12, 16, 24), -1)
        cv2.putText(vis, tag, (x1 + 4, ly - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.44, color, 1, cv2.LINE_AA)

    triggered = peak_score >= threshold
    bar_bg = (28, 30, 165) if triggered else (14, 19, 28)
    overlay = vis.copy()
    cv2.rectangle(overlay, (0, 0), (vis.shape[1], 34), bar_bg, -1)
    cv2.addWeighted(overlay, 0.82, vis, 0.18, 0, vis)

    status = "TRIGGERED" if triggered else "MONITORING"
    fps_val = 1000.0 / max(infer_ms, 0.1)
    hud = f"{backend}  |  {infer_ms:.1f} ms ({fps_val:.0f} FPS)  |  Shock: {score:.2f} (Peak {peak_score:.2f})  |  {status}"
    cv2.putText(vis, hud, (12, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (242, 247, 255), 1, cv2.LINE_AA)
    return vis

"""
Automated 23-Clip CoERS Benchmark & Ablation Runner (v3 — High-Res Video Stage 2)
Measures:
  1. Edge-Only (Stage 1 TensorRT/ONNX) vs Edge+VLM (Stage 1+2 Gemini 3.8 Flash High-Res Video)
  2. Crash Recall, Precision, F1, False Positive Rate
  3. 108 Ambulance Dispatch Accuracy (P1+P2 vs P3 walk-away + P0 false alarm)
  4. 4-Tier Severity Confusion Matrix & Rule-02 Condition Breakdown (day/night/rain/rural)
  5. Real Jetson TensorRT latency, FPS, and end-to-end verification latency

Usage:
  python3 eval_benchmark.py --edge-only                 # Fast ~25s Stage 1 tuning test
  python3 eval_benchmark.py                             # Full 23-clip Edge + Gemini 3.8 Flash video benchmark
  python3 eval_benchmark.py --clip A20_night_ir_pillar  # Single-clip debug run
"""

from __future__ import annotations

import argparse
import json
import time
from collections import defaultdict
from pathlib import Path
from typing import Dict, List

import numpy as np

from dispatch_router import build_dispatch_packet
from edge_detector import extract_temporal_evidence, load_edge_detector, scan_video_edge
from vlm_triage import GeminiCrashTriage

TIERS = ["P1_CRITICAL", "P2_SEVERE", "P3_MINOR", "P0_FALSE_ALARM"]


def compute_binary_metrics(y_true: List[bool], y_pred: List[bool]) -> Dict:
    tp = sum(1 for t, p in zip(y_true, y_pred) if t and p)
    fp = sum(1 for t, p in zip(y_true, y_pred) if (not t) and p)
    tn = sum(1 for t, p in zip(y_true, y_pred) if (not t) and (not p))
    fn = sum(1 for t, p in zip(y_true, y_pred) if t and (not p))
    prec = tp / (tp + fp) if (tp + fp) else 0.0
    rec = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
    fpr = fp / (fp + tn) if (fp + tn) else 0.0
    acc = (tp + tn) / max(1, len(y_true))
    return {
        "tp": tp, "fp": fp, "tn": tn, "fn": fn,
        "precision": round(prec, 3),
        "recall": round(rec, 3),
        "f1": round(f1, 3),
        "fpr": round(fpr, 3),
        "accuracy": round(acc, 3),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gt", default="data/ground_truth.json")
    ap.add_argument("--threshold", type=float, default=0.42)
    ap.add_argument("--sample-fps", type=float, default=6.0)
    ap.add_argument("--vlm-fps", type=float, default=2.0)
    ap.add_argument("--thinking", default="LOW", choices=["MINIMAL", "LOW", "MEDIUM", "HIGH"])
    ap.add_argument("--frames-only", action="store_true", help="Use legacy 5-JPEG mode for ablation")
    ap.add_argument("--edge-only", action="store_true", help="Skip Gemini VLM calls (fast Stage-1 check)")
    ap.add_argument("--always-vlm", action="store_true", help="Run VLM on every clip even if Stage 1 did not trigger")
    ap.add_argument("--clip", default=None, help="Run only one clip_id")
    ap.add_argument("--cpu", action="store_true", help="Force OpenCV DNN ONNX CPU backend")
    ap.add_argument("--model", default="gemini-3.8-flash")
    args = ap.parse_args()

    gt_list = json.loads(Path(args.gt).read_text())
    if args.clip:
        gt_list = [g for g in gt_list if g["clip_id"] == args.clip]
        if not gt_list:
            raise SystemExit(f"Clip not found: {args.clip}")

    detector = load_edge_detector(force_cpu=args.cpu)
    print(f"[INIT] Edge backend: {detector.backend_name} | threshold={args.threshold} | clips={len(gt_list)}")

    vlm = None
    if not args.edge_only:
        vlm = GeminiCrashTriage(
            model_name=args.model,
            video_fps=args.vlm_fps,
            thinking_level=args.thinking,
        )
        mode_str = "5-JPEG legacy" if args.frames_only else f"Native-MP4@{args.vlm_fps}fps HIGH-RES thinking={args.thinking}"
        print(f"[INIT] Stage 2 VLM: {vlm.model_name} via {vlm.mode} | {mode_str}")

    results = []
    out_dir = Path("outputs")
    out_dir.mkdir(exist_ok=True)

    for idx, item in enumerate(gt_list, 1):
        cid = item["clip_id"]
        fpath = item["file"]
        gt_tier = item["ground_truth_tier"]
        cond = item["condition"]

        edge_res = scan_video_edge(
            fpath,
            detector,
            sample_fps=args.sample_fps,
            trigger_threshold=args.threshold,
        )

        dispatch_pkt = None
        if vlm is not None and (edge_res["triggered"] or args.always_vlm):
            if args.frames_only:
                ev = extract_temporal_evidence(fpath, edge_res["peak_time_s"], edge_res["peak_roi"])
                triage_res = vlm.verify_incident(ev["frames_jpeg"], ev["roi_jpeg"], edge_res)
            else:
                triage_res = vlm.verify_video(fpath, edge_res)
            dispatch_pkt = build_dispatch_packet(cid, cond, edge_res, triage_res)
            time.sleep(0.35)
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
                "reasoning": "Filtered at Edge Stage 1 (below shock threshold); zero cloud call made.",
                "vlm_latency_ms": 0.0,
            }

        pred_tier = triage_res["severity_tier"]
        match_mark = (
            "OK" if pred_tier == gt_tier
            else ("ADJ" if (item["dispatch_ambulance_expected"] == triage_res["ambulance_dispatch_required"]) else "MISS")
        )
        vlm_s = triage_res.get("vlm_latency_ms", 0.0) / 1000.0
        vlm_ts = triage_res.get("crash_timestamp_s")
        ts_str = f"t~{vlm_ts}s" if vlm_ts is not None else "no-crash"

        print(
            f"[{idx:02d}/{len(gt_list):02d}] {cid:<21} | cond={cond:<5} | GT={gt_tier:<14} | "
            f"Edge={edge_res['peak_score']:.2f}({edge_res['mean_infer_ms']:>4.1f}ms) | "
            f"VLM={vlm_s:>4.1f}s ({ts_str:<8}) -> Pred={pred_tier:<14} [{match_mark}]"
        )

        edge_compact = {k: v for k, v in edge_res.items() if k != "timeline"}
        results.append(
            {
                "clip_id": cid,
                "condition": cond,
                "ground_truth_tier": gt_tier,
                "gt_is_crash": item["is_crash"],
                "gt_dispatch_ambulance": item["dispatch_ambulance_expected"],
                "crash_timestamp_s": item.get("crash_timestamp_s"),
                "edge": edge_compact,
                "triage": triage_res,
                "dispatch_packet": dispatch_pkt,
            }
        )

    gt_crash = [r["gt_is_crash"] for r in results]
    edge_trig = [r["edge"]["triggered"] for r in results]
    sys_crash = [r["triage"]["is_crash"] for r in results]
    gt_amb = [r["gt_dispatch_ambulance"] for r in results]
    sys_amb = [r["triage"]["ambulance_dispatch_required"] for r in results]

    edge_metrics = compute_binary_metrics(gt_crash, edge_trig)
    sys_crash_metrics = compute_binary_metrics(gt_crash, sys_crash)
    sys_amb_metrics = compute_binary_metrics(gt_amb, sys_amb)

    exact_tier_acc = sum(1 for r in results if r["ground_truth_tier"] == r["triage"]["severity_tier"]) / max(1, len(results))
    p3_walkaways = [r for r in results if r["ground_truth_tier"] == "P3_MINOR"]
    p3_suppressed = sum(1 for r in p3_walkaways if not r["triage"]["ambulance_dispatch_required"])

    cm = {t: {p: 0 for p in TIERS} for t in TIERS}
    for r in results:
        cm[r["ground_truth_tier"]][r["triage"]["severity_tier"]] += 1

    by_cond = defaultdict(list)
    for r in results:
        by_cond[r["condition"]].append(r)

    stratified = {}
    for cond, items in sorted(by_cond.items()):
        stratified[cond] = {
            "count": len(items),
            "edge_triggers": sum(1 for x in items if x["edge"]["triggered"]),
            "crash_metrics": compute_binary_metrics([x["gt_is_crash"] for x in items], [x["triage"]["is_crash"] for x in items]),
            "ambulance_metrics": compute_binary_metrics([x["gt_dispatch_ambulance"] for x in items], [x["triage"]["ambulance_dispatch_required"] for x in items]),
        }

    mean_infer_ms = float(np.mean([r["edge"]["mean_infer_ms"] for r in results]))
    vlm_latencies = [r["triage"]["vlm_latency_ms"] for r in results if r["triage"].get("vlm_latency_ms", 0) > 0]
    mean_vlm_ms = float(np.mean(vlm_latencies)) if vlm_latencies else 0.0

    report = {
        "backend": detector.backend_name,
        "vlm_model": f"{args.model} (video@{args.vlm_fps}fps HIGH-RES {args.thinking})" if (not args.edge_only and not args.frames_only) else (args.model if not args.edge_only else "DISABLED (edge-only)"),
        "edge_threshold": args.threshold,
        "total_clips": len(results),
        "telemetry": {
            "mean_edge_infer_ms": round(mean_infer_ms, 2),
            "effective_edge_fps": round(1000.0 / mean_infer_ms, 1) if mean_infer_ms > 0 else 0.0,
            "vlm_calls_made": len(vlm_latencies),
            "mean_vlm_latency_ms": round(mean_vlm_ms, 1),
        },
        "ablation": {
            "stage1_edge_only_crash": edge_metrics,
            "stage1_plus_stage2_crash": sys_crash_metrics,
            "stage1_plus_stage2_ambulance_dispatch": sys_amb_metrics,
            "exact_4tier_accuracy": round(exact_tier_acc, 3),
            "p3_walkaway_108_suppression": f"{p3_suppressed}/{len(p3_walkaways)}",
        },
        "confusion_matrix": cm,
        "rule02_stratified": stratified,
        "clips": results,
    }

    (out_dir / "benchmark_report.json").write_text(json.dumps(report, indent=2))

    md_lines = [
        "# CoERS Emergency-Edge Benchmark Report",
        f"- **Edge Backend:** `{report['backend']}` ({report['telemetry']['mean_edge_infer_ms']} ms/frame | **{report['telemetry']['effective_edge_fps']} FPS**)",
        f"- **Stage 2 VLM:** `{report['vlm_model']}` ({report['telemetry']['vlm_calls_made']}/{len(results)} clips verified | mean {report['telemetry']['mean_vlm_latency_ms']} ms)",
        "",
        "## Ablation: Edge-Only vs. Two-Stage Edge + High-Res Video VLM",
        "| Pipeline Stage | Precision | Recall | F1 | False Positive Rate |",
        "| :--- | :---: | :---: | :---: | :---: |",
        f"| Stage 1 Only (Edge TensorRT + Kinematics/Flow) | {edge_metrics['precision']:.3f} | {edge_metrics['recall']:.3f} | {edge_metrics['f1']:.3f} | {edge_metrics['fpr']:.3f} |",
        f"| **Stage 1 + Stage 2 (Crash Detection)** | **{sys_crash_metrics['precision']:.3f}** | **{sys_crash_metrics['recall']:.3f}** | **{sys_crash_metrics['f1']:.3f}** | **{sys_crash_metrics['fpr']:.3f}** |",
        f"| **Stage 1 + Stage 2 (108 Ambulance Triage: P1/P2 vs P3/P0)** | **{sys_amb_metrics['precision']:.3f}** | **{sys_amb_metrics['recall']:.3f}** | **{sys_amb_metrics['f1']:.3f}** | **{sys_amb_metrics['fpr']:.3f}** |",
        "",
        f"- **4-Tier Exact Accuracy:** `{exact_tier_acc:.1%}` | **P3 Walk-Away 108 Spam Prevented:** `{p3_suppressed}/{len(p3_walkaways)}`",
        "",
        "## 4-Tier Confusion Matrix (Rows = Ground Truth, Cols = Predicted)",
        "| GT \\\\ Pred | P1_CRITICAL | P2_SEVERE | P3_MINOR | P0_FALSE_ALARM |",
        "| :--- | :---: | :---: | :---: | :---: |",
    ]
    for t in TIERS:
        row = cm[t]
        md_lines.append(f"| **{t}** | {row['P1_CRITICAL']} | {row['P2_SEVERE']} | {row['P3_MINOR']} | {row['P0_FALSE_ALARM']} |")

    md_lines += [
        "",
        "## Rule 02 Stratified Performance (Honest Indian CCTV Conditions)",
        "| Condition | Clips | Crash Recall | Crash FPR | 108 Dispatch Accuracy |",
        "| :--- | :---: | :---: | :---: | :---: |",
    ]
    for cond, st in stratified.items():
        md_lines.append(
            f"| {cond} | {st['count']} | {st['crash_metrics']['recall']:.3f} | {st['crash_metrics']['fpr']:.3f} | {st['ambulance_metrics']['accuracy']:.3f} |"
        )
    md_lines.append("")
    md_lines.append("*Honesty disclosure: Dataset contains 1 rain/wet-road crash clip (`A13`) and 0 rain-only negative clips.*")
    (out_dir / "benchmark_summary.md").write_text("\n".join(md_lines))

    print("\n" + "=" * 78)
    print("\n".join(md_lines))
    print("=" * 78)
    print("Saved -> outputs/benchmark_report.json & outputs/benchmark_summary.md")


if __name__ == "__main__":
    main()

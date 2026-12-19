# CoERS Golden-Hour Edge

**4-Tier Aftermath Trauma Triage & Operator Decision Support for Indian Highway CCTV**

*Submission for the **Road Safety Hackathon 2027** (CoERS / RBG Labs, IIT Madras & PanIIT Odisha Summit 2027)*
**Theme 03 — Emergency Care that Saves Crash Victims**

---

## 1. Theme and Problem

### Theme & Road Users Protected
This project addresses **Theme 03: Emergency Care that Saves Crash Victims** (crash detection, emergency alerts, ambulance routing, first-responder tools, and trauma-care readiness). It prioritizes the highest-fatality groups in India's 2024 road crash profile: **rural road users (70.8% of deaths)**, **National Highway corridors (36.6% of deaths on ~31% of accidents)**, **two-wheeler riders (46.2%)**, and **pedestrians (20.6%)**—together representing more than two-thirds of fatalities.

### Problem Definition
India's road crash lethality rose to **36.3 deaths per 100 accidents in 2024** (up from 21.6 in 2005). Post-crash survival inside the **Golden Hour** breaks down in three concrete ways on Indian roads:
1. **Delayed Detection on Low-Traffic / Night Corridors:** Emergency response still relies on bystander calls to 108, often losing 10–20+ minutes on rural highways and at night.
2. **Alarm Fatigue & Binary Crash Alerts:** Under NHAI's ATMS Policy Circular 11.53/2023, one traffic operator monitors up to 15 CCTV feeds while legacy video-incident detectors generate frequent false alarms in Indian traffic (*"VIDS/VIDES is constantly buzzing but no action is linked"*). Even when real crashes are detected, binary `Crash / No Crash` alerts treat walk-away skids identically to high-energy ejections—risking 108 ambulance misallocation.
3. **Trauma Routing & e-DAR Friction:** Manual entry of crash type, vehicle mix, and GPS coordinates into MoRTH's e-DAR system delays hospital trauma readiness and cashless pre-authorization.

---

## 2. Solution Overview

**CoERS Golden-Hour Edge** is a **human-in-the-loop, 3-stage edge-to-VLM decision-support pipeline** that turns existing highway CCTV feeds into structured, aftermath-verified trauma alerts for **ATMS Control Room operators, 108 EMRI dispatchers, and Highway Police**.

### Core Novelty
1. **Aftermath-Driven 4-Tier Medical Decision Support (Not Autonomous Dispatch):** Rather than outputting a binary crash flag, Stage 2 inspects 4–8 seconds of post-impact video aftermath to route incidents into four operational tiers:
   - **`P1_CRITICAL`** → High-priority alert with pre-filled **108 ALS + Level-1 Trauma Centre** route (**1-click operator confirm**).
   - **`P2_SEVERE`** → Priority alert with pre-filled **108 BLS + Police** route (**1-click operator confirm**).
   - **`P3_MINOR`** → Real low-speed incident where road users visibly stand up and walk away → **routed to the human operator review queue + Police Traffic Assist (no auto-108 priority)**, preserving scarce 108 capacity while allowing the operator to escalate to 108 if delayed or internal injury is suspected.
   - **`P0_FALSE_ALARM`** → Suppressed dense Indian traffic weaving, close overtaking, or routine junction braking.
2. **Indian Road-User Perception Layer:** Standard COCO-80 YOLO detectors lack an `auto-rickshaw` class and frequently mislabel fallen Indian two-wheelers as `car` or roadside shop awnings as `truck`. Stage 1 adds a lightweight (`~2.2 ms/frame`) post-processing heuristic baseline for **Indian `auto-rickshaw` (`cls_id=8`)**, fallen-2W arbitration, and 12-frame per-track majority class voting.

### Who Uses It & Deployment Architecture
Under **NHAI Policy Circular No. 11.53/2023** (10 Oct 2023), National Highway ATMS corridors deploy an Optical Fibre Cable (24-core OFC) backbone terminating at **ATMS Command & Control Centres (typically 1 per 100 km)**, with at least 1 TMCS camera/km and 1 VIDES gantry every 10 km at accident blackspots.

- **Primary Production Architecture (Scoped to Highway ATMS Blackspot Corridors):** Because OFC camera feeds already terminate inside the ATMS Control Centre, both Stage 1 and an on-prem open-weight video VLM (e.g., Qwen2.5-VL or NVIDIA Cosmos Reason1 on a control-room GPU server) run **inside the government LAN**—eliminating per-trigger cloud API fees (hardware CapEx and power OpEx apply) and keeping raw footage on-premise. *(Target production architecture: local open-weight VLM accuracy is not yet benchmarked on these 23 clips and is the primary validation gate of our shadow-mode pilot. Urban 500-camera junctions are explicitly deferred to Phase 2 after training a distilled temporal edge filter.)*
- **Secondary Deployment & Why the Jetson Orin Nano:** For unwired rural/state-highway blackspots without OFC backhaul—and to prove real hardware edge viability in this PoC—Stage 1 runs natively on an **NVIDIA Jetson Orin Nano (8 GB)** at **54.3 FPS**, escalating triggered clips over 4G.

---

## 3. How It Works

```text
Existing Roadside CCTV / NVR Stream (RTSP / MP4)
        │
        ▼  STAGE 1 — ON-DEVICE EDGE (Jetson Orin Nano TensorRT 11.4.1 | 54.3 FPS)
┌────────────────────────────────────────────────────────────────────────────┐
│ 1. YOLO11n FP16 TensorRT Engine via direct ctypes libcudart (no PyTorch)   │
│ 2. Indian Road Refiner (~2.2 ms): auto-rickshaw HSV+AR, 2W fix, class lock │
│ 3. Vehicle Kinematics + 4x6 Farneback Flow Chaos + Post-Impact Persistence │
└───────┬────────────────────────────────────────────────────────────────────┘
        │  Escalates candidate clip when shock_score >= 0.42
        ▼  STAGE 2 — HIGH-RES VIDEO TRIAGE (PoC: Vertex AI Gemini 3.8 Flash)
┌────────────────────────────────────────────────────────────────────────────┐
│ 1. Payload Guard (<=16.5 MB): inline MP4 or fast ffmpeg -c:v copy slice    │
│ 2. Native Video @ 2.0 FPS + MEDIA_RESOLUTION_HIGH + ThinkingLevel.LOW      │
│ 3. Strict Pydantic JSON Schema -> P1_CRITICAL / P2_SEVERE / P3 / P0        │
└───────┬────────────────────────────────────────────────────────────────────┘
        │  Filters P0 noise & separates P1/P2 trauma from P3 operator-queue
        ▼  STAGE 3 — DECISION SUPPORT & WEB COMMAND DECK (FastAPI)
┌────────────────────────────────────────────────────────────────────────────┐
│ 1. Haversine Trauma Routing -> Nearest Level-1/2 Hospital + ETA (Simulated)│
│ 2. Draft e-DAR-Aligned JSON + PM-JAY Flag (Simulated, 1-Click Confirm)     │
│ 3. Live MJPEG HUD + Impact-Anchored 5-Frame Strip + Auto 2x ROI Zoom       │
└────────────────────────────────────────────────────────────────────────────┘
```

### Real vs. Simulated Components (Full Transparency)
| Component | Status in Repository | Notes |
| :--- | :--- | :--- |
| Jetson TensorRT 11.4.1 Inference & OpenCV ONNX CPU Fallback | **Real / Live** | `edge_detector.py` |
| Indian 2W / Auto-Rickshaw Refinement & Kinematics/Flow | **Real / Live** | `edge_detector.py` (`~2.2 ms/frame` overhead) |
| Stage-2 High-Res Video VLM Triage | **Real / Live (Cloud PoC)** | `vlm_triage.py` (`gemini-3.8-flash` Global endpoint; `GEMINI_API_KEY` or Vertex AI `gcp-key.json`) |
| NH-48 Tamil Nadu Trauma Hospital Registry & Haversine ETA | **Real Coordinates / Simulated Dispatch** | `data/hospitals_tn.json` + `dispatch_router.py` |
| 108 EMRI Webhook, e-DAR Submission, PM-JAY Cashless Pre-Auth | **Simulated (Schema-Aligned)** | Outputs **e-DAR-aligned** JSON packet for 1-click operator confirm; live API submission requires MoRTH / EMRI MoU |
| DPDP Face/Plate Redaction (`redact_evidence_frame`) | **Available Helper (Not Yet Wired)** | Implemented in `dispatch_router.py`; not applied to Stage-2 VLM upload (to preserve victim posture cues) or current UI export; planned for Phase-2 export pipeline |

---

## 4. Setup and Run

### A. Quick Laptop / CPU Reproduction (No Jetson Required)
Evaluators without NVIDIA hardware can run the full pipeline using the included `models/yolo11n.onnx` via OpenCV DNN CPU (`~4.4 FPS` verified on ARM CPU):

```bash
git clone <YOUR_GITHUB_REPO_URL>
cd coers-emergency-edge
python3 -m venv venv && source venv/bin/activate
pip install -r requirements.txt

# 1. Fast Stage-1 CPU sanity check (no API key needed)
python3 eval_benchmark.py --cpu --edge-only --clip A19_rural_2w_hero

# 2. Full Stage 1 + Stage 2 run (requires GEMINI_API_KEY in .env or gcp-key.json)
cp .env.example .env   # add your GEMINI_API_KEY
python3 eval_benchmark.py --cpu

# 3. Launch the Web Command Deck (http://localhost:8000)
uvicorn app:app --host 0.0.0.0 --port 8000
```

> **Inspecting Results Without an API Key:** Complete cached Stage-1 and Stage-2 outputs for all 23 benchmark clips are committed in `outputs/benchmark_report.json` and `outputs/benchmark_summary.md`, and automatically load in the Command Deck's **Benchmark** modal.

### B. Native NVIDIA Jetson Orin Nano Build (TensorRT 11.4.1 FP16)
Tested on **NVIDIA Jetson Orin Nano 8 GB** (`MAXN_SUPER`, Ubuntu 24.04 ARM64, JetPack 7.2.2, CUDA 13.2, TensorRT 11.4.1.31):

```bash
./build_engine.sh                   # Compiles models/yolo11n.onnx -> models/yolo11n.engine (FP16)
python3 eval_benchmark.py           # Runs full 23-clip TensorRT + Gemini 3.8 Flash benchmark
uvicorn app:app --host 0.0.0.0 --port 8000
```

---

## 5. Data, Hardware BOM, Credits & Licensing

### PoC Benchmark Dataset (`n = 23` Indian CCTV Clips)
- **17 Indian Crash Clips (`A01–A20`):** 8 `P1_CRITICAL`, 6 `P2_SEVERE`, 3 `P3_MINOR` walk-aways across Day (8), Night IR/Glare (4), Rural (4), and Rain/Wet Road (1).
- **6 Hard Normal-Traffic Negatives (`N01–N06`):** Dense Indian urban junctions with pedestrians, buses, mixer trucks, auto-rickshaws, and two-wheeler weaving.
- *Dataset Note:* Clips are trimmed Indian road-traffic CCTV segments sourced from publicly available Indian road-accident/traffic research and online CCTV collections strictly for non-commercial hackathon evaluation; manifests and annotations are in `data/ground_truth.json`.

### Hardware & Pilot Cost Estimate (Indicative)
| Deployment Mode | Hardware / Components | Indicative CapEx | Post-Pilot OpEx |
| :--- | :--- | :--- | :--- |
| **Unwired Rural Blackspot Node (PoC Build)** | NVIDIA Jetson Orin Nano 8 GB Dev Kit + 512 GB NVMe SSD + Waveshare Aluminum Case + PSU | ~₹28,000–₹32,000 / node | ~15 W power (~₹120/mo) + 4G uplink + triggered cloud VLM fee |
| **Highway ATMS Control Room Hub (Target Production)** | On-prem rack GPU server (e.g., L40S / AGX-class) connected to existing NHAI 24-core OFC LAN | Amortized across blackspot corridor feeds | **No per-trigger API fee**; server power + IT O&M |

*(Multi-camera 4–8 stream capacity on a single Jetson Orin Nano is **projected** from single-stream 54.3 FPS throughput and has not yet been load-tested with concurrent RTSP decoding + optical flow.)*

### Credits & Open-Source Licensing (Guideline 01 / FAQ 15)
| Dependency / Asset | License | Role & Production Note |
| :--- | :--- | :--- |
| **Ultralytics YOLO11n** | **AGPL-3.0** | Used strictly for this open-source hackathon PoC. Because FastAPI serves outputs over a network, **commercial or government deployment requires either an Ultralytics enterprise license or swapping Stage 1 to an Apache-2.0 detector (e.g., RT-DETR or YOLOX)**—which requires zero downstream architectural changes. |
| **NVIDIA TensorRT / CUDA** | NVIDIA SLA | Native FP16 inference on Jetson Orin Nano (`ctypes libcudart`) |
| **OpenCV / NumPy / FastAPI / Pydantic** | Apache-2.0 / BSD / MIT | Video I/O, Farneback optical flow, ONNX CPU fallback, Web Command Deck |
| **Google Vertex AI (`gemini-3.8-flash`)** | Google Cloud Terms | Stage-2 PoC video triage (Global endpoint) |
| **MoRTH 2024 Road Accident Statistics & NHAI Circular 11.53/2023** | Public Government Data | Problem sizing and ATMS deployment context |

---

## 6. Results, Limitations & Honest Failure Analysis (Rule 02)

> **Important Statistical Disclosure:** This benchmark evaluates **`n = 23` clips with no held-out test split** (prompts and thresholds were iterated on these 23 clips). All numbers below represent a **Proof of Concept**, not clinical or field validation.

### Ablation Table (Measured Live on Jetson Orin Nano 8 GB)
| Pipeline Stage | Edge Speed | Crash Precision | Crash Recall | Crash F1 | Crash FPR | 108 Priority F1 | P3 Operator Queue |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Stage 1 Only (TensorRT + Kinematics/Flow) | 54.3 FPS (`18.42 ms`) | 17/23 (`0.739`) | 17/17 (`1.000`) | 0.850 | **6/6 (`1.000`)** | — | — |
| Stage 1 + Stage 2 (Legacy 5 Static JPEGs) | 56.3 FPS (`17.77 ms`) | 10/10 (`1.000`) | 10/17 (`0.588`) | 0.741 | 0/6 (`0.000`) | 0.667 | 3/3 |
| **Stage 1 + Stage 2 (Final v5 — High-Res Video @ 2 FPS)** | **54.3 FPS (`18.42 ms`)** | **14/14 (`1.000`)** | **14/17 (`0.824`)** | **0.903** | **0/6 (`0.000`)** | **0.833** (`10/14` rec) | **3/3** (`n=3`) |

- **Uncertainty Bounds:** Crash Recall `14/17 = 82.4%` (**Wilson 95% CI: `59.0%–93.8%`**). False Positive Rate `0/6 = 0.0%` (**two-sided 95% Clopper-Pearson upper bound: `45.9%`**).
- **4-Tier Exact Accuracy:** `16/23` (`69.6%`).
- **End-to-End Crash-to-Alert Latency:** **~20–45 seconds (typically ~25–30s)**, counting ~8–9s post-impact aftermath wait plus Stage-2 VLM verification (mean `10.7s` in final committed run). A tighter 12-second ring buffer is planned for Phase 2 (not altered here so submitted code matches reported numbers).
- **Indian Refiner Overhead:** Added **`~2.2 ms/frame`** (`16.26 ms` → `18.42 ms`, preserving 54.3 FPS).

### Rule 02 Stratified Performance
| Condition | Clips | Crash Recall | Crash FPR | 108 Dispatch Accuracy |
| :--- | :---: | :---: | :---: | :---: |
| Day | 14 (8 crash, 6 neg) | 6/8 (`0.750`) | 0/6 (`0.000`) | 12/14 (`0.857`) |
| Night (IR + Glare) | 4 | 3/4 (`0.750`) | — | 2/4 (`0.500`) |
| Rural | 4 | 4/4 (`1.000`) | — | 4/4 (`1.000`) |
| Rain / Wet Road | 1 | 1/1 (`1.000`) | — | 1/1 (`1.000`) |

### Where It Fails & Known Limitations (Disclosed Plainly)
1. **Stage-1 Score Overlap on Dense Urban Traffic (`6/6` Negative Triggers):** Stage-1 peak scores for crashes (`0.66–0.84`, median `0.77`) and hard urban negatives (`0.65–0.80`, median `0.76`) **completely overlap**—so no fixed threshold separates them via heuristics alone. Continuous multi-hour triggers/camera-hour have **not yet been measured**. This is why Phase 1 scopes deployment to **highway ATMS blackspot stretches** (lower clutter than urban junctions), adds a **60s per-camera cooldown**, and uses an **on-prem hub VLM** (no per-trigger API cost), while urban junctions wait for a Phase-2 distilled temporal edge classifier.
2. **4 Specific Benchmark Failures:**
   - `A20_night_ir_pillar` (`P1 → P0` miss): Distant background car skids into a pillar under 2:40 AM monochrome IR glare.
   - `A02_bus_clutter` (`P2 → P0` miss): Severe foreground occlusion in dense urban bus/auto clutter.
   - `A05_truck_spin` (`P2 → P0` miss): Brief peripheral sideswipe partially occluded by passing traffic.
   - `A08_night_2w` (`P2 → P3` under-tier): Crash detected (`t~15.0s`), but low-light glare hid victim immobility, routing to operator queue instead of priority 108 alert.
3. **Rain Sample Size:** Dataset contains **1 rain/wet-road crash (`A13`) and 0 rain-only negative clips**; monsoon rain FPR is unvalidated.
4. **Heuristic Auto-Rickshaw Baseline:** The HSV two-tone + aspect-ratio classifier is a heuristic baseline—disabled automatically on monochrome Night-IR frames and brittle to non-standard auto liveries; a fine-tuned Indian vehicle detector is planned for Phase 2.
5. **Cloud Residency & Privacy (PoC vs. Production):** This PoC runs `gemini-3.8-flash` on a **Global** Vertex AI endpoint (not Regional `asia-south1`), does not claim default Zero Data Retention, and sends unredacted triggered clips so victim posture cues remain legible. Production deployments either run **100% on-prem inside the ATMS Control Room LAN** or—for remote 4G rural nodes—target Regional Mumbai `asia-south1` (e.g., `gemini-3.5-flash`, unbenchmarked here, with caching disabled).

### Road Safety Impact Estimate (Assumption-Based Sensitivity Range)
Roadside CCTV covers only a small fraction of India's total highway network, making this a **blackspot-targeting tool** rather than nationwide coverage. On instrumented blackspots, assuming ~1 minute for automated detection + 1-click ATMS operator confirmation (~25–30s crash-to-alert + ~30s human confirm), pre-dispatch time saved depends directly on baseline bystander reporting delay:

| Assumed Bystander Call Delay (Blackspot) | Automated Operator-Confirmed Alert | Estimated Pre-Dispatch Time Saved |
| :---: | :---: | :---: |
| 5 min (busy daytime corridor) | ~1 min | **~4 min saved** |
| 10 min (moderate highway stretch) | ~1 min | **~9 min saved** |
| 20 min (rural / late-night blackspot) | ~1 min | **~19 min saved** |

### Pilot Plan: 4–8 Week Shadow Mode
Deploy one GPU hub node inside an NHAI ATMS / State Highway control room alongside existing operators for **4–8 weeks in Shadow Mode (zero live dispatch)**. Compare logged P1/P2/P3 alerts against actual patrol and 108 incident logs to measure real triggers/camera-hour, night/rain recall, local open-weight VLM accuracy, and operator confirmation time before enabling 1-click live dispatch.

---

## 7. Demo Video & Pitch Deck Links
- **2-Minute Demo Video:** `<ADD_LINK_BEFORE_SUBMISSION>`
- **Pitch Deck (≤10 Slides):** `<ADD_LINK_BEFORE_SUBMISSION>`
- **Hardware Build Photo:** `docs/jetson_hardware.jpg` *(add photo of Jetson Orin Nano in Waveshare aluminum enclosure)*

---

## 8. Team
- **Vignesh Raj** — Architecture, Jetson Orin Nano TensorRT edge pipeline, Gemini video triage, FastAPI Command Deck, and benchmark evaluation.

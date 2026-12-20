# CoERS Golden-Hour Edge

**Aftermath-Driven 4-Tier Trauma Triage & Operator Decision Support for Indian Highway CCTV**

*Submission for the **Road Safety Hackathon 2027** (CoERS / RBG Labs, IIT Madras & PanIIT Odisha Summit 2027)*  
**Theme 03 — Emergency Care that Saves Crash Victims**

> ### Evaluate in 3 Minutes (Quick Juror Guide)
> 1. **Inspect Locked 23-Clip Results (No API Key Needed):** Open [`outputs/benchmark_report.json`](outputs/benchmark_report.json) or [`outputs/benchmark_summary.md`](outputs/benchmark_summary.md).
> 2. **Run 1-Command CPU Sanity Check:** `python3 eval_benchmark.py --cpu --edge-only --clip A19_rural_2w_hero` (runs `models/yolo11n.onnx` via OpenCV DNN on any laptop; verified `4.4 FPS` ARM CPU / `13.3 FPS` x86 CPU).
> 3. **Watch the Working System (≤ 2 min):** [2-Minute Demo Video (Google Drive)](https://drive.google.com/file/d/1_38kiPCKRgSi4L2BKtlfqbSw_duU8LtE/view?usp=sharing) | **Pitch Deck:** [10-Slide Pitch Deck PDF (Google Drive)](https://drive.google.com/file/d/1Q2c90_Jd3IB0as0Z-buan4U7uurzXTAJ/view?usp=sharing) | **Idea Brief:** [Card 01 PDF (Google Drive)](https://drive.google.com/file/d/1bZFCIrj8py5s_wBYyQntWczMt4fJm_MG/view?usp=sharing)

---

## 1. Theme and Problem

### Theme & Road Users Protected
This project addresses **Theme 03: Emergency Care that Saves Crash Victims** (crash detection, emergency alerts, ambulance priority triage, trauma-hospital routing, and e-DAR-aligned first-responder readiness). It prioritizes the highest-fatality groups in India's MoRTH road crash profile: **rural road users (70.8% of deaths, 2024)**, **National Highway blackspots (36.6% of deaths on ~31% of accidents in 2024 and 2.14% of road length in 2025)**, **two-wheeler riders (46.2%, 2024)**, and **pedestrians (20.6%, 2024)**—together **66.8%** (> two-thirds) of fatalities, concentrated in working-age adults **18–45 (66.1%)**.

### Problem Definition
India's road crash lethality is high and rising—reaching **36.3 deaths per 100 accidents in 2024** (up from 21.6 in 2005) and **36.7 deaths per 100 accidents (~1.85 lakh deaths) in 2025** ([MoRTH Portal](https://morth.gov.in/en/road-accident-in-india) · [MoRTH 2025 Coverage](https://www.autocarpro.in/news/road-accidents-in-india-rise-33-percent-to-504-lakh-in-2025-fatalities-increase-43-percent-to-185-lakh-136594)). Delayed detection and emergency dispatch is one addressable factor inside the **Golden Hour**, where post-crash response breaks down in three concrete ways on Indian roads:

1. **Delayed Detection on Unmonitored / Night Corridors:** On rural and unwired highway stretches—especially during low-traffic night hours—emergency dispatch still depends on bystander calls to 108 (assumed **5–20 minutes**, to be measured in the pilot).
2. **False Alarms & Missing Post-Impact Severity Triage:** While thousands of highway CCTV cameras already exist—and NHAI's upgraded ATMS TMCS/VIDES are specified to detect accidents and stalled vehicles—in our tests heuristic single-stage screening fired on **all 6 dense-traffic negatives (6/6)**. Moreover, incident alerts without post-impact victim triage treat minor walk-away skids similarly to severe ejections, risking 108 ambulance misallocation.
3. **Trauma Routing & e-DAR Friction:** Manual police entry of crash type, vehicle mix, and GPS coordinates into MoRTH's e-DAR system slows trauma-centre readiness and cashless pre-authorization.

---

## 2. Solution Overview

**CoERS Golden-Hour Edge** is a **human-in-the-loop, 3-stage edge-to-VLM decision-support pipeline** that plugs into existing ATMS and roadside CCTV streams to deliver aftermath-verified trauma alerts for **ATMS Control Room operators, 108 EMRI dispatchers, and Highway Police**.

### Core Novelty (What Exists vs. What Is New)
Phone crash sensors, legacy Video Motion Detection (VMD), and NHAI's upgraded ATMS TMCS/VIDES detect that an incident occurred—focusing, per published specifications, on incident alerting and traffic enforcement rather than post-impact victim severity triage. **Golden-Hour Edge plugs into ATMS as a verification and triage layer:**

1. **Aftermath-Driven 4-Tier Human-in-the-Loop Decision Support:** Stage 2 evaluates **4–8 seconds** of post-impact video aftermath to route incidents into four operational tiers:
   - **`P1_CRITICAL`** → High-energy impact, fire/smoke, pedestrian struck, or immobile victims → **108 ALS + Level-1 Trauma Centre** (**1-click operator confirm**).
   - **`P2_SEVERE`** → Multi-vehicle collision or lane-blocking crash with injury risk → **108 BLS + Highway Police** (**1-click operator confirm**).
   - **`P3_MINOR`** → Real low-speed incident where road users visibly stand up and walk away → **routed to the human operator review queue + Police Traffic Assist (no auto-108 priority)**, protecting scarce 108 ambulances while preserving full human override if internal or delayed injury is suspected.
   - **`P0_FALSE_ALARM`** → Dense Indian traffic weaving, close overtaking, or routine braking → **suppressed (no 108 dispatch)**.
2. **Indian Road-User Perception Layer (`~2.2 ms/frame`):** Standard COCO-80 YOLO detectors lack an `auto-rickshaw` class and often mislabel fallen Indian two-wheelers as `car` or roadside shop awnings as `truck`. Stage 1 adds a lightweight heuristic baseline for **Indian `auto-rickshaw` (`cls_id=8`, auto-disabled on monochrome Night-IR frames)**, fallen-2W arbitration, shop-awning filters, and 12-frame per-track majority class voting.

### Who Uses It & Two-Tier Deployment Architecture
Under **NHAI ATMS Standards & Specifications 2023** ([PIB Release ID 1968447, 17 Oct 2023](https://www.pib.gov.in/PressReleaseIframePage.aspx?PRID=1968447)), National Highway corridors provision TMCS cameras every **1 km**, VIDES gantries every **10 km**, an Optical Fibre Cable (OFC) backbone, and **ATMS Command & Control Centres every 100 km** with dedicated traffic-police workstations.

- **Phase 1 Primary — Wired Highway ATMS Hub (Target Production):** Because OFC camera feeds already terminate inside the 100 km ATMS Control Centre, both Stage 1 and an on-prem open-weight video VLM (candidate: [`Qwen2.5-VL-7B-Instruct`](https://huggingface.co/Qwen/Qwen2.5-VL-7B-Instruct) [Apache-2.0] on a control-room GPU server; exact model/size license verified per publisher card before commercial use) run **100% inside the control-room LAN**—with **no per-trigger cloud API fee** (server CapEx and power/IT O&M apply) and raw footage kept on-premise. *(Target production architecture: local open-weight VLM accuracy and latency are **unbenchmarked** on these 23 clips and are the primary validation gate of our 4–8 week shadow-mode pilot. Dense 500-camera urban ICCCs are deferred to Phase 2 after training a distilled temporal Stage-1 edge filter.)*
- **Secondary — Unwired Rural Blackspots (PoC Hardware Build):** For unwired rural/state-highway blackspots without OFC backhaul—and to prove physical edge viability in this PoC—Stage 1 runs natively on a standalone **NVIDIA Jetson Orin Nano (8 GB)** at **54.3 FPS**, escalating triggered clips over 4G. *(Scope assumption: retrofitting requires an **existing camera + local power**; sites with no camera installed are out of scope.)*

---

## 3. How It Works

### Software & AI Pipeline
```text
Existing Roadside CCTV / NVR Stream (RTSP / MP4 — Zero New Poles on Retrofits)
        │
        ▼  STAGE 1 — ON-DEVICE EDGE (Jetson Orin Nano TensorRT 11.4.1 | 54.3 FPS)
┌────────────────────────────────────────────────────────────────────────────────┐
│ 1. YOLO11n FP16 TensorRT Engine via direct ctypes libcudart (no PyTorch)       │
│    (Verified 4.4 FPS ARM / 13.3 FPS x86 OpenCV DNN ONNX CPU fallback)          │
│ 2. Indian Road Refiner (~2.2 ms/f): auto-rickshaw HSV+AR, 2W fix, 12-f voting  │
│ 3. Vehicle Kinematics + 4x6 Farneback Optical Flow + Post-Impact Persistence   │
└───────┬────────────────────────────────────────────────────────────────────────┘
        │  Escalates candidate clip when shock_score >= 0.42
        ▼  STAGE 2 — HIGH-RES VIDEO AFTERMATH TRIAGE (DUAL PATH)
┌──────────────────────────────────────┬─────────────────────────────────────────┐
│ POC PATH (Cloud — Benchmarked Here)  │ TARGET PRODUCTION (Wired ATMS Hub)      │
│ • Vertex AI gemini-3.8-flash (Global)│ • On-prem local VLM (Qwen2.5-VL-7B,     │
│ • Native Video @ 2.0 FPS HIGH-RES    │   Apache-2.0) inside 100 km ATMS LAN    │
│ • ThinkingLevel.LOW + Pydantic JSON  │ • 100% on-prem; no per-trigger API fee  │
│ • ~20–45s crash-to-alert (~25–30s    │   (server CapEx & power/O&M apply)      │
│   typical; cloud PoC only)           │ • Unbenchmarked: shadow-mode gate       │
└───────┬──────────────────────────────┴─────────────────────────────────────────┘
        │  Suppresses P0 noise & separates P1/P2 trauma from P3 operator-queue
        ▼  STAGE 3 — DECISION SUPPORT & COMMAND DECK (FastAPI)
┌────────────────────────────────────────────────────────────────────────────────┐
│ 1. Haversine Trauma Routing -> Nearest Level-1/2 Hospital + ETA (NH-48 TN)     │
│ 2. Draft e-DAR-Aligned JSON + PM-JAY Flag (Simulated · 1-Click Confirm)        │
│ 3. Live MJPEG HUD + Impact-Anchored 5-Frame Strip + Auto 2x Impact ROI Zoom    │
└────────────────────────────────────────────────────────────────────────────────┘
```

### Hardware Connection & Wiring Diagram (PoC Build & Field Retrofit)
```text
[Existing Roadside CCTV / NVR]
       │  Cat6 Ethernet (RTSP Stream)
       ▼
[NVIDIA Jetson Orin Nano 8 GB + 500 GB NVMe SSD]
   • Housed in enclosed Waveshare Aluminum Alloy Case (integrated cooling fan)
   • Powered via standard external 15W DC adapter (no exposed PCB inside case)
       │
       ├──► (Wired ATMS Path) Existing OFC Backbone LAN ──► On-Prem Control-Room GPU Hub
       │
       └──► (Unwired Rural Path) 4G LTE Router / Wi-Fi  ──► Triggered Clip Escalation
                                                            & FastAPI Operator Command Deck
```

### Real vs. Simulated Components (Full Transparency)
| Component | Status in Repository | Notes |
| :--- | :--- | :--- |
| Jetson TensorRT 11.4.1 Inference & OpenCV ONNX CPU Fallback | **Real / Live** | `edge_detector.py` (`54.3 FPS` TRT / `4.4 FPS` ARM CPU / `13.3 FPS` x86 CPU) |
| Indian 2W / Auto-Rickshaw Refinement & Kinematics/Flow | **Real / Live** | `edge_detector.py` (`~2.2 ms/frame` overhead; auto classifier disabled in monochrome IR) |
| Stage-2 High-Res Video VLM Triage | **Real / Live (Cloud PoC)** | `vlm_triage.py` (`gemini-3.8-flash` Global endpoint; `GEMINI_API_KEY` or Vertex AI `gcp-key.json`; processed recorded clips only) |
| NH-48 Tamil Nadu Trauma Hospital Registry & Haversine ETA | **Real Coordinates / Simulated Dispatch** | `data/hospitals_tn.json` + `dispatch_router.py` |
| 108 EMRI Webhook, e-DAR Submission, PM-JAY Cashless Pre-Auth | **Simulated (Schema-Aligned)** | Outputs **e-DAR-aligned** JSON packet for 1-click operator confirm; live submission requires MoRTH / EMRI MoU |
| DPDP Face/Plate Redaction (`redact_evidence_frame`) | **Available Helper (Not Yet Wired)** | Implemented in `dispatch_router.py`; not applied to Stage-2 VLM upload (preserves victim posture cues) or current UI export; planned for Phase-2 export pipeline |

---

## 4. Setup and Run

### A. Quick Laptop / CPU Reproduction (No Jetson Required)
Evaluators without NVIDIA hardware can run the full pipeline using the committed `models/yolo11n.onnx` via OpenCV DNN CPU (tested on fresh clone):

**Linux / macOS:**
```bash
git clone https://github.com/vicky0220/coers-golden-hour-edge.git
cd coers-golden-hour-edge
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

**Windows (PowerShell):**
```powershell
git clone https://github.com/vicky0220/coers-golden-hour-edge.git
cd coers-golden-hour-edge
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt
python eval_benchmark.py --cpu --edge-only --clip A19_rural_2w_hero
python -m uvicorn app:app --host 0.0.0.0 --port 8000
```

> **Inspecting Results Without an API Key:** Complete cached Stage-1 and Stage-2 outputs for all 23 benchmark clips are committed in [`outputs/benchmark_report.json`](outputs/benchmark_report.json) and [`outputs/benchmark_summary.md`](outputs/benchmark_summary.md), and automatically load inside the Command Deck's **Benchmark** modal. *(If you run `--edge-only` on 1 clip, run `git checkout -- outputs/` before opening the UI to restore the full 23-clip benchmark modal.)*

### B. Native NVIDIA Jetson Orin Nano Build (TensorRT 11.4.1 FP16)
Tested on **NVIDIA Jetson Orin Nano 8 GB** (`MAXN_SUPER`, headless Ubuntu 24.04 ARM64, JetPack 7.2.2, CUDA 13.2, TensorRT 11.4.1.31):

```bash
./build_engine.sh                   # Compiles models/yolo11n.onnx -> models/yolo11n.engine (FP16)
python3 eval_benchmark.py           # Runs full 23-clip TensorRT + Gemini 3.8 Flash benchmark
uvicorn app:app --host 0.0.0.0 --port 8000
```

---

## 5. Data, Hardware BOM, Safety & Licensing

### PoC Benchmark Dataset (`n = 23` Recorded Indian CCTV Clips)
- **17 Indian Crash Clips (`A01–A20`):** 8 `P1_CRITICAL`, 6 `P2_SEVERE`, 3 `P3_MINOR` walk-aways across Day (8), Night IR/Glare (4), Rural (4), and Rain/Wet Road (1).
- **6 Hard Normal-Traffic Negatives (`N01–N06`):** Dense Indian urban junctions with pedestrians, buses, mixer trucks, auto-rickshaws, and two-wheeler weaving.
- *Dataset & Privacy Note:* This PoC processed **only recorded clips (no live government CCTV feeds)** trimmed from publicly available Indian road-accident/traffic collections strictly for non-commercial hackathon evaluation; clip metadata, conditions, and ground-truth labels are documented in [`data/ground_truth.json`](data/ground_truth.json).

### Itemized PoC Hardware BOM & Physical Safety
- **Enclosure & Electrical Safety:** The NVIDIA Jetson Orin Nano 8 GB board is fully enclosed inside a **Waveshare aluminum alloy case** with an integrated cooling fan and powered via a **standard external 15W DC adapter** (no exposed PCB inside the enclosure). See [`docs/jetson_hardware.jpeg`](docs/jetson_hardware.jpeg) for the physical build photo.

| Component (Actual PoC Build) | Specification | Indicative Cost (INR) |
| :--- | :--- | :---: |
| **Compute Board** | NVIDIA Jetson Orin Nano Developer Kit (8 GB unified memory) + standard external 15W DC adapter | ~₹22,000–₹25,000 |
| **Storage** | 500 GB NVMe M.2 SSD (OS, TensorRT engine, local clip buffer) | ~₹3,200–₹3,800 |
| **Enclosure & Cooling** | Waveshare Aluminum Alloy Case with cooling fan & camera holder | ~₹2,800–₹3,200 |
| **Total Unwired Rural Node CapEx** | **Complete enclosed edge node (excludes 4G router/data plan & existing camera)** | **~₹28,000–₹32,000** |

### Deployment Cost Comparison (Indicative)
| Deployment Mode | Hardware / Architecture | Indicative CapEx & Unit Cost | Post-Pilot OpEx & Scope |
| :--- | :--- | :--- | :--- |
| **Phase 1 Primary: Wired Highway ATMS Hub** | On-prem GPU server (e.g., L40S / AGX-class) inside existing 100 km ATMS Control Centre (OFC LAN) | **Server hardware to be quoted** (`per-camera cost = server CapEx ÷ blackspot cameras served`) | **No per-trigger cloud API fee**; server power + IT O&M apply. Local VLM accuracy validated in shadow mode. |
| **Secondary: Unwired Rural Blackspot (PoC Build)** | Standalone Jetson Orin Nano 8 GB node (BOM itemized above) | **~₹28,000–₹32,000 / node** (`~₹3.5k–₹8k/camera` projected across 4–8 streams; **excludes 4G plan**) | ~15W (~₹120/mo power) + 4G uplink + triggered cloud VLM fee. **Requires existing camera + local power** (no-camera sites out of scope). |

*(Multi-camera 4–8 stream capacity on a single Jetson Orin Nano is **projected** from single-stream 54.3 FPS throughput and has not yet been load-tested with concurrent RTSP decoding + optical flow.)*

### Credits & Open-Source Licensing
| Dependency / Source | License / Attribution | Role & Production Note |
| :--- | :--- | :--- |
| **Ultralytics YOLO11n** | [**AGPL-3.0**](https://github.com/ultralytics/ultralytics/blob/main/LICENSE) | Used strictly for this open-source hackathon PoC. Because FastAPI serves outputs over a network, **commercial or government deployment swaps Stage 1 to an Apache-2.0 detector (`RT-DETR` or `YOLOX`)**—requiring zero downstream architectural changes. |
| **NVIDIA TensorRT / CUDA** | NVIDIA SLA | Native FP16 inference on Jetson Orin Nano (`ctypes libcudart`) |
| **OpenCV / NumPy / FastAPI / Pydantic** | Apache-2.0 / BSD / MIT | Video I/O, Farneback optical flow, ONNX CPU fallback, Web Command Deck |
| **Google Vertex AI (`gemini-3.8-flash`)** | Google Cloud Terms | Stage-2 PoC video triage (Global endpoint) |
| **Target Local VLM ([`Qwen2.5-VL-7B-Instruct`](https://huggingface.co/Qwen/Qwen2.5-VL-7B-Instruct))** | **Apache-2.0** *(7B variant)* | Candidate on-prem ATMS hub VLM (**unbenchmarked** here — shadow-mode pilot gate); licenses vary by model family & parameter size and are verified per publisher model card before commercial deployment. |
| **MoRTH 2024 & 2025 Road Accident Statistics** | [morth.gov.in](https://morth.gov.in/en/road-accident-in-india) · [2025 Coverage](https://www.autocarpro.in/news/road-accidents-in-india-rise-33-percent-to-504-lakh-in-2025-fatalities-increase-43-percent-to-185-lakh-136594) | Public government statistics for problem sizing (year-labeled) |
| **NHAI ATMS Standards & Specifications 2023** | [PIB Release ID 1968447 (17 Oct 2023)](https://www.pib.gov.in/PressReleaseIframePage.aspx?PRID=1968447) | Verified primary source for 1 km TMCS, 10 km VIDES, OFC backbone, and 100 km Command & Control Centres |

---

## 6. Results, Limitations & Honest Failure Analysis

> **Important Statistical Disclosure:** This benchmark evaluates **`n = 23` recorded Indian CCTV clips with no held-out test split** (prompts and thresholds were iterated on these 23 clips). All numbers below come verbatim from [`outputs/benchmark_report.json`](outputs/benchmark_report.json) and represent a **Proof of Concept**, not clinical or field validation.

### Headline Metrics & Ablation Table (Measured Live on Jetson Orin Nano 8 GB)
- **P1 Critical 108-Alert Recall (Primary Trauma Headline):** **`7/8` (`87.5%`, Wilson 95% CI: `52.9%–97.8%`)** — 5 exact `P1_CRITICAL` (`62.5%` exact-tier recall) + 2 adjacent `P2_SEVERE` (`A03`, `A13`) that still triggered 108-level alerts; only `A20_night_ir_pillar` was missed.
- **Overall Crash Detection:** **`14/17` recall (`82.4%`, Wilson 95% CI: `59.0%–93.8%`)**, **`14/14` precision (`100%`)**, **`0.903 F1`** | **False Positive Rate:** **`0/6` (`0.0%`, two-sided 95% Clopper-Pearson upper bound: `45.9%`)**.
- **108 Priority Triage (`P1/P2` vs `P3/P0`):** **`10/14` recall (`71.4%`)**, **`10/10` precision**, **`0.833 F1`** | **Exact 4-Tier Accuracy:** **`16/23` (`69.6%`)** | **P3 Operator Queue:** **`3/3` (`n=3`)**.
- **Speed & Latency:** Jetson TensorRT 11.4.1 benchmark mean **`54.3 FPS` (`18.42 ms/frame`)** (single live UI runs vary slightly, e.g., `53.4 FPS` / `6.2s` VLM on `A19_rural_2w_hero`); Indian refiner overhead **`~2.2 ms/frame`** (`16.26 ms` → `18.42 ms`); verified CPU ONNX fallback **`4.4 FPS` ARM / `13.3 FPS` x86**. Cloud PoC end-to-end crash-to-alert latency: **`~20–45s` (`~25–30s` typical)**, counting ~8–9s post-impact aftermath wait + Stage-2 VLM verification (mean `10.7s`). Local on-prem VLM latency is unbenchmarked.

| Pipeline Stage | Edge Speed | Crash Precision | Crash Recall | Crash F1 | Crash FPR | 108 Priority F1 | P3 Operator Queue |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Stage 1 Only (TensorRT + Kinematics/Flow) | 54.3 FPS (`18.42 ms`) | 17/23 (`0.739`) | 17/17 (`1.000`) | 0.850 | **6/6 (`1.000`)** | — | — |
| Stage 1 + Stage 2 (Legacy 5 Static JPEGs) | 56.3 FPS (`17.77 ms`) | 10/10 (`1.000`) | 10/17 (`0.588`) | 0.741 | 0/6 (`0.000`) | 0.667 | 3/3 |
| **Stage 1 + Stage 2 (Final — High-Res Video @ 2 FPS)** | **54.3 FPS (`18.42 ms`)** | **14/14 (`1.000`)** | **14/17 (`0.824`)** | **0.903** | **0/6 (`0.000`)** | **0.833** (`10/14` rec) | **3/3** (`n=3`) |

### Locked 4-Tier Confusion Matrix (Exact: `16/23 = 69.6%`)
| Ground Truth \ Predicted | `P1_CRITICAL` | `P2_SEVERE` | `P3_MINOR` | `P0_FALSE` | Row Total |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`P1_CRITICAL`** | **5** | 2 *(still 108)* | 0 | 1 (`A20`) | 8 |
| **`P2_SEVERE`** | 1 (`A06`) | **2** | 1 (`A08`) | 2 (`A02`, `A05`) | 6 |
| **`P3_MINOR`** | 0 | 0 | **3** | 0 | 3 |
| **`P0_FALSE`** | 0 | 0 | 0 | **6** | 6 |

### Stratified Performance by Condition
| Condition | Clips | Crash Recall | Crash FPR | 108 Dispatch Accuracy |
| :--- | :---: | :---: | :---: | :---: |
| Day | 14 (8 crash, 6 neg) | 6/8 (`75.0%`) | 0/6 (`0.0%`) | 12/14 (`85.7%`) |
| **Night (IR + Glare — Weakest)** | **4** | **3/4 (`75.0%`)** | — | **2/4 (`50.0%`)** |
| Rural | 4 | 4/4 (`100%`) | — | 4/4 (`100%`) |
| Rain / Wet Road (`n=1`) | 1 | 1/1 (`100%`) | — | 1/1 (`100%`) |

### Where It Fails & Known Limitations (Disclosed Plainly)
1. **Stage-1 Score Overlap on Dense Urban Traffic (`6/6` Negative Triggers):** Stage-1 peak scores for crashes (`0.66–0.84`, median `0.77`) and hard urban negatives (`0.65–0.80`, median `0.76`) completely overlap—so heuristics alone cannot separate them. Continuous multi-hour triggers/camera-hour have **not yet been measured**. This is why Phase 1 scopes to highway ATMS blackspot stretches with a **60s per-camera cooldown** and an **on-prem hub VLM**, while dense urban junctions wait for a Phase-2 distilled temporal edge filter.
2. **Night Is Both Our Highest-Value Target and Weakest Condition:** Night shows **`3/4` crash recall** and **`2/4` 108 accuracy** at `n = 4`, making night-IR performance a named KPI and the primary local-VLM validation gate in our shadow-mode pilot.
3. **4 Specific Benchmark Failures:**
   - `A20_night_ir_pillar` (`P1 → P0` miss): Distant background car skids into a pillar under 2:40 AM monochrome IR glare.
   - `A02_bus_clutter` (`P2 → P0` miss): Severe foreground occlusion in dense urban bus/auto clutter.
   - `A05_truck_spin` (`P2 → P0` miss): Brief peripheral sideswipe partially occluded by passing traffic.
   - `A08_night_2w` (`P2 → P3` under-tier): Crash detected (`t~15.0s`), but low-light glare hid victim immobility, routing to operator queue instead of priority 108 alert.
4. **Rain Sample Size & Heuristic Auto Classifier:** Dataset contains **1 rain/wet-road crash (`A13`) and 0 rain-only negative clips** (monsoon rain FPR is unvalidated). The HSV auto-rickshaw classifier is an unquantified heuristic baseline (automatically disabled on monochrome Night-IR frames); Phase 2 replaces it with a fine-tuned Indian detector.
5. **Cloud Residency & Privacy (PoC vs. Production):** This PoC processed **only recorded clips (no live government feeds)** on a Vertex AI **Global** endpoint without default Zero Data Retention, sending unredacted clips so victim posture cues remain legible. Production ATMS hubs keep raw video **100% on-prem** inside the control-room LAN and wire `redact_evidence_frame()` into exported evidence packets; remote 4G rural nodes target a Regional Mumbai `asia-south1` endpoint (unbenchmarked here).

### Road Safety Impact (Two Aligned Mechanisms — No Unverified Mortality Claim)
- **Primary Measurable Target:** Reduction in **median crash-to-108-dispatch time** on covered stretches against a baseline measured in the pilot. *Causal chain: earlier verified dispatch and accurate trauma routing → earlier definitive trauma care inside the Golden Hour.*
- **Mechanism 1 — Unwired / Unmonitored Blackspots (Jetson Path):** Compresses real bystander detection delay on instrumented blackspots (a small fraction of total highway length). Assuming `~1 min` for automated alert + 1-click confirmation (`~25–30s` + `~30s`), sensitivity across assumed `5 / 10 / 20 min` bystander delays (baseline to be measured at an unwired pilot site) is **`~4 / ~9 / ~19 minutes` saved pre-dispatch**.
- **Mechanism 2 — Wired Highway ATMS Corridors (On-Prem Hub Path):** Where deployed, ATMS (TMCS/VIDES) is specified to detect incidents; our value here is **aftermath triage accuracy** (ALS vs. BLS vs. Operator Queue; right Level-1 trauma hospital), **false-alarm suppression**, and **pre-filled e-DAR-aligned packets**.

### Pilot Plan: 4–8 Week Shadow Mode (No Live Dispatch)
Deploy one GPU hub node inside an NHAI ATMS / State Highway control room alongside existing operators for **4–8 weeks in Shadow Mode (no live dispatch)**. Compare logged P1/P2/P3 alerts against patrol and 108 logs to measure: **median baseline dispatch delay**, **Stage-1 triggers/camera-hour**, **operator alerts/camera-hour**, **108 override rate**, **P1/P2 operator agreement**, **operator confirm time**, **night/rain recall**, and **open-weight local VLM parity** before enabling 1-click live dispatch.

---

## 7. Demo Video, Pitch Deck & Submission Links
- **2-Minute Demo Video (Google Drive):** https://drive.google.com/file/d/1_38kiPCKRgSi4L2BKtlfqbSw_duU8LtE/view?usp=sharing
- **Pitch Deck — 10 Slides PDF (Google Drive):** https://drive.google.com/file/d/1Q2c90_Jd3IB0as0Z-buan4U7uurzXTAJ/view?usp=sharing
- **Card 01 Idea Submission PDF (Google Drive):** https://drive.google.com/file/d/1bZFCIrj8py5s_wBYyQntWczMt4fJm_MG/view?usp=sharing
- **GitHub Repository:** https://github.com/vicky0220/coers-golden-hour-edge
- **Hardware Build Photo:** [`docs/jetson_hardware.jpeg`](docs/jetson_hardware.jpeg) *(Jetson Orin Nano 8 GB in enclosed Waveshare aluminum case)*

---

## 8. Team

| Member | Role & Credentials | Build Ownership ("Who Built What") |
| :--- | :--- | :--- |
| **Vignesh A** | **System Architect & Edge AI Lead**<br>Process & Business Consultant, Infosys Consulting · B.E. (MIT Chennai) · MBA (IIM Raipur) · 10+ yrs CCTV domain exposure | NVIDIA Jetson Orin Nano TensorRT 11.4.1 FP16 engine (`54.3 FPS`) & verified CPU ONNX fallback, `~2.2 ms/f` Indian auto-rickshaw/2W refiner, Stage-2 Gemini 3.8 Flash video triage pipeline, and FastAPI Command Deck (`2×` ROI zoom & live HUD). |
| **Anirudh MR** | **Analytics, Evaluation & Unit-Economics Lead**<br>Business Consultant, ZS Associates · B.E. (MIT Chennai) · Digital Analytics, Data Engineering & Modeling | 23-clip benchmark & confusion-matrix audit (Wilson/Clopper-Pearson 95% CIs, stratified condition & failure analysis), NH-48 trauma Haversine routing & simulated e-DAR schema mapping, and ATMS Hub vs. Rural Jetson cost & shadow-pilot KPI model. |
| **Anamika Uniyal** | **Research, Dataset Curation & Operator UX Lead**<br>Content Creator · B.Sc. Physics · User Research & Storytelling | MoRTH 2024/2025 & NHAI ATMS (PIB `1968447`) primary evidence synthesis, 23-clip Indian CCTV curation & 4-tier ground-truth labeling (`P1/P2/P3/P0`), human-in-the-loop `P3` operator queue UX framing, and 2-minute live demo script & pitch narrative. |

*Prior Road-Safety & Surveillance Track Record: Top 150 Nationwide — Gujarat Police Sentinel Hackathon 2026 (`7,000+` entries).*

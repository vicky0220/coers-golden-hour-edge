# CoERS Emergency-Edge Benchmark Report
- **Edge Backend:** `TensorRT-11.4.1.31-Native` (18.42 ms/frame | **54.3 FPS**)
- **Stage 2 VLM:** `gemini-3.8-flash (video@2.0fps HIGH-RES LOW)` (23/23 clips verified | mean 10714.3 ms)

## Ablation: Edge-Only vs. Two-Stage Edge + High-Res Video VLM
| Pipeline Stage | Precision | Recall | F1 | False Positive Rate |
| :--- | :---: | :---: | :---: | :---: |
| Stage 1 Only (Edge TensorRT + Kinematics/Flow) | 0.739 | 1.000 | 0.850 | 1.000 |
| **Stage 1 + Stage 2 (Crash Detection)** | **1.000** | **0.824** | **0.903** | **0.000** |
| **Stage 1 + Stage 2 (108 Ambulance Triage: P1/P2 vs P3/P0)** | **1.000** | **0.714** | **0.833** | **0.000** |

- **4-Tier Exact Accuracy:** `69.6%` | **P3 Walk-Away 108 Spam Prevented:** `3/3`

## 4-Tier Confusion Matrix (Rows = Ground Truth, Cols = Predicted)
| GT \\ Pred | P1_CRITICAL | P2_SEVERE | P3_MINOR | P0_FALSE_ALARM |
| :--- | :---: | :---: | :---: | :---: |
| **P1_CRITICAL** | 5 | 2 | 0 | 1 |
| **P2_SEVERE** | 1 | 2 | 1 | 2 |
| **P3_MINOR** | 0 | 0 | 3 | 0 |
| **P0_FALSE_ALARM** | 0 | 0 | 0 | 6 |

## Rule 02 Stratified Performance (Honest Indian CCTV Conditions)
| Condition | Clips | Crash Recall | Crash FPR | 108 Dispatch Accuracy |
| :--- | :---: | :---: | :---: | :---: |
| day | 14 | 0.750 | 0.000 | 0.857 |
| night | 4 | 0.750 | 0.000 | 0.500 |
| rain | 1 | 1.000 | 0.000 | 1.000 |
| rural | 4 | 1.000 | 0.000 | 1.000 |

*Honesty disclosure: Dataset contains 1 rain/wet-road crash clip (`A13`) and 0 rain-only negative clips.*
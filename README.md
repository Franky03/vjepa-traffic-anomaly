# V-JEPA 2 Traffic Anomaly Detection (CCTV)

Real-world fixed-camera traffic anomaly detection (fleeing vehicles, evasive maneuvers, wrong-way driving, and motorcycle crashes) using Meta's frozen **V-JEPA 2 (`facebook/vjepa2-vitg-fpc64-384`)** backbone, a lightweight **Temporal MIL (Multiple Instance Learning)** head (~5 MB), and **YOLO11 + ByteTrack** vehicle kinematics & RoI localization.

---

## Why not Zero-Shot or YOLO-only?

When testing on real street surveillance cameras, two naive baselines fail immediately:
- **YOLO + Kinematics alone** triggers constant false alarms on normal busy intersections (`487.5 FP/hour`) whenever cars turn, merge, or accelerate at green lights.
- **V-JEPA 2 Zero-Shot** detects visual motion changes, but without supervision it cannot separate *busy normal traffic* from *anomalies* at a fixed global threshold (`20.0%` recall).

Keeping **V-JEPA 2 frozen** and training a lightweight **Temporal MIL head** (with camera-residual embeddings, temporal velocity, hard-negative mining, and multiplicative RoI/kinematic gating) solves both problems at a **fixed global threshold (`0.50`)** — no per-video min-max normalization.

---

## Architecture

```mermaid
flowchart LR
    A["Fixed CCTV Stream / Video"] --> B["V-JEPA 2 ViT-g 384 (Frozen)"]
    A --> C["YOLO11s + ByteTrack (Cars & Motorcycles)"]
    B --> D["Window Embeddings + Camera Residual + Velocity"]
    B --> E["24x24 Spatial Token Delta Map"]
    D --> F["Temporal MIL Head (Conv1d + MLP, ~5 MB)"]
    C --> G["Kinematics (Rel. Speed, Accel, Flow Vector)"]
    E --> H["Vehicle RoI Energy"]
    F --> I["Multiplicative Gated Fusion (Fixed Thr = 0.50)"]
    G --> I
    H --> I
    I --> J["Actionable Alert + 10s Evidence Clip + Vehicle Zoom"]
```

---

## Ablation Benchmark

Evaluated on **30 unseen official UCF-Crime test cameras** (`15 RoadAccidents` with frame-level ground truth + `15 Normal_Videos`, same `320×240` CCTV resolution) plus **4 busy urban street cameras** (out-of-domain *hard negatives*), all using a **fixed global threshold**:

| Method | Window ROC-AUC | Video ROC-AUC | Event Recall | Mean Latency | FP/h (UCF Normal) | FP/h (Busy Streets) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Kinematics Only (YOLO11 + ByteTrack)** | `0.672` | `0.858` | `86.7%` | `2.62s` | `107.2` | `487.5` |
| **V-JEPA 2 Zero-Shot (Intra-Camera)** | `0.761` | `0.827` | `20.0%` | `4.62s` | `17.9` | `37.5` |
| **V-JEPA 2 + MIL (Visual Only)** | **`0.865`** | **`0.991`** | **`93.3%`** | **`1.74s`** | **`0.0`** | `75.0` |
| **Hybrid (V-JEPA 2 + MIL + RoI + Kinematics)** | **`0.857`** | **`0.991`** | **`93.3%`** | **`1.89s`** | **`0.0`** | `75.0` |

> **Hard-Negative Fine-Tuning (Leave-One-Street-Camera-Out):** adding real busy urban street cameras as hard negatives pushes Window ROC-AUC to **`0.862–0.873`**, raises event precision to **`90.9%–100%`**, and drops 3 of 4 unseen busy avenues to `0.000` max probability.

![Ablation Chart](assets/ablation_chart.png)

### Probability Timelines on Unseen Test Cameras (Fixed Threshold = `0.50`)

Red shaded intervals mark official UCF-Crime ground-truth anomaly timestamps; green plots are completely unseen normal cameras (`0` false alarms):

![Test Timelines](assets/test_timelines.png)

---

## Project Structure

```text
vjepa-traffic-anomaly/
├── assets/
│   ├── ablation_chart.png
│   ├── precision_upgrade_chart.png
│   ├── test_timelines.png
│   ├── demo_motos_avenida_zoom.jpg
│   └── demo_x_post.mp4
├── weights/
│   └── mil_vjepa_head.pt                  # Trained Temporal MIL head (~5 MB)
├── src/
│   ├── download_model.py                  # Download V-JEPA 2 ViT-g 384 safetensors
│   ├── fetch_ucf_dataset.py               # HTTP Range extractor for UCF-Crime splits
│   ├── extract_ucf_features.py            # Batched V-JEPA 2 feature & spatial map extractor
│   ├── extract_kinematics.py              # YOLO11 + ByteTrack kinematics & RoI energy
│   ├── train_mil_vjepa.py                 # Supervised Temporal MIL trainer & evaluator
│   ├── train_hard_neg_mil.py              # Street hard-negative LOOCV & Precision/F0.5 eval
│   ├── run_ablation.py                    # 4-way ablation benchmark & operational metrics
│   └── build_monitoring_dashboard.py      # 10s H.264 evidence clips, vehicle zoom & web UI
├── pyproject.toml
├── LICENSE
└── README.md
```

---

## Quickstart

Requires Python 3.11–3.12, [`uv`](https://docs.astral.sh/uv/), and `ffmpeg`.

```bash
# 1. Install dependencies
uv sync --python 3.12

# 2. Download V-JEPA 2 ViT-g 384 safetensors (~3.9 GB) & UCF-Crime CCTV splits
uv run python src/download_model.py
uv run python src/fetch_ucf_dataset.py

# 3. Extract V-JEPA 2 features + kinematics, train MIL head, and run benchmark
uv run python src/extract_ucf_features.py --batch-size 4
uv run python src/train_mil_vjepa.py
uv run python src/extract_kinematics.py
uv run python src/run_ablation.py

# 4. Generate 10s H.264 evidence clips, vehicle zoom snapshots & web dashboard
uv run python src/build_monitoring_dashboard.py
python3 -m http.server 8080 --directory outputs_system/dashboard
```

---

## Next Steps
- **Overlapping inference windows (`stride = 0.5s–1.0s`)** so 2-window temporal persistence filters single-frame glitches without hurting recall on short 2s incidents.
- **Live RTSP ingestion** with a 10-second circular ring buffer + webhook alerts (Telegram/Slack).
- **Urban motorcycle chase dataset** with Brazilian street CCTV cameras (day/night/rain hard negatives).

## License
MIT

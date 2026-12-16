# Traffic CV — Small Vehicle Detection & Custom Multi-Object Tracking

End-to-end Python 3.12 pipeline for detecting and tracking small moving two-wheelers (`motorcycle`, `bicycle`) in `1280×720` @ `10 FPS` traffic footage using **YOLO11s** with curved ROI tiling and a **custom Kalman Filter + Hungarian** multi-object tracker.

For detailed architecture notes, motion-model design, and benchmark results, see [`vehicle_tracking/README.md`](vehicle_tracking/README.md).

---

## Project Structure

```text
.
├── clip_720p_10fps.mp4              # Sample 1280x720 @ 10 FPS traffic clip
├── vehicle_tracking/
│   ├── main.py                      # CLI entry point
│   ├── config.py                    # Pipeline, ROI, tiling, and tracker configs
│   ├── detector.py                  # YOLO11s detector with tiled ROI inference
│   ├── tracker.py                   # Custom multi-object tracker & lifecycle
│   ├── kalman_filter.py             # 8-state Constant-Velocity Kalman Filter
│   ├── association.py               # Hungarian assignment & motion/distance gating
│   ├── video_processor.py           # Video I/O, clip splitting, and stats export
│   ├── utils/                       # Geometry, tiling, and visualization helpers
│   ├── models/yolo11s.pt            # Pretrained YOLO11s weights
│   └── requirements.txt             # Python dependencies
└── README.md
```

---

## Prerequisites

- **Python 3.12**
- Optional: **CUDA-capable GPU** with PyTorch CUDA wheels for faster inference (`--device cuda`)

---

## How to Run

### 1. Create and activate a virtual environment

**Windows (PowerShell):**
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

**macOS / Linux:**
```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 2. Install dependencies

```bash
pip install -r vehicle_tracking/requirements.txt
```

### 3. Run the tracking pipeline

Run with the default input video (`clip_720p_10fps.mp4`):

```bash
python vehicle_tracking/main.py
```

Or specify a custom input/output path and options:

```bash
python vehicle_tracking/main.py --input clip_720p_10fps.mp4 --output vehicle_tracking/output/tracked_output.mp4 --device auto
```

### CLI Options

| Flag | Default | Description |
| :--- | :--- | :--- |
| `--input` | `clip_720p_10fps.mp4` | Path to input MP4 video |
| `--output` | `vehicle_tracking/output/tracked_output.mp4` | Path to annotated output MP4 |
| `--stats` | `vehicle_tracking/output/tracking_stats.json` | Path to tracking summary JSON |
| `--model` | `yolo11s.pt` | YOLO model weights path or name |
| `--conf` | `0.20` | Detection confidence threshold |
| `--clip-seconds` | `10.0` | Split output into N-second clips (`0` to disable) |
| `--device` | `auto` | Inference device (`auto`, `cuda`, or `cpu`) |
| `--no-roi` | `False` | Disable curved ROI polygon filtering |
| `--no-tiling` | `False` | Disable overlapping ROI tiling |
| `--show-tentative` | `False` | Render unconfirmed tentative tracks |

---

## Output

After execution, results are saved to:
- `vehicle_tracking/output/tracked_output.mp4` — Annotated video with bounding boxes, track IDs, trajectories, ROI overlay, and HUD
- `vehicle_tracking/output/clips/` — Split 10-second input/tracked clip pairs (when `--clip-seconds > 0`)
- `vehicle_tracking/output/tracking_stats.json` — Detection counts, track counts, and throughput metrics

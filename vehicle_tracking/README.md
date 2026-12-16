# Small Vehicle Detection & Custom Multi-Object Tracking

End-to-end Python 3.12 pipeline for detecting and tracking small moving two-wheelers (motorcycles and bicycles) in `1280×720` @ `10 FPS` traffic footage, featuring a **custom-built** Kalman + Hungarian multi-object tracker (no ByteTrack, DeepSORT, SORT, Norfair, or OpenCV built-in trackers).

---

## 1. Video Source & Scene Characteristics
- **Input clip**: `clip_720p_10fps.mp4` (`1280×720`, `10.0 FPS`, `395 frames`, `39.50 s`, elevated static bridge/overpass camera looking down an urban multi-carriageway arterial road).
- **Target objects**: Two-wheelers (`motorcycle`, `bicycle`) traveling top-to-bottom along the curved center-right carriageway (`x ≈ 670–775` at `y = 55`, widening to `x ≈ 365–850` at `y = 720`).
- **Observed challenges**:
  - Distant motorcycles near `y = 60–220` are **12×18 px to 22×32 px** in heavy atmospheric haze and sunlit concrete glare.
  - At **10 FPS**, near-camera bikes travel **20–45 px/frame** (often yielding `0.0` frame-to-frame IoU), while distant bikes move only **2–8 px/frame**.
  - Cars/MPVs sharing the center lane (`00:15–00:31`) and adjacent expressway traffic (`x < 500`) must be excluded.

---

## 2. Assumptions ("Small" and "Moving")
- **Small**: Targets whose bounding-box dimensions fall under roughly `40×40 px` (in this clip, `12×18 px` to `35×50 px` across the upper two-thirds of the carriageway).
- **Moving**: A track is confirmed only after `≥ 3` matched detections (`min_hits_to_confirm = 3`) **and** passing a multi-frame temporal displacement check:
  - Net displacement `≥ max(12.0 px, 0.35 × mean_box_diagonal)` over `≥ 3` observed frames.
  - Path efficiency (`net_displacement / cumulative_path_length`) `≥ 0.45` to reject stationary bounding-box jitter from parked vehicles or static background edges.

---

## 3. Detection & Small-Object Strategy
- **Detector**: Pretrained **YOLO11s** (`yolo11s.pt`, COCO classes `1: bicycle`, `3: motorcycle`) — lightweight enough for single-GPU/CPU execution while preserving stronger small-object FPN features than nano variants.
- **Curved ROI Filtering**: A 6-point polygon hugs the center-right two-wheeler carriageway, excluding ~60% of background pixels (expressway cars, trees, smoke, buildings).
- **Overlapping ROI Tiling**: The ROI bounding region is partitioned into `384×384` tiles with `25%` overlap (plus 1 full-ROI pass for larger near-camera bikes) and batched into a single `model.predict()` call. Resizing `384×384` tiles to `imgsz=640` provides ~`1.67×` effective zoom on distant motorcycles without upscaling the entire 720p frame.
- **Tile Merging**: Duplicate detections across overlapping tiles are merged via custom **IoU (`0.45`) + IoS (`0.70`, Intersection-over-Smaller)** NMS to suppress partial border-clipped boxes.

---

## 4. Custom Tracker Design (`kalman_filter.py`, `association.py`, `tracker.py`)
- **Motion Model**: Custom 8-state Constant-Velocity Kalman Filter `[cx, cy, w, h, vx, vy, vw, vh]^T` with size-adaptive process noise `Q` and measurement noise `R` (floored at `18 px` scale so tiny distant bikes retain stable uncertainty).
- **Association Cost & Gating**: `scipy.optimize.linear_sum_assignment` (Hungarian algorithm) over a weighted cost:
  - `0.45 × normalized_center_distance + 0.35 × (1 - IoU) + 0.20 × motion_direction_cost`
  - Size- and occlusion-adaptive distance gating (`max(35 px, 2.2 × diag) × (1 + 0.25 × missed_frames)`) handles large 10 FPS inter-frame jumps while rejecting implausible matches and `> 125°` direction reversals.
- **Two-Stage Matching & Lifecycle**:
  - Stage A matches `CONFIRMED` + `LOST` tracks first; Stage B matches `TENTATIVE` tracks against remaining detections (preventing unconfirmed noise from stealing IDs).
  - `TENTATIVE` → `CONFIRMED` (after `3` hits + motion verification, assigning sequential display IDs `1, 2, 3...`).
  - `CONFIRMED` → `LOST` on missed frames, coasting on Kalman prediction for up to `max_age_confirmed = 8` frames (`0.8 s` at 10 FPS) before deletion; `TENTATIVE` tracks expire after `max_age_tentative = 2` missed frames.

---

## 5. Measured Throughput & Hardware
Measured on `clip_720p_10fps.mp4` (`395` frames, `1280×720`, `10.0 FPS`, split into four `10s` clips):
- **Hardware**: Intel64 16-logical-core CPU (Windows 11, Python 3.12.0, `torch 2.15.0+cpu`) — *Note: CUDA GPU execution (`RTX 3050 Laptop GPU`) is supported via `--device cuda` when PyTorch CUDA wheels are installed.*
- **Total Detections**: `478` (`148 + 37 + 66 + 227` across clips 1–4)
- **Total Unique Tentative Tracks**: `41`
- **Total Confirmed Moving Vehicles Across Clips**: `27` (`8 + 2 + 6 + 11` across clips 1–4)
- **Total Wall Time**: `93.87 s`
- **Measured Throughput**: `4.21 FPS` end-to-end (`4.58 FPS` inference + tracking) on CPU.

---

## 6. Known Failure Modes & Next-Week Priorities
1. **Far-Horizon Haze (`y < 100`)**: Motorcycles emerging from under the distant overpass (`< 12×15 px` in low-contrast haze) are not consistently detected until `y ≈ 100–120`.
2. **Extended Misses Across Concrete Glare (`> 0.8 s`)**: When a distant bike drops out for `> 8` consecutive frames over the bright concrete transition, its track expires and a new ID is assigned on re-detection.
3. **Perspective Acceleration at Bottom Exit**: Because apparent pixel velocity increases nonlinearly near `y = 720`, a constant-velocity Kalman filter slightly under-predicts displacement during near-camera occlusions.

**With another week, I would fix first**: (1) Fine-tune YOLO11s on top-down traffic two-wheeler crops (or VisDrone/custom frames) to boost recall in the `y < 120` haze zone, (2) replace pixel-space constant-velocity with a **homography-rectified (bird's-eye) Kalman filter** so physical velocity stays constant across perspective depth, and (3) export to **ONNX/TensorRT FP16** on GPU for real-time (`> 25 FPS`) throughput.

---

## 7. Setup & Run Instructions (Python 3.12)
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r vehicle_tracking\requirements.txt
python vehicle_tracking\main.py --input vehicle_tracking\input\clip_720p_10fps.mp4
```
Outputs are written to `vehicle_tracking/output/tracked_output.mp4` and `vehicle_tracking/output/tracking_stats.json`.

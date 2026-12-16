"""Configuration dataclasses for the small-vehicle detection and tracking pipeline."""

from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Tuple


@dataclass
class DetectorConfig:
    """Configuration for the pretrained YOLO object detector."""

    model_path: str = "yolo11s.pt"
    # COCO class IDs: 1 = bicycle, 3 = motorcycle
    target_classes: Tuple[int, ...] = (1, 3)
    class_names: dict = field(default_factory=lambda: {1: "bicycle", 3: "motorcycle"})
    conf_threshold: float = 0.20
    nms_iou_threshold: float = 0.45
    ios_containment_threshold: float = 0.70
    imgsz: int = 416
    device: str = "auto"  # "auto", "cuda", "cpu"
    half: bool = True  # FP16 on CUDA for higher throughput


@dataclass
class ROIConfig:
    """Region of Interest (ROI) polygon to exclude irrelevant background."""

    enabled: bool = True
    # Polygon in 1280x720 pixel coordinates hugging the curved center-right
    # two-wheeler carriageway from the distant overpass (y=55) to bottom exit (y=720).
    polygon: List[Tuple[int, int]] = field(
        default_factory=lambda: [
            (670, 55),
            (775, 55),
            (775, 260),
            (850, 720),
            (365, 720),
            (550, 260),
        ]
    )


@dataclass
class TilingConfig:
    """Overlapping tile generation parameters for small-object detection."""

    enabled: bool = True
    tile_width: int = 384
    tile_height: int = 384
    overlap_ratio: float = 0.25
    include_full_roi_pass: bool = True
    min_roi_intersection_ratio: float = 0.05


@dataclass
class TrackerConfig:
    """Custom Kalman + Hungarian tracker lifecycle and association parameters."""

    # Association cost weights (should sum to ~1.0)
    weight_center_dist: float = 0.45
    weight_iou: float = 0.35
    weight_motion_consistency: float = 0.20

    # Gating thresholds
    max_gating_cost: float = 0.85
    base_center_gate_px: float = 35.0
    box_diag_gate_factor: float = 2.2
    max_direction_reversal_deg: float = 125.0

    # Track lifecycle thresholds
    min_hits_to_confirm: int = 3
    max_age_confirmed: int = 8  # 0.8s at 10 FPS for temporary occlusions
    max_age_tentative: int = 2

    # Kalman filter noise multipliers (relative to bounding box size)
    std_weight_position: float = 0.05
    std_weight_velocity: float = 0.025
    measurement_noise_weight: float = 0.06


@dataclass
class MotionFilterConfig:
    """Temporal displacement-based moving vehicle verification."""

    min_frames_for_motion_check: int = 3
    min_net_displacement_px: float = 12.0
    min_relative_displacement: float = 0.35  # fraction of mean box diagonal
    min_path_efficiency: float = 0.45  # net_disp / cumulative_path_len


@dataclass
class VisualizationConfig:
    """Output video annotation and overlay settings."""

    show_tentative: bool = False
    show_lost: bool = True
    show_trajectories: bool = True
    max_trajectory_length: int = 20
    show_roi: bool = True
    show_hud: bool = True
    box_thickness: int = 2
    font_scale: float = 0.55


@dataclass
class PipelineConfig:
    """Top-level configuration aggregating all pipeline stages."""

    input_video: str = str(Path(__file__).resolve().parent.parent / "clip_720p_10fps.mp4")
    output_video: str = str(Path(__file__).resolve().parent / "output" / "tracked_output.mp4")
    clips_dir: str = str(Path(__file__).resolve().parent / "output" / "clips")
    stats_json: str = str(Path(__file__).resolve().parent / "output" / "tracking_stats.json")
    clip_duration_sec: float = 10.0
    detector: DetectorConfig = field(default_factory=DetectorConfig)
    roi: ROIConfig = field(default_factory=ROIConfig)
    tiling: TilingConfig = field(default_factory=TilingConfig)
    tracker: TrackerConfig = field(default_factory=TrackerConfig)
    motion_filter: MotionFilterConfig = field(default_factory=MotionFilterConfig)
    visualization: VisualizationConfig = field(default_factory=VisualizationConfig)

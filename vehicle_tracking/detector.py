"""Pretrained YOLO detector with ROI-aware overlapping tiling and NMS merging."""

import os
from pathlib import Path
from typing import List, Optional, Tuple
import numpy as np
import torch

os.environ.setdefault(
    "YOLO_CONFIG_DIR",
    str(Path(__file__).resolve().parent / "models" / ".ultralytics"),
)
from ultralytics import YOLO

from config import DetectorConfig, ROIConfig, TilingConfig
from utils.geometry import filter_detections_by_roi, nms_merge_detections
from utils.tiling import generate_roi_tiles, map_tile_boxes_to_frame


class SmallVehicleDetector:
    """Detects two-wheelers (motorcycles, bicycles) using YOLO11 with overlapping ROI tiling."""

    def __init__(
        self,
        det_cfg: DetectorConfig,
        roi_cfg: ROIConfig,
        tiling_cfg: TilingConfig,
    ) -> None:
        self.det_cfg = det_cfg
        self.roi_cfg = roi_cfg
        self.tiling_cfg = tiling_cfg

        if det_cfg.device == "auto":
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            self.device = det_cfg.device

        self.use_half = bool(det_cfg.half and self.device.startswith("cuda"))
        self.model = self._load_model(det_cfg.model_path)

    def _load_model(self, model_path: str) -> YOLO:
        """Load YOLO weights from local models/ directory or download via Ultralytics."""
        local_models_dir = Path(__file__).resolve().parent / "models"
        local_models_dir.mkdir(parents=True, exist_ok=True)
        candidate = local_models_dir / Path(model_path).name

        if Path(model_path).exists():
            resolved = model_path
        elif candidate.exists():
            resolved = str(candidate)
        else:
            # Ultralytics automatically downloads pretrained weights if not cached
            resolved = model_path

        model = YOLO(resolved)
        model.to(self.device)
        return model

    def detect(self, frame: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Run batched tiled inference on a single BGR frame.

        Returns:
            boxes_xyxy: (N, 4) float64 array in original frame coordinates
            scores: (N,) float64 array of confidence scores
            class_ids: (N,) int32 array of COCO class IDs
        """
        roi_poly: Optional[List[Tuple[int, int]]] = (
            self.roi_cfg.polygon if self.roi_cfg.enabled else None
        )

        if self.tiling_cfg.enabled:
            tiles = generate_roi_tiles(
                frame=frame,
                roi_polygon=roi_poly,
                tile_width=self.tiling_cfg.tile_width,
                tile_height=self.tiling_cfg.tile_height,
                overlap_ratio=self.tiling_cfg.overlap_ratio,
                include_full_roi_pass=self.tiling_cfg.include_full_roi_pass,
                min_roi_intersection_ratio=self.tiling_cfg.min_roi_intersection_ratio,
            )
            images = [t.image for t in tiles]
        else:
            tiles = []
            images = [frame]

        predict_kwargs = {
            "source": images,
            "imgsz": self.det_cfg.imgsz,
            "conf": self.det_cfg.conf_threshold,
            "classes": list(self.det_cfg.target_classes),
            "device": self.device,
            "verbose": False,
        }
        if self.use_half:
            predict_kwargs["half"] = True

        results = self.model.predict(**predict_kwargs)

        all_boxes: List[np.ndarray] = []
        all_scores: List[np.ndarray] = []
        all_classes: List[np.ndarray] = []

        for idx, res in enumerate(results):
            if res.boxes is None or len(res.boxes) == 0:
                continue
            boxes = res.boxes.xyxy.detach().cpu().numpy().astype(np.float64)
            scores = res.boxes.conf.detach().cpu().numpy().astype(np.float64)
            cls_ids = res.boxes.cls.detach().cpu().numpy().astype(np.int32)

            if self.tiling_cfg.enabled:
                boxes = map_tile_boxes_to_frame(boxes, tiles[idx])

            all_boxes.append(boxes)
            all_scores.append(scores)
            all_classes.append(cls_ids)

        if not all_boxes:
            return (
                np.empty((0, 4), dtype=np.float64),
                np.empty((0,), dtype=np.float64),
                np.empty((0,), dtype=np.int32),
            )

        merged_boxes = np.vstack(all_boxes)
        merged_scores = np.concatenate(all_scores)
        merged_classes = np.concatenate(all_classes)

        # Merge duplicate detections from overlapping tiles
        merged_boxes, merged_scores, merged_classes = nms_merge_detections(
            merged_boxes,
            merged_scores,
            merged_classes,
            iou_threshold=self.det_cfg.nms_iou_threshold,
            ios_threshold=self.det_cfg.ios_containment_threshold,
        )

        if roi_poly:
            merged_boxes, merged_scores, merged_classes = filter_detections_by_roi(
                merged_boxes, merged_scores, merged_classes, roi_poly
            )

        return merged_boxes, merged_scores, merged_classes

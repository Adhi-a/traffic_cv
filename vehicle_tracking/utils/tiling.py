"""Overlapping ROI-aware image tiling for small-object detection."""

from dataclasses import dataclass
from typing import List, Optional, Tuple
import cv2
import numpy as np


@dataclass
class Tile:
    """Represents a cropped image tile and its origin in the full frame."""

    x1: int
    y1: int
    x2: int
    y2: int
    image: np.ndarray


def _compute_tile_starts(start: int, end: int, tile_size: int, overlap_ratio: float) -> List[int]:
    """Compute sliding-window start coordinates covering [start, end] with exact boundary clamp."""
    span = end - start
    if span <= tile_size:
        return [start]

    stride = max(1, int(tile_size * (1.0 - overlap_ratio)))
    starts = list(range(start, end - tile_size + 1, stride))
    last_start = end - tile_size
    if not starts or starts[-1] < last_start:
        starts.append(last_start)
    return starts


def generate_roi_tiles(
    frame: np.ndarray,
    roi_polygon: Optional[List[Tuple[int, int]]],
    tile_width: int,
    tile_height: int,
    overlap_ratio: float,
    include_full_roi_pass: bool = True,
    min_roi_intersection_ratio: float = 0.05,
) -> List[Tile]:
    """Generate overlapping tiles restricted to the ROI bounding region."""
    frame_h, frame_w = frame.shape[:2]

    if roi_polygon:
        poly_np = np.array(roi_polygon, dtype=np.int32)
        rx, ry, rw, rh = cv2.boundingRect(poly_np)
        rx1 = max(0, rx)
        ry1 = max(0, ry)
        rx2 = min(frame_w, rx + rw)
        ry2 = min(frame_h, ry + rh)

        roi_mask = np.zeros((frame_h, frame_w), dtype=np.uint8)
        cv2.fillPoly(roi_mask, [poly_np], 1)
    else:
        rx1, ry1, rx2, ry2 = 0, 0, frame_w, frame_h
        roi_mask = None

    tw = min(tile_width, rx2 - rx1)
    th = min(tile_height, ry2 - ry1)

    xs = _compute_tile_starts(rx1, rx2, tw, overlap_ratio)
    ys = _compute_tile_starts(ry1, ry2, th, overlap_ratio)

    tiles: List[Tile] = []
    for y1 in ys:
        for x1 in xs:
            x2 = min(frame_w, x1 + tw)
            y2 = min(frame_h, y1 + th)

            if roi_mask is not None:
                tile_area = max(1, (x2 - x1) * (y2 - y1))
                overlap_area = int(np.count_nonzero(roi_mask[y1:y2, x1:x2]))
                if (overlap_area / tile_area) < min_roi_intersection_ratio:
                    continue

            tiles.append(Tile(x1=x1, y1=y1, x2=x2, y2=y2, image=frame[y1:y2, x1:x2]))

    if include_full_roi_pass and (rx2 - rx1 > tw or ry2 - ry1 > th):
        tiles.append(Tile(x1=rx1, y1=ry1, x2=rx2, y2=ry2, image=frame[ry1:ry2, rx1:rx2]))

    return tiles


def map_tile_boxes_to_frame(boxes_xyxy: np.ndarray, tile: Tile) -> np.ndarray:
    """Translate [x1, y1, x2, y2] detections from tile coordinates to full-frame coordinates."""
    if len(boxes_xyxy) == 0:
        return boxes_xyxy
    mapped = boxes_xyxy.copy().astype(np.float64)
    mapped[:, [0, 2]] += float(tile.x1)
    mapped[:, [1, 3]] += float(tile.y1)
    return mapped

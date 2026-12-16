"""Bounding-box geometry, ROI polygon filtering, and tile-merge NMS utilities."""

from typing import List, Tuple
import cv2
import numpy as np


def xyxy_to_cxcywh(box: np.ndarray) -> np.ndarray:
    """Convert [x1, y1, x2, y2] box to [cx, cy, w, h]."""
    w = max(1e-3, float(box[2] - box[0]))
    h = max(1e-3, float(box[3] - box[1]))
    cx = float(box[0]) + 0.5 * w
    cy = float(box[1]) + 0.5 * h
    return np.array([cx, cy, w, h], dtype=np.float64)


def cxcywh_to_xyxy(state: np.ndarray) -> np.ndarray:
    """Convert [cx, cy, w, h, ...] state vector to [x1, y1, x2, y2]."""
    cx, cy, w, h = float(state[0]), float(state[1]), max(1.0, float(state[2])), max(1.0, float(state[3]))
    return np.array([cx - 0.5 * w, cy - 0.5 * h, cx + 0.5 * w, cy + 0.5 * h], dtype=np.float64)


def compute_iou_matrix(boxes_a: np.ndarray, boxes_b: np.ndarray) -> np.ndarray:
    """Compute pairwise IoU matrix between boxes_a (N, 4) and boxes_b (M, 4) in xyxy format."""
    if len(boxes_a) == 0 or len(boxes_b) == 0:
        return np.zeros((len(boxes_a), len(boxes_b)), dtype=np.float64)

    a = np.asarray(boxes_a, dtype=np.float64)
    b = np.asarray(boxes_b, dtype=np.float64)

    inter_x1 = np.maximum(a[:, None, 0], b[None, :, 0])
    inter_y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    inter_x2 = np.minimum(a[:, None, 2], b[None, :, 2])
    inter_y2 = np.minimum(a[:, None, 3], b[None, :, 3])

    inter_w = np.maximum(0.0, inter_x2 - inter_x1)
    inter_h = np.maximum(0.0, inter_y2 - inter_y1)
    inter_area = inter_w * inter_h

    area_a = np.maximum(0.0, (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1]))
    area_b = np.maximum(0.0, (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1]))

    union = area_a[:, None] + area_b[None, :] - inter_area
    return np.where(union > 1e-6, inter_area / union, 0.0)


def nms_merge_detections(
    boxes: np.ndarray,
    scores: np.ndarray,
    class_ids: np.ndarray,
    iou_threshold: float = 0.45,
    ios_threshold: float = 0.70,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Merge duplicate detections from overlapping tiles using IoU and IoS (containment) NMS."""
    if len(boxes) == 0:
        return (
            np.empty((0, 4), dtype=np.float64),
            np.empty((0,), dtype=np.float64),
            np.empty((0,), dtype=np.int32),
        )

    order = np.argsort(-scores)
    keep: List[int] = []

    areas = np.maximum(1.0, (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1]))

    while len(order) > 0:
        idx = int(order[0])
        keep.append(idx)
        if len(order) == 1:
            break

        rest = order[1:]
        inter_x1 = np.maximum(boxes[idx, 0], boxes[rest, 0])
        inter_y1 = np.maximum(boxes[idx, 1], boxes[rest, 1])
        inter_x2 = np.minimum(boxes[idx, 2], boxes[rest, 2])
        inter_y2 = np.minimum(boxes[idx, 3], boxes[rest, 3])

        inter_w = np.maximum(0.0, inter_x2 - inter_x1)
        inter_h = np.maximum(0.0, inter_y2 - inter_y1)
        inter_area = inter_w * inter_h

        union = areas[idx] + areas[rest] - inter_area
        iou = np.where(union > 1e-6, inter_area / union, 0.0)

        # Intersection over Smaller area catches partial boxes clipped at tile borders
        smaller_area = np.minimum(areas[idx], areas[rest])
        ios = np.where(smaller_area > 1e-6, inter_area / smaller_area, 0.0)

        suppress = (iou > iou_threshold) | (ios > ios_threshold)
        order = rest[~suppress]

    keep_idx = np.array(keep, dtype=np.int32)
    return boxes[keep_idx], scores[keep_idx], class_ids[keep_idx]


def filter_detections_by_roi(
    boxes: np.ndarray,
    scores: np.ndarray,
    class_ids: np.ndarray,
    polygon: List[Tuple[int, int]],
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Keep only detections whose bottom-center (ground contact) or center lies inside the ROI."""
    if len(boxes) == 0 or not polygon:
        return boxes, scores, class_ids

    poly_np = np.array(polygon, dtype=np.int32)
    keep_mask = np.zeros(len(boxes), dtype=bool)

    for i, box in enumerate(boxes):
        cx = 0.5 * (float(box[0]) + float(box[2]))
        cy = 0.5 * (float(box[1]) + float(box[3]))
        # Check center point against ROI polygon
        if cv2.pointPolygonTest(poly_np, (cx, cy), False) >= 0:
            keep_mask[i] = True

    return boxes[keep_mask], scores[keep_mask], class_ids[keep_mask]

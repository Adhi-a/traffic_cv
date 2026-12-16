"""Custom Hungarian detection-to-track association with weighted cost and gating."""

from typing import List, Tuple
import math
import numpy as np
from scipy.optimize import linear_sum_assignment

from config import TrackerConfig
from utils.geometry import compute_iou_matrix, xyxy_to_cxcywh


def associate_detections_to_tracks(
    tracks: list,
    detections_xyxy: np.ndarray,
    cfg: TrackerConfig,
) -> Tuple[List[Tuple[int, int]], List[int], List[int]]:
    """
    Solve detection-to-track assignment using Hungarian algorithm (linear_sum_assignment).

    Cost combines:
      1. Normalized predicted center distance
      2. Bounding-box IoU cost (1 - IoU)
      3. Motion direction consistency (cosine distance between track velocity & step)

    Returns:
        matches: list of (track_idx, det_idx)
        unmatched_tracks: list of track indices
        unmatched_detections: list of detection indices
    """
    num_tracks = len(tracks)
    num_dets = len(detections_xyxy)

    if num_tracks == 0:
        return [], [], list(range(num_dets))
    if num_dets == 0:
        return [], list(range(num_tracks)), []

    track_boxes = np.array([t.bbox_xyxy for t in tracks], dtype=np.float64)
    iou_matrix = compute_iou_matrix(track_boxes, detections_xyxy)

    det_cxcywh = np.array([xyxy_to_cxcywh(b) for b in detections_xyxy], dtype=np.float64)

    invalid_cost = 1e6
    cost_matrix = np.full((num_tracks, num_dets), invalid_cost, dtype=np.float64)

    cos_reversal_limit = math.cos(math.radians(cfg.max_direction_reversal_deg))

    for t_idx, track in enumerate(tracks):
        pred_cx, pred_cy, pred_w, pred_h = track.mean[:4]
        vx, vy = float(track.mean[4]), float(track.mean[5])
        track_diag = math.hypot(max(pred_w, 12.0), max(pred_h, 12.0))

        # Gate radius scales with object size and missed-frame uncertainty
        uncertainty_boost = 1.0 + 0.25 * track.time_since_update
        gate_px = max(cfg.base_center_gate_px, track_diag * cfg.box_diag_gate_factor) * uncertainty_boost

        speed = math.hypot(vx, vy)
        has_reliable_vel = (track.hits >= 2) and (speed >= 2.0)

        # Previous observed center for direction consistency
        prev_cx, prev_cy = track.last_observed_center

        for d_idx in range(num_dets):
            det_cx, det_cy, det_w, det_h = det_cxcywh[d_idx]
            center_dist = math.hypot(det_cx - pred_cx, det_cy - pred_cy)

            if center_dist > gate_px:
                continue

            norm_dist = min(1.0, center_dist / gate_px)
            iou_cost = 1.0 - float(iou_matrix[t_idx, d_idx])

            # Motion consistency: compare track velocity with displacement from last observed center
            motion_cost = 0.0
            if has_reliable_vel:
                step_dx = det_cx - prev_cx
                step_dy = det_cy - prev_cy
                step_norm = math.hypot(step_dx, step_dy)
                if step_norm >= 2.0:
                    cos_sim = (vx * step_dx + vy * step_dy) / (speed * step_norm)
                    cos_sim = max(-1.0, min(1.0, cos_sim))
                    if cos_sim < cos_reversal_limit:
                        continue
                    motion_cost = 0.5 * (1.0 - cos_sim)

            total_cost = (
                cfg.weight_center_dist * norm_dist
                + cfg.weight_iou * iou_cost
                + cfg.weight_motion_consistency * motion_cost
            )

            if total_cost <= cfg.max_gating_cost:
                cost_matrix[t_idx, d_idx] = total_cost

    row_ind, col_ind = linear_sum_assignment(cost_matrix)

    matches: List[Tuple[int, int]] = []
    matched_tracks = set()
    matched_dets = set()

    for r, c in zip(row_ind, col_ind):
        if cost_matrix[r, c] < invalid_cost * 0.5:
            matches.append((int(r), int(c)))
            matched_tracks.add(int(r))
            matched_dets.add(int(c))

    unmatched_tracks = [i for i in range(num_tracks) if i not in matched_tracks]
    unmatched_dets = [j for j in range(num_dets) if j not in matched_dets]
    return matches, unmatched_tracks, unmatched_dets

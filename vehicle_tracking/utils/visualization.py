"""Visualization helpers for rendering tracks, trajectories, ROI, and HUD statistics."""

from typing import Dict, List, Optional, Tuple
import colorsys
import cv2
import numpy as np

from config import VisualizationConfig


def get_track_color(track_id: int) -> Tuple[int, int, int]:
    """Generate a deterministic, visually distinct BGR color for a given track ID."""
    hue = (track_id * 0.618033988749895) % 1.0
    r, g, b = colorsys.hsv_to_rgb(hue, 0.85, 0.95)
    return int(b * 255), int(g * 255), int(r * 255)


def draw_roi(frame: np.ndarray, polygon: List[Tuple[int, int]]) -> None:
    """Draw a subtle ROI boundary polygon on the frame."""
    if not polygon:
        return
    pts = np.array(polygon, dtype=np.int32).reshape((-1, 1, 2))
    cv2.polylines(frame, [pts], isClosed=True, color=(0, 220, 220), thickness=1, lineType=cv2.LINE_AA)


def draw_tracks(
    frame: np.ndarray,
    tracks: list,
    vis_cfg: VisualizationConfig,
    roi_polygon: Optional[List[Tuple[int, int]]] = None,
    hud_stats: Optional[Dict[str, float]] = None,
) -> np.ndarray:
    """Render bounding boxes, track IDs, trajectories, ROI, and HUD onto a frame copy."""
    canvas = frame.copy()

    if vis_cfg.show_roi and roi_polygon:
        draw_roi(canvas, roi_polygon)

    for track in tracks:
        is_confirmed = track.state == "CONFIRMED"
        is_lost = track.state == "LOST"
        is_tentative = track.state == "TENTATIVE"

        if is_tentative and not vis_cfg.show_tentative:
            continue
        if is_lost and not vis_cfg.show_lost:
            continue

        x1, y1, x2, y2 = [int(round(v)) for v in track.bbox_xyxy]
        color = get_track_color(track.track_id) if track.track_id > 0 else (180, 180, 180)
        if is_lost:
            # Dim the color slightly when coasting on Kalman prediction
            color = tuple(max(40, int(c * 0.65)) for c in color)

        # Draw trajectory history
        if vis_cfg.show_trajectories and len(track.history) >= 2:
            pts = np.array(
                track.history[-vis_cfg.max_trajectory_length :],
                dtype=np.int32,
            ).reshape((-1, 1, 2))
            cv2.polylines(canvas, [pts], isClosed=False, color=color, thickness=2, lineType=cv2.LINE_AA)

        # Draw bounding box
        thickness = vis_cfg.box_thickness if is_confirmed else 1
        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, thickness, lineType=cv2.LINE_AA)

        # Draw label background and text
        status_suffix = " [LOST]" if is_lost else (" [T]" if is_tentative else "")
        label = f"ID {track.track_id}{status_suffix}" if track.track_id > 0 else f"T#{track.internal_id}"

        (tw, th), baseline = cv2.getTextSize(
            label, cv2.FONT_HERSHEY_SIMPLEX, vis_cfg.font_scale, 1
        )
        label_y1 = max(0, y1 - th - baseline - 4)
        cv2.rectangle(canvas, (x1, label_y1), (x1 + tw + 6, y1), color, -1)
        cv2.putText(
            canvas,
            label,
            (x1 + 3, max(th + 2, y1 - 3)),
            cv2.FONT_HERSHEY_SIMPLEX,
            vis_cfg.font_scale,
            (15, 15, 15),
            1,
            cv2.LINE_AA,
        )

    if vis_cfg.show_hud and hud_stats is not None:
        _draw_hud(canvas, hud_stats)

    return canvas


def _draw_hud(canvas: np.ndarray, stats: Dict[str, float]) -> None:
    """Draw semi-transparent telemetry overlay in the top-left corner."""
    lines = [
        f"Frame: {int(stats.get('frame_idx', 0))}/{int(stats.get('total_frames', 0))}",
        f"Active Tracks: {int(stats.get('active_tracks', 0))}  |  Lost: {int(stats.get('lost_tracks', 0))}",
        f"Confirmed Moving Vehicles: {int(stats.get('total_confirmed', 0))}",
        f"Processing FPS: {stats.get('fps', 0.0):.1f}",
    ]
    overlay = canvas.copy()
    box_w, box_h = 330, 18 + len(lines) * 22
    cv2.rectangle(overlay, (10, 10), (10 + box_w, 10 + box_h), (20, 20, 20), -1)
    cv2.addWeighted(overlay, 0.65, canvas, 0.35, 0, canvas)

    for i, line in enumerate(lines):
        cv2.putText(
            canvas,
            line,
            (20, 32 + i * 22),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.52,
            (240, 240, 240),
            1,
            cv2.LINE_AA,
        )

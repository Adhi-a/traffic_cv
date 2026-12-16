"""Custom multi-object tracker with track lifecycle and temporal motion verification."""

from typing import Dict, List, Tuple
import math
import numpy as np

from association import associate_detections_to_tracks
from config import MotionFilterConfig, TrackerConfig
from kalman_filter import ConstantVelocityKalmanFilter
from utils.geometry import cxcywh_to_xyxy, xyxy_to_cxcywh


class Track:
    """Represents a single tracked vehicle with Kalman state and lifecycle metadata."""

    def __init__(
        self,
        internal_id: int,
        mean: np.ndarray,
        covariance: np.ndarray,
        class_id: int,
        score: float,
    ) -> None:
        self.internal_id = internal_id
        self.track_id = -1  # Assigned upon confirmation as a moving vehicle
        self.mean = mean
        self.covariance = covariance
        self.class_id = class_id
        self.score = score

        self.state = "TENTATIVE"  # TENTATIVE | CONFIRMED | LOST
        self.hits = 1
        self.age = 1
        self.time_since_update = 0

        cx, cy, w, h = float(mean[0]), float(mean[1]), float(mean[2]), float(mean[3])
        self.observed_centers: List[Tuple[float, float]] = [(cx, cy)]
        self.observed_diags: List[float] = [math.hypot(w, h)]
        self.history: List[Tuple[float, float]] = [(cx, cy)]

    @property
    def bbox_xyxy(self) -> np.ndarray:
        """Current bounding box in [x1, y1, x2, y2] format."""
        return cxcywh_to_xyxy(self.mean)

    @property
    def last_observed_center(self) -> Tuple[float, float]:
        """Most recent detection center (cx, cy)."""
        return self.observed_centers[-1]

    def predict(self, kf: ConstantVelocityKalmanFilter) -> None:
        """Advance Kalman state by one frame."""
        self.mean, self.covariance = kf.predict(self.mean, self.covariance)
        self.age += 1
        self.time_since_update += 1

    def update(
        self,
        kf: ConstantVelocityKalmanFilter,
        detection_xyxy: np.ndarray,
        class_id: int,
        score: float,
    ) -> None:
        """Update Kalman state with a matched detection."""
        measurement = xyxy_to_cxcywh(detection_xyxy)
        self.mean, self.covariance = kf.update(self.mean, self.covariance, measurement)
        self.class_id = class_id
        self.score = score
        self.hits += 1
        self.time_since_update = 0

        cx, cy, w, h = float(measurement[0]), float(measurement[1]), float(measurement[2]), float(measurement[3])
        self.observed_centers.append((cx, cy))
        self.observed_diags.append(math.hypot(w, h))
        self.history.append((float(self.mean[0]), float(self.mean[1])))

        if self.state == "LOST":
            self.state = "CONFIRMED"

    def mark_missed(self) -> None:
        """Record a missed detection frame."""
        if self.state == "CONFIRMED":
            self.state = "LOST"
        # Record predicted center so trajectory stays continuous during brief occlusions
        self.history.append((float(self.mean[0]), float(self.mean[1])))

    def is_moving(self, motion_cfg: MotionFilterConfig) -> bool:
        """
        Verify genuine vehicle motion over multiple frames.

        Requires:
          1. At least `min_frames_for_motion_check` observed detections.
          2. Net displacement >= max(min_net_displacement_px, min_relative_displacement * mean_diag)
             OR strong net displacement for very small distant vehicles.
          3. Path efficiency (net_disp / cumulative_path_len) >= min_path_efficiency
             to reject stationary bounding-box jitter.
        """
        if len(self.observed_centers) < motion_cfg.min_frames_for_motion_check:
            return False

        x0, y0 = self.observed_centers[0]
        xt, yt = self.observed_centers[-1]
        net_disp = math.hypot(xt - x0, yt - y0)

        cumulative_len = 0.0
        for i in range(1, len(self.observed_centers)):
            px, py = self.observed_centers[i - 1]
            cx, cy = self.observed_centers[i]
            cumulative_len += math.hypot(cx - px, cy - py)

        if cumulative_len < 1e-3:
            return False

        path_efficiency = net_disp / cumulative_len
        mean_diag = sum(self.observed_diags) / len(self.observed_diags)

        # Allow small distant bikes (~20px diag) to confirm with 10-12px net travel,
        # while larger near-camera stationary objects (~70px diag) must move >= 24.5px.
        required_disp = max(
            motion_cfg.min_net_displacement_px,
            motion_cfg.min_relative_displacement * mean_diag,
        )

        return (net_disp >= required_disp) and (path_efficiency >= motion_cfg.min_path_efficiency)


class CustomMultiObjectTracker:
    """Custom SORT-style Kalman + Hungarian tracker with moving-vehicle confirmation."""

    def __init__(
        self,
        tracker_cfg: TrackerConfig,
        motion_cfg: MotionFilterConfig,
    ) -> None:
        self.cfg = tracker_cfg
        self.motion_cfg = motion_cfg
        self.kf = ConstantVelocityKalmanFilter(
            std_weight_position=tracker_cfg.std_weight_position,
            std_weight_velocity=tracker_cfg.std_weight_velocity,
            measurement_noise_weight=tracker_cfg.measurement_noise_weight,
        )

        self.tracks: List[Track] = []
        self._next_internal_id = 1
        self._next_confirmed_id = 1
        self.total_confirmed_vehicles = 0

    def update(
        self,
        detections_xyxy: np.ndarray,
        scores: np.ndarray,
        class_ids: np.ndarray,
        frame_shape: Tuple[int, int],
    ) -> List[Track]:
        """Run one predict-associate-update-lifecycle step for the current frame."""
        frame_h, frame_w = frame_shape

        # 1. Predict all existing tracks forward
        for track in self.tracks:
            track.predict(self.kf)

        # 2. Two-stage Hungarian association:
        #    Stage A: Confirmed & Lost tracks first (prevents tentative noise from stealing IDs)
        confirmed_pool = [t for t in self.tracks if t.state in ("CONFIRMED", "LOST")]
        tentative_pool = [t for t in self.tracks if t.state == "TENTATIVE"]

        matches_a, unmatched_conf_idx, unmatched_det_idx = associate_detections_to_tracks(
            confirmed_pool, detections_xyxy, self.cfg
        )

        for t_idx, d_idx in matches_a:
            confirmed_pool[t_idx].update(
                self.kf, detections_xyxy[d_idx], int(class_ids[d_idx]), float(scores[d_idx])
            )

        for t_idx in unmatched_conf_idx:
            confirmed_pool[t_idx].mark_missed()

        #    Stage B: Tentative tracks against remaining detections
        rem_dets = (
            detections_xyxy[unmatched_det_idx]
            if len(unmatched_det_idx) > 0
            else np.empty((0, 4), dtype=np.float64)
        )
        matches_b, unmatched_tent_idx, still_unmatched_rel = associate_detections_to_tracks(
            tentative_pool, rem_dets, self.cfg
        )

        for t_idx, rel_d_idx in matches_b:
            orig_d_idx = unmatched_det_idx[rel_d_idx]
            track = tentative_pool[t_idx]
            track.update(
                self.kf, detections_xyxy[orig_d_idx], int(class_ids[orig_d_idx]), float(scores[orig_d_idx])
            )
            if track.hits >= self.cfg.min_hits_to_confirm and track.is_moving(self.motion_cfg):
                track.state = "CONFIRMED"
                track.track_id = self._next_confirmed_id
                self._next_confirmed_id += 1
                self.total_confirmed_vehicles += 1

        for t_idx in unmatched_tent_idx:
            tentative_pool[t_idx].mark_missed()

        # 3. Spawn new tentative tracks for unmatched detections
        for rel_d_idx in still_unmatched_rel:
            d_idx = unmatched_det_idx[rel_d_idx]
            meas = xyxy_to_cxcywh(detections_xyxy[d_idx])
            mean, cov = self.kf.initiate(meas)
            new_track = Track(
                internal_id=self._next_internal_id,
                mean=mean,
                covariance=cov,
                class_id=int(class_ids[d_idx]),
                score=float(scores[d_idx]),
            )
            self._next_internal_id += 1
            self.tracks.append(new_track)

        # 4. Prune expired or out-of-frame tracks
        surviving: List[Track] = []
        for track in self.tracks:
            cx, cy = float(track.mean[0]), float(track.mean[1])
            out_of_bounds = (cx < -20.0) or (cx > frame_w + 20.0) or (cy < -20.0) or (cy > frame_h + 20.0)

            if out_of_bounds and track.time_since_update >= 1:
                continue
            if track.state == "TENTATIVE" and track.time_since_update > self.cfg.max_age_tentative:
                continue
            if track.state in ("CONFIRMED", "LOST") and track.time_since_update > self.cfg.max_age_confirmed:
                continue
            surviving.append(track)

        self.tracks = surviving
        return self.tracks

    def get_counts(self) -> Dict[str, int]:
        """Return current active, lost, tentative, and cumulative confirmed counts."""
        active = sum(1 for t in self.tracks if t.state == "CONFIRMED")
        lost = sum(1 for t in self.tracks if t.state == "LOST")
        tentative = sum(1 for t in self.tracks if t.state == "TENTATIVE")
        return {
            "active_tracks": active,
            "lost_tracks": lost,
            "tentative_tracks": tentative,
            "total_confirmed": self.total_confirmed_vehicles,
            "total_created_tentative": self._next_internal_id - 1,
        }

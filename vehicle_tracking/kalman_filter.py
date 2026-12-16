"""Custom 8-state Constant-Velocity Kalman Filter implemented from scratch with NumPy."""

from typing import Tuple
import numpy as np


class ConstantVelocityKalmanFilter:
    """
    8-state Kalman Filter for 2D bounding-box tracking.

    State vector x: [cx, cy, w, h, vx, vy, vw, vh]^T
    Measurement z:  [cx, cy, w, h]^T
    """

    def __init__(
        self,
        std_weight_position: float = 0.05,
        std_weight_velocity: float = 0.025,
        measurement_noise_weight: float = 0.06,
    ) -> None:
        self.std_weight_position = std_weight_position
        self.std_weight_velocity = std_weight_velocity
        self.measurement_noise_weight = measurement_noise_weight

        # State transition matrix F (dt = 1 frame)
        self.F = np.eye(8, dtype=np.float64)
        for i in range(4):
            self.F[i, i + 4] = 1.0

        # Measurement matrix H: observes [cx, cy, w, h]
        self.H = np.eye(4, 8, dtype=np.float64)
        self._identity = np.eye(8, dtype=np.float64)

    def initiate(self, measurement: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Initialize state mean and covariance from first [cx, cy, w, h] detection."""
        mean = np.zeros(8, dtype=np.float64)
        mean[:4] = measurement

        scale = max(float(measurement[2]), float(measurement[3]), 18.0)
        std = [
            2.0 * self.std_weight_position * scale,
            2.0 * self.std_weight_position * scale,
            2.0 * self.std_weight_position * scale,
            2.0 * self.std_weight_position * scale,
            10.0 * self.std_weight_velocity * scale,
            10.0 * self.std_weight_velocity * scale,
            6.0 * self.std_weight_velocity * scale,
            6.0 * self.std_weight_velocity * scale,
        ]
        covariance = np.diag(np.square(std))
        return mean, covariance

    def predict(self, mean: np.ndarray, covariance: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Predict next state and covariance under constant-velocity motion."""
        scale_w = max(float(mean[2]), 18.0)
        scale_h = max(float(mean[3]), 18.0)
        scale = 0.5 * (scale_w + scale_h)

        std_pos = [
            self.std_weight_position * scale,
            self.std_weight_position * scale,
            self.std_weight_position * scale_w,
            self.std_weight_position * scale_h,
        ]
        std_vel = [
            self.std_weight_velocity * scale,
            self.std_weight_velocity * scale,
            self.std_weight_velocity * scale_w,
            self.std_weight_velocity * scale_h,
        ]
        Q = np.diag(np.square(std_pos + std_vel))

        next_mean = self.F @ mean
        # Prevent predicted width/height from collapsing below 4 px during long occlusions
        next_mean[2] = max(4.0, next_mean[2])
        next_mean[3] = max(4.0, next_mean[3])

        next_cov = self.F @ covariance @ self.F.T + Q
        return next_mean, next_cov

    def update(
        self,
        mean: np.ndarray,
        covariance: np.ndarray,
        measurement: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Incorporate a [cx, cy, w, h] measurement into the state estimate."""
        scale_w = max(float(mean[2]), 18.0)
        scale_h = max(float(mean[3]), 18.0)
        scale = 0.5 * (scale_w + scale_h)

        r_std = [
            self.measurement_noise_weight * scale,
            self.measurement_noise_weight * scale,
            self.measurement_noise_weight * scale_w,
            self.measurement_noise_weight * scale_h,
        ]
        R = np.diag(np.square(r_std))

        projected_mean = self.H @ mean
        S = self.H @ covariance @ self.H.T + R

        # Solve S * K^T = (P * H^T)^T cleanly without explicit matrix inverse
        K = np.linalg.solve(S.T, (covariance @ self.H.T).T).T

        innovation = measurement - projected_mean
        updated_mean = mean + K @ innovation
        updated_mean[2] = max(4.0, updated_mean[2])
        updated_mean[3] = max(4.0, updated_mean[3])

        I_KH = self._identity - K @ self.H
        updated_cov = I_KH @ covariance @ I_KH.T + K @ R @ K.T
        updated_cov = 0.5 * (updated_cov + updated_cov.T)
        return updated_mean, updated_cov

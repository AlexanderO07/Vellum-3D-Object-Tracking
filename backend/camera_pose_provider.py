"""
Camera Pose Provider — World-Space Coordinate Transform Layer

Pluggable pose estimation for converting camera-space detections to world-space.
Each provider implements a common interface that yields the current camera yaw
(rotation about the Y-axis) and a 4×4 SE(3) transform matrix.

Providers:
  IdentityPoseProvider  — No rotation, camera = origin (Level 0/1 fallback)
  Record3DPoseProvider  — Extracts yaw from iPhone ARKit camera_pose matrix (Level 2)

The detection thread calls provider.update() each frame, then reads provider.yaw
to rotate detection XZ coordinates from camera-space into world-space.
"""

import math
import numpy as np


class CameraPoseProvider:
    """Abstract base — override update() and properties for each sensor tier."""

    def update(self, camera_pose: np.ndarray | None = None, **kwargs):
        """Per-frame update with new sensor data. Called in the detection thread."""
        pass

    @property
    def yaw(self) -> float:
        """Current camera yaw in radians (rotation about world Y-axis).
        0 = looking down +Z, π/2 = looking down +X."""
        return 0.0

    @property
    def pose_matrix(self) -> np.ndarray:
        """Full 4×4 camera-to-world transform (identity if unavailable)."""
        return np.eye(4)

    def camera_to_world(self, x: float, y: float, z: float) -> tuple[float, float, float]:
        """Apply yaw-only 2D rotation in the XZ plane.
        Y (altitude) passes through unchanged."""
        yaw = self.yaw
        if abs(yaw) < 1e-6:
            return x, y, z  # Identity — skip trig
        cos_y = math.cos(yaw)
        sin_y = math.sin(yaw)
        x_w = x * cos_y + z * sin_y
        z_w = -x * sin_y + z * cos_y
        return x_w, y, z_w


class IdentityPoseProvider(CameraPoseProvider):
    """Level 0/1 — camera fixed at origin, no rotation.
    All detections stay in camera-space (which IS world-space when the camera
    is the reference frame). Zero-cost passthrough."""
    pass


class Record3DPoseProvider(CameraPoseProvider):
    """Level 2 — extracts yaw from the iPhone ARKit/Record3D 4×4 camera_pose.

    ARKit convention:  Y-up right-hand coordinate system.
    The rotation sub-matrix R of camera_pose encodes camera-to-world rotation.
    We extract yaw as: atan2(R[0,2], R[2,2]).

    For a pure Y-axis rotation:
        R = [[cos θ, 0, sin θ],
             [  0,   1,   0  ],
             [-sin θ, 0, cos θ]]
        ⇒ atan2(sin θ, cos θ) = θ  ✓
    """

    def __init__(self):
        self._yaw = 0.0
        self._pose = np.eye(4)

    def update(self, camera_pose: np.ndarray | None = None, **kwargs):
        if camera_pose is not None:
            self._pose = camera_pose.copy()
            R = camera_pose[:3, :3]
            self._yaw = math.atan2(R[0, 2], R[2, 2])

    @property
    def yaw(self) -> float:
        return self._yaw

    @property
    def pose_matrix(self) -> np.ndarray:
        return self._pose.copy()


def create_pose_provider(level: int) -> CameraPoseProvider:
    """Factory — returns the appropriate provider for the hardware tier.

    Args:
        level: 0 = mock, 1 = webcam + MiDaS, 2 = iPhone LiDAR

    Returns:
        CameraPoseProvider instance
    """
    if level >= 2:
        return Record3DPoseProvider()
    return IdentityPoseProvider()

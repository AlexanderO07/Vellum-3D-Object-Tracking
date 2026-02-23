"""
Depth Mapper
──────────────────────────────────────────────────────────────
Maps 2D bounding box detections to 3D world coordinates using
the LiDAR depth map and camera intrinsic matrix.

How it works:
  1. For each detection, sample the depth map at the bbox center
  2. Use the camera intrinsic matrix to back-project (2D pixel + depth) → 3D camera coordinates
  3. Optionally transform to world coordinates using the camera pose

The math:
  Given pixel (u, v) and depth d, the 3D point in camera space is:
    X = (u - cx) * d / fx
    Y = (v - cy) * d / fy
    Z = d
  Where fx, fy, cx, cy come from the intrinsic matrix.
"""

import numpy as np
from dataclasses import dataclass

import config
from detector import Detection


@dataclass
class Detection3D:
    """A detection enriched with 3D position data."""
    # Original 2D detection fields
    bbox: tuple[int, int, int, int]
    confidence: float
    class_id: int
    class_name: str
    center_x: int
    center_y: int

    # 3D position (meters, in camera or world frame)
    x: float        # Left/right
    y: float        # Up/down
    z: float        # Depth (distance from camera)
    depth_raw: float       # Raw depth sample before filtering
    depth_valid: bool      # Whether depth reading was reliable

    @classmethod
    def from_detection(cls, det: Detection, x: float, y: float, z: float,
                       depth_raw: float, depth_valid: bool) -> "Detection3D":
        return cls(
            bbox=det.bbox,
            confidence=det.confidence,
            class_id=det.class_id,
            class_name=det.class_name,
            center_x=det.center_x,
            center_y=det.center_y,
            x=x, y=y, z=z,
            depth_raw=depth_raw,
            depth_valid=depth_valid,
        )

    def to_dict(self) -> dict:
        return {
            "bbox": list(self.bbox),
            "confidence": round(self.confidence, 3),
            "class_id": self.class_id,
            "class_name": self.class_name,
            "center_px": [self.center_x, self.center_y],
            "position_3d": {
                "x": round(self.x, 4),
                "y": round(self.y, 4),
                "z": round(self.z, 4),
            },
            "depth_m": round(self.z, 3),
            "depth_valid": self.depth_valid,
        }


class DepthMapper:
    """
    Projects 2D detections into 3D space using the LiDAR depth map.

    Usage:
        mapper = DepthMapper()
        mapper.update_intrinsics(intrinsic_matrix)
        detections_3d = mapper.map(detections_2d, depth_frame)
    """

    def __init__(self):
        self._fx: float = 600.0  # Focal length x (will be updated from Record3D)
        self._fy: float = 600.0  # Focal length y
        self._cx: float = 320.0  # Principal point x
        self._cy: float = 240.0  # Principal point y
        self._has_intrinsics = False
        print("[DepthMapper] Initialized (waiting for intrinsics from Record3D)")

    def update_intrinsics(self, intrinsic_matrix: np.ndarray):
        """
        Update camera intrinsics from the Record3D intrinsic matrix.
        Called once when the stream starts (or if resolution changes).

        Args:
            intrinsic_matrix: 3x3 numpy array
                [[fx,  0, cx],
                 [ 0, fy, cy],
                 [ 0,  0,  1]]
        """
        self._fx = intrinsic_matrix[0, 0]
        self._fy = intrinsic_matrix[1, 1]
        self._cx = intrinsic_matrix[0, 2]
        self._cy = intrinsic_matrix[1, 2]
        self._has_intrinsics = True
        print(f"[DepthMapper] Intrinsics updated: fx={self._fx:.1f} fy={self._fy:.1f} "
              f"cx={self._cx:.1f} cy={self._cy:.1f}")

    def _sample_depth(self, depth_map: np.ndarray, cx: int, cy: int) -> tuple[float, bool]:
        """
        Sample depth at a point, using a small neighborhood for robustness.
        Takes the median of valid samples to reject noise/holes.

        Returns:
            (depth_meters, is_valid)
        """
        h, w = depth_map.shape[:2]
        r = config.DEPTH_SAMPLE_RADIUS

        # Clamp the sampling region to image bounds
        y_min = max(0, cy - r)
        y_max = min(h, cy + r + 1)
        x_min = max(0, cx - r)
        x_max = min(w, cx + r + 1)

        region = depth_map[y_min:y_max, x_min:x_max]

        # Filter to valid depth range
        valid_mask = (region > config.DEPTH_MIN_RANGE) & (region < config.DEPTH_MAX_RANGE)
        valid_depths = region[valid_mask]

        if len(valid_depths) == 0:
            return 0.0, False

        # Use median for robustness against outliers
        depth = float(np.median(valid_depths))
        return depth, True

    def _pixel_to_camera_3d(self, u: int, v: int, depth: float) -> tuple[float, float, float]:
        """
        Back-project a pixel coordinate + depth to 3D camera coordinates.

        Args:
            u, v: Pixel coordinates
            depth: Depth in meters

        Returns:
            (X, Y, Z) in camera coordinate frame (meters)
        """
        x = (u - self._cx) * depth / self._fx
        y = (v - self._cy) * depth / self._fy
        z = depth
        return x, y, z

    def _ground_plane_depth(self, y_feet: int) -> tuple[float, bool]:
        """
        Estimate depth from ground plane geometry using feet position.

        For a level camera at height h, a point on the ground at distance Z
        projects to pixel row:  v = fy * h / Z + cy
        Solving for Z:          Z = fy * h / (v - cy)

        This is monotonic and posture-invariant: crouching doesn't move y_max
        (feet stay on the ground), so Z stays stable even when the person's
        bounding box shrinks or center shifts.

        Returns:
            (depth_meters, is_valid)
        """
        # Feet must be below the horizon line (principal point ≈ horizon for level camera)
        margin = y_feet - self._cy
        if margin < 2.0:  # Too close to or above horizon — degenerate
            return 0.0, False

        z = self._fy * config.CAMERA_HEIGHT / margin

        if z < config.DEPTH_MIN_RANGE or z > config.DEPTH_MAX_RANGE:
            return 0.0, False

        return z, True

    def map(self, detections: list[Detection], depth_map: np.ndarray,
            camera_pose: np.ndarray | None = None,
            depth_source: str = "lidar") -> list[Detection3D]:
        """
        Map a list of 2D detections to 3D coordinates using the depth map.

        Args:
            detections: List of 2D Detection objects
            depth_map: LiDAR depth map (H, W) in meters
            camera_pose: Optional 4x4 camera-to-world transform
            depth_source: "lidar", "midas", or "mock"

        Returns:
            List of Detection3D objects with 3D positions
        """
        if depth_map is None or len(detections) == 0:
            return []

        # Handle depth map resolution mismatch with RGB
        # (LiDAR depth is typically lower resolution than RGB)
        depth_h, depth_w = depth_map.shape[:2]

        use_ground_plane = (depth_source == "midas")

        results = []

        for det in detections:
            # ── Ground Plane Constraint (MiDaS only) ──
            # For ground-based classes, derive Z from bbox y_max (feet) using
            # pinhole geometry.  This is posture-invariant: crouching doesn't
            # move the feet, so Z stays stable even though MiDaS may fluctuate.
            if use_ground_plane and det.class_name in config.GROUND_PLANE_CLASSES:
                y_feet = det.bbox[3]  # y2 = bottom of bbox = ground contact
                gp_depth, gp_valid = self._ground_plane_depth(y_feet)

                if gp_valid:
                    x, y, z = self._pixel_to_camera_3d(
                        det.center_x, det.center_y, gp_depth
                    )

                    if camera_pose is not None:
                        point_cam = np.array([x, y, z, 1.0])
                        point_world = camera_pose @ point_cam
                        x, y, z = point_world[0], point_world[1], point_world[2]

                    results.append(Detection3D.from_detection(
                        det, x=x, y=y, z=z,
                        depth_raw=gp_depth,
                        depth_valid=True,
                    ))
                    continue
                # Ground plane invalid — fall through to depth-map sampling

            # ── Standard Depth-Map Sampling ──
            # Scale detection center to depth map resolution if needed
            # (RGB might be 1920x1440 but depth is 256x192)
            scale_x = depth_w / max(det.bbox[2], 1)  # Approximate from bbox
            scale_y = depth_h / max(det.bbox[3], 1)

            # For now, assume both are same resolution or close enough
            # Record3D typically aligns them
            sample_x = min(det.center_x, depth_w - 1)
            sample_y = min(det.center_y, depth_h - 1)

            # Sample depth at detection center
            depth_val, is_valid = self._sample_depth(depth_map, sample_x, sample_y)

            if is_valid:
                # Back-project to 3D
                x, y, z = self._pixel_to_camera_3d(det.center_x, det.center_y, depth_val)

                # Transform to world coordinates if pose is available
                if camera_pose is not None:
                    point_cam = np.array([x, y, z, 1.0])
                    point_world = camera_pose @ point_cam
                    x, y, z = point_world[0], point_world[1], point_world[2]
            else:
                x, y, z = 0.0, 0.0, 0.0

            results.append(Detection3D.from_detection(
                det, x=x, y=y, z=z,
                depth_raw=depth_val,
                depth_valid=is_valid,
            ))

        return results


# ── Quick test ──────────────────────────────────────────
if __name__ == "__main__":
    # Test with synthetic data
    mapper = DepthMapper()

    # Simulate an iPhone 16 Pro intrinsic matrix
    intrinsics = np.array([
        [1400, 0, 960],
        [0, 1400, 720],
        [0, 0, 1]
    ], dtype=np.float64)
    mapper.update_intrinsics(intrinsics)

    # Create a fake depth map (2m everywhere, with an object at 1.5m)
    fake_depth = np.full((1440, 1920), 2.0, dtype=np.float32)
    fake_depth[600:800, 800:1100] = 1.5  # Object region

    # Create a fake detection
    fake_det = Detection(
        bbox=(800, 600, 1100, 800),
        confidence=0.92,
        class_id=0,
        class_name="person",
        center_x=950,
        center_y=700,
    )

    results = mapper.map([fake_det], fake_depth)
    for r in results:
        print(f"{r.class_name}: 3D position = ({r.x:.3f}, {r.y:.3f}, {r.z:.3f})m "
              f"valid={r.depth_valid}")

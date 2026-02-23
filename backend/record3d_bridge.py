"""
Record3D Bridge + Mock Bridge
──────────────────────────────────────────────────────────────
Connects to Record3D app on iPhone via USB.
MockRecord3DBridge provides synthetic data for testing without hardware.
"""

import threading
import time
import numpy as np
import cv2

try:
    import record3d
    RECORD3D_AVAILABLE = True
except ImportError:
    RECORD3D_AVAILABLE = False


class Record3DBridge:
    """Manages connection to Record3D iPhone app."""

    def __init__(self):
        self._rgb_frame = None
        self._depth_frame = None
        self._intrinsic_matrix = None
        self._camera_pose = None
        self._lock = threading.Lock()
        self._connected = False
        self._frame_count = 0
        self._fps = 0.0
        self._last_fps_time = time.time()
        self._fps_frame_count = 0
        self._device = None

    def start(self):
        if not RECORD3D_AVAILABLE:
            print("[Record3D] Library not installed. Use --mock mode.")
            return False

        print("[Record3D] Scanning for devices...")
        devs = record3d.Record3DStream.get_connected_devices()
        if not devs:
            print("[Record3D] No devices found!")
            return False

        self._device = record3d.Record3DStream()
        self._device.on_new_frame = self._on_new_frame
        self._device.on_stream_stopped = self._on_stream_stopped
        self._device.connect(devs[0])
        self._connected = True
        print("[Record3D] Connected!")
        return True

    def _on_new_frame(self):
        try:
            dev = self._device
            rgb = dev.get_rgb_frame() # type: ignore
            depth = dev.get_depth_frame() # pyright: ignore[reportOptionalMemberAccess]
            intrinsic = dev.get_intrinsic_mat() # pyright: ignore[reportOptionalMemberAccess]
            pose = dev.get_camera_pose() # type: ignore

            with self._lock:
                if rgb is not None and rgb.size > 0:
                    self._rgb_frame = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
                if depth is not None and depth.size > 0:
                    self._depth_frame = depth.copy()
                if intrinsic is not None:
                    self._intrinsic_matrix = np.array(intrinsic).reshape(3, 3)
                if pose is not None:
                    self._camera_pose = np.array(pose).reshape(4, 4)
                self._frame_count += 1
                self._fps_frame_count += 1
                now = time.time()
                elapsed = now - self._last_fps_time
                if elapsed >= 1.0:
                    self._fps = self._fps_frame_count / elapsed
                    self._fps_frame_count = 0
                    self._last_fps_time = now
        except Exception as e:
            print(f"[Record3D] Frame error: {e}")

    def _on_stream_stopped(self):
        print("[Record3D] Stream stopped!")
        self._connected = False

    def get_frames(self):
        with self._lock:
            rgb = self._rgb_frame.copy() if self._rgb_frame is not None else None
            depth = self._depth_frame.copy() if self._depth_frame is not None else None
        return rgb, depth

    def get_intrinsics(self):
        with self._lock:
            return self._intrinsic_matrix.copy() if self._intrinsic_matrix is not None else None

    def get_camera_pose(self):
        with self._lock:
            return self._camera_pose.copy() if self._camera_pose is not None else None

    @property
    def is_connected(self):
        return self._connected

    @property
    def fps(self):
        return self._fps

    @property
    def frame_count(self):
        return self._frame_count

    def stop(self):
        self._connected = False


class MockRecord3DBridge:
    """
    Mock bridge that generates synthetic tracking data directly.
    Bypasses YOLO entirely — produces fake detections so the full
    pipeline (tracker → kalman → analytics → dashboard) can be tested.
    """

    def __init__(self, width=640, height=480):
        self._width = width
        self._height = height
        self._connected = False
        self._frame_count = 0
        self._fps = 30.0
        self._lock = threading.Lock()

        # Simulated objects
        self._objects = [
            {"x": 120, "y": 80, "vx": 1.8, "vy": 2.1, "w": 90, "h": 110,
             "color": (255, 120, 45), "depth": 2.2, "label": "dog", "class_id": 16},
            {"x": 240, "y": 200, "vx": -2.2, "vy": 0.9, "w": 70, "h": 85,
             "color": (75, 200, 150), "depth": 1.8, "label": "bicycle", "class_id": 1},
            {"x": 380, "y": 120, "vx": 1.5, "vy": -1.6, "w": 100, "h": 95,
             "color": (200, 80, 255), "depth": 2.8, "label": "car", "class_id": 2},
            {"x": 50, "y": 320, "vx": 2.0, "vy": 1.3, "w": 60, "h": 75,
             "color": (100, 220, 100), "depth": 1.2, "label": "cat", "class_id": 15},
            {"x": 280, "y": 380, "vx": -1.2, "vy": -2.0, "w": 45, "h": 50,
             "color": (50, 150, 200), "depth": 3.5, "label": "baseball bat", "class_id": 34},
            {"x": 420, "y": 60, "vx": 1.4, "vy": 1.7, "w": 55, "h": 65,
             "color": (180, 100, 220), "depth": 2.0, "label": "book", "class_id": 73},
            {"x": 180, "y": 250, "vx": -1.8, "vy": 0.5, "w": 50, "h": 55,
             "color": (255, 200, 80), "depth": 2.6, "label": "apple", "class_id": 47},
        ]

        self._intrinsic_matrix = np.array([
            [600, 0, width / 2],
            [0, 600, height / 2],
            [0, 0, 1]
        ], dtype=np.float64)

    def start(self):
        print("[MockBridge] Starting synthetic data stream")
        self._connected = True
        return True

    def get_frames(self):
        if not self._connected:
            return None, None

        rgb = np.zeros((self._height, self._width, 3), dtype=np.uint8)
        rgb[:] = (30, 30, 35)
        depth = np.full((self._height, self._width), 5.0, dtype=np.float32)

        for obj in self._objects:
            obj["x"] += obj["vx"]
            obj["y"] += obj["vy"]
            if obj["x"] <= 0 or obj["x"] + obj["w"] >= self._width:
                obj["vx"] *= -1
            if obj["y"] <= 0 or obj["y"] + obj["h"] >= self._height:
                obj["vy"] *= -1
            obj["x"] = np.clip(obj["x"], 0, self._width - obj["w"])
            obj["y"] = np.clip(obj["y"], 0, self._height - obj["h"])

            x, y, w, h = int(obj["x"]), int(obj["y"]), obj["w"], obj["h"]
            cv2.rectangle(rgb, (x, y), (x + w, y + h), obj["color"], -1)
            depth[y:y + h, x:x + w] = obj["depth"]
            obj["depth"] += np.random.uniform(-0.02, 0.02)
            obj["depth"] = np.clip(obj["depth"], 0.5, 4.5)

        self._frame_count += 1
        return rgb, depth

    def get_mock_detections(self):
        """
        Return synthetic detections that bypass YOLO.
        This ensures the pipeline works even without real detection.
        """
        from detector import Detection
        from depth_mapper import Detection3D

        detections = []
        detections_3d = []

        for obj in self._objects:
            x, y, w, h = int(obj["x"]), int(obj["y"]), obj["w"], obj["h"]
            cx, cy = x + w // 2, y + h // 2

            det = Detection(
                bbox=(x, y, x + w, y + h),
                confidence=0.92,
                class_id=obj["class_id"],
                class_name=obj["label"],
                center_x=cx,
                center_y=cy,
            )
            detections.append(det)

            # Back-project to 3D using intrinsics
            fx, fy = self._intrinsic_matrix[0, 0], self._intrinsic_matrix[1, 1]
            cx_cam, cy_cam = self._intrinsic_matrix[0, 2], self._intrinsic_matrix[1, 2]
            z = obj["depth"]
            x3d = (cx - cx_cam) * z / fx
            y3d = (cy - cy_cam) * z / fy

            det3d = Detection3D.from_detection(
                det, x=x3d, y=y3d, z=z,
                depth_raw=z, depth_valid=True,
            )
            detections_3d.append(det3d)

        return detections, detections_3d

    def get_intrinsics(self):
        return self._intrinsic_matrix.copy()

    def get_camera_pose(self):
        return np.eye(4, dtype=np.float64)

    @property
    def is_connected(self):
        return self._connected

    @property
    def fps(self):
        return self._fps

    @property
    def frame_count(self):
        return self._frame_count

    def stop(self):
        self._connected = False
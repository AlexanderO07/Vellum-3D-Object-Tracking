"""
Camera Manager — Graceful Degradation
──────────────────────────────────────────────────────────────
Level 1 (Webcam Only):   Webcam RGB + MiDaS AI depth
Level 2 (iPhone LiDAR):  Record3D RGB + LiDAR depth

Key behaviors:
  - Webcam is opened FIRST (before Record3D) so it always works
  - If Record3D is available, Level 2 uses iPhone frames instead
  - If iPhone is unplugged mid-session → falls back to Level 1
  - If iPhone is plugged in mid-session → upgrades to Level 2
  - Record3D intrinsics are validated before use (handles API quirks)
"""

import time
import threading
import numpy as np
import cv2

import config

try:
    import record3d
    RECORD3D_AVAILABLE = True
except ImportError:
    RECORD3D_AVAILABLE = False


class CameraSource:
    """Single frame from any source."""
    def __init__(self, rgb, depth, intrinsics=None, camera_pose=None,
                 depth_source="none", source_name="unknown", cam_id="cam0"):
        self.rgb = rgb
        self.depth = depth
        self.intrinsics = intrinsics
        self.camera_pose = camera_pose
        self.depth_source = depth_source
        self.source_name = source_name
        self.cam_id = cam_id


class CameraManager:
    def __init__(self):
        self._level = 0
        self._running = False
        self._lock = threading.Lock()

        # Webcam (primary — backward compatible single-cam path)
        self._webcam = None
        self._webcam_ok = False

        # ── Multi-Camera Late Fusion ──
        # Extra UVC streams for dual-cam mode.  Key = cam_id ("cam1", "cam2", …)
        self._extra_cams: dict[str, cv2.VideoCapture] = {}
        self._extra_cam_ok: dict[str, bool] = {}
        self._extra_cam_intrinsics: dict[str, np.ndarray] = {}

        # Record3D
        self._r3d_device = None
        self._r3d_rgb = None
        self._r3d_depth = None
        self._r3d_intrinsics = None
        self._r3d_pose = None
        self._r3d_connected = False
        self._r3d_frame_count = 0

        # MiDaS (lazy loaded)
        self._midas = None
        self._midas_loaded = False
        
        # Depth map management
        self._depth_skip_counter = 0     
        self._last_depth_map = None      

        # FPS
        self._fps = 0.0
        self._frame_count = 0
        self._fps_time = time.time()
        

        # Default webcam intrinsics (approximate)
        self._webcam_intrinsics = np.array([
            [600, 0, config.WEBCAM_WIDTH / 2],
            [0, 600, config.WEBCAM_HEIGHT / 2],
            [0, 0, 1]
        ], dtype=np.float64)

    def start(self) -> int:
        print("=" * 60)
        print("  Camera Manager — Hardware Detection")
        print("=" * 60)

        # ── Step 1: Open webcam FIRST (so it always works) ──
        webcam_ok = self._open_webcam()

        # ── Step 2: Try Record3D (iPhone LiDAR) ──
        lidar_ok = False
        if RECORD3D_AVAILABLE:
            lidar_ok = self._connect_record3d()
        else:
            print("\n[CameraManager] record3d not installed — LiDAR unavailable")

        # ── Step 3: Determine level ──
        if lidar_ok:
            self._level = 2
            # Don't need MiDaS right now, but keep webcam ready as fallback
            print(f"\n[CameraManager] ✅ Level 2: iPhone LiDAR active")
            print(f"[CameraManager] Webcam {'ready as fallback' if webcam_ok else 'unavailable'}")
        elif webcam_ok:
            self._level = 1
            self._load_midas()
            print(f"\n[CameraManager] ✅ Level 1: Webcam + MiDaS AI Depth")
        else:
            print("\n[CameraManager] ❌ No cameras available!")
            return 0

        self._running = True
        print(f"[CameraManager] Operating at Level {self._level}")
        
        # ── Multi-Camera: open extra UVC streams ──
        extra_indices = [i for i in config.CAMERA_INDICES if i != config.WEBCAM_INDEX]
        for idx in extra_indices:
            cam_id = f"cam{idx}"
            ok = self._open_extra_webcam(idx, cam_id)
            if ok:
                print(f"[CameraManager] ✅ Extra camera {cam_id} (index {idx}) active")
            else:
                print(f"[CameraManager] ⚠️  Extra camera {cam_id} (index {idx}) failed")
        
        print()
        return self._level

    def _open_webcam(self) -> bool:
        """Try to open the laptop webcam."""
        print(f"\n[CameraManager] Opening webcam (index {config.WEBCAM_INDEX})...")
        self._webcam = cv2.VideoCapture(config.WEBCAM_INDEX)
        if not self._webcam.isOpened():
            print("[CameraManager] ⚠️  Could not open webcam")
            self._webcam = None
            return False

        self._webcam.set(cv2.CAP_PROP_FRAME_WIDTH, config.WEBCAM_WIDTH)
        self._webcam.set(cv2.CAP_PROP_FRAME_HEIGHT, config.WEBCAM_HEIGHT)
        self._webcam.set(cv2.CAP_PROP_FPS, config.WEBCAM_FPS)

        ret, test_frame = self._webcam.read()
        if ret and test_frame is not None:
            h, w = test_frame.shape[:2]
            print(f"[CameraManager] ✅ Webcam: {w}x{h}")
            self._webcam_intrinsics = np.array([
                [w * 0.9, 0, w / 2],
                [0, w * 0.9, h / 2],
                [0, 0, 1]
            ], dtype=np.float64)
            self._webcam_ok = True
            return True
        else:
            print("[CameraManager] ⚠️  Webcam opened but can't read frames")
            self._webcam.release()
            self._webcam = None
            return False

    def _connect_record3d(self) -> bool:
        """Try to connect to Record3D iPhone."""
        print("\n[CameraManager] Checking for Record3D devices...")
        try:
            devs = record3d.Record3DStream.get_connected_devices()
            if not devs:
                print("[CameraManager] No Record3D devices found")
                return False

            print(f"[CameraManager] Found {len(devs)} device(s), connecting...")
            self._r3d_device = record3d.Record3DStream()
            self._r3d_device.on_new_frame = self._on_r3d_frame
            self._r3d_device.on_stream_stopped = self._on_r3d_stopped
            self._r3d_device.connect(devs[0])
            self._r3d_connected = True

            # Wait briefly for first valid frame
            print("[CameraManager] Waiting for first LiDAR frame...")
            for _ in range(50):  # Up to 5 seconds
                time.sleep(0.1)
                with self._lock:
                    if self._r3d_rgb is not None:
                        print("[CameraManager] ✅ iPhone LiDAR streaming!")
                        return True

            print("[CameraManager] ⚠️  Record3D connected but no frames received")
            # Still return True — frames may start arriving shortly
            return self._r3d_connected

        except Exception as e:
            print(f"[CameraManager] Record3D error: {e}")
            return False

    def _load_midas(self):
        """Load MiDaS depth estimator (for Level 1)."""
        if self._midas_loaded:
            return
        print(f"\n[CameraManager] Loading MiDaS ({config.MIDAS_MODEL})...")
        try:
            from midas_depth import MidasDepthEstimator
            self._midas = MidasDepthEstimator()
            self._midas_loaded = True
            print("[CameraManager] ✅ MiDaS loaded!")
        except Exception as e:
            print(f"[CameraManager] ⚠️  MiDaS failed to load: {e}")
            print("[CameraManager] Depth estimation will be unavailable")

    # ── Multi-Camera Support ──────────────────────────────

    def _open_extra_webcam(self, index: int, cam_id: str) -> bool:
        """Open an additional UVC camera for multi-cam late fusion."""
        print(f"[CameraManager] Opening extra camera (index {index}, id={cam_id})...")
        cap = cv2.VideoCapture(index)
        if not cap.isOpened():
            print(f"[CameraManager] ⚠️  Could not open camera index {index}")
            return False

        cap.set(cv2.CAP_PROP_FRAME_WIDTH, config.WEBCAM_WIDTH)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, config.WEBCAM_HEIGHT)
        cap.set(cv2.CAP_PROP_FPS, config.WEBCAM_FPS)

        ret, test = cap.read()
        if not ret or test is None:
            print(f"[CameraManager] ⚠️  Camera {index} opened but can't read")
            cap.release()
            return False

        h, w = test.shape[:2]
        intrinsics = np.array([
            [w * 0.9, 0, w / 2],
            [0, w * 0.9, h / 2],
            [0, 0, 1]
        ], dtype=np.float64)

        self._extra_cams[cam_id] = cap
        self._extra_cam_ok[cam_id] = True
        self._extra_cam_intrinsics[cam_id] = intrinsics
        return True

    def get_frames(self) -> list[CameraSource]:
        """
        Get latest frame from ALL active cameras.

        Returns a list of CameraSource objects, each tagged with a cam_id:
          - "cam0" is always the primary (WEBCAM_INDEX or LiDAR)
          - "cam1", "cam2", … are extra UVC streams

        The detection thread iterates this list and pushes each frame
        through the YOLO queue tagged with its cam_id so results can
        be routed to per-camera Kalman trackers.
        """
        results = []

        # Primary camera (existing single-cam path)
        primary = self.get_frame()
        if primary is not None:
            primary.cam_id = "cam0"
            results.append(primary)

        # Extra cameras
        for cam_id, cap in self._extra_cams.items():
            if not self._extra_cam_ok.get(cam_id, False):
                continue
            ret, frame = cap.read()
            if not ret or frame is None:
                continue

            # MiDaS depth for extra cameras (reuse same estimator)
            depth = None
            if self._midas is not None:
                try:
                    depth = self._midas.estimate(frame)
                except Exception:
                    pass

            intrinsics = self._extra_cam_intrinsics.get(cam_id, self._webcam_intrinsics)
            results.append(CameraSource(
                rgb=frame, depth=depth, intrinsics=intrinsics,
                camera_pose=None, depth_source="midas",
                source_name=f"UVC {cam_id}",
                cam_id=cam_id,
            ))

        return results

    def _get_webcam_frame(self):
        if self._webcam is None or not self._webcam.isOpened():
            return None

        ret, frame = self._webcam.read()
        if not ret or frame is None:
            return None

        # MiDaS depth - SMART SKIPPING
        depth = None
        if self._midas is not None:
            # Only run heavy AI every 3 frames (0, 1, 2... run on 0)
            if self._depth_skip_counter % 3 == 0:
                try:
                    depth = self._midas.estimate(frame)
                    self._last_depth_map = depth # Cache it
                except Exception:
                    pass
            else:
                # Reuse the old map to save CPU
                depth = self._last_depth_map
            
            self._depth_skip_counter += 1

        self._tick_fps()
        return CameraSource(rgb=frame, depth=depth, intrinsics=self._webcam_intrinsics,
                            camera_pose=None, depth_source="midas",
                            source_name=f"Webcam + MiDaS ({config.MIDAS_MODEL})")
        
        
    # ── Record3D callbacks ──────────────────────────────

    def _on_r3d_frame(self):
        """Called by Record3D on every new iPhone frame."""
        try:
            dev = self._r3d_device
            if dev is None:
                return

            # Get RGB
            rgb = dev.get_rgb_frame()
            if rgb is None or rgb.size == 0:
                return

            # Get depth
            depth = dev.get_depth_frame()

            # Get intrinsics — Record3D API can return various shapes
            intrinsics = None
            try:
                raw_intrinsic = dev.get_intrinsic_mat()
                if raw_intrinsic is not None:
                    arr = np.array(raw_intrinsic, dtype=np.float64).flatten()
                    if arr.size == 9:
                        intrinsics = arr.reshape(3, 3)
                    elif arr.size >= 4:
                        # Some Record3D versions return [fx, fy, cx, cy]
                        fx, fy = arr[0], arr[1]
                        cx = arr[2] if arr.size > 2 else rgb.shape[1] / 2
                        cy = arr[3] if arr.size > 3 else rgb.shape[0] / 2
                        intrinsics = np.array([
                            [fx, 0, cx],
                            [0, fy, cy],
                            [0, 0, 1]
                        ], dtype=np.float64)
                    # else: single value or empty — skip, use default
            except Exception:
                pass  # Keep intrinsics as None, will use default

            # Get pose
            pose = None
            try:
                raw_pose = dev.get_camera_pose()
                if raw_pose is not None:
                    pose_arr = np.array(raw_pose, dtype=np.float64).flatten()
                    if pose_arr.size == 16:
                        pose = pose_arr.reshape(4, 4)
            except Exception:
                pass

            with self._lock:
                self._r3d_rgb = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
                if depth is not None and depth.size > 0:
                    self._r3d_depth = depth.copy()
                if intrinsics is not None:
                    self._r3d_intrinsics = intrinsics
                if pose is not None:
                    self._r3d_pose = pose
                self._r3d_frame_count += 1

        except Exception as e:
            # Only log occasionally to avoid spam
            if self._r3d_frame_count % 100 == 0:
                print(f"[CameraManager] Record3D frame error: {e}")

    def _on_r3d_stopped(self):
        """Called when iPhone is unplugged or Record3D stops."""
        print("\n[CameraManager] ⚠️  iPhone disconnected!")
        self._r3d_connected = False
        self._r3d_rgb = None
        self._r3d_depth = None

        if self._level == 2:
            print("[CameraManager] Downgrading to Level 1...")

            # Try to open webcam if it's not already open
            if not self._webcam_ok:
                self._open_webcam()

            if self._webcam_ok:
                self._load_midas()
                self._level = 1
                print("[CameraManager] ✅ Level 1 active (Webcam + MiDaS)")
                print("[CameraManager] Plug iPhone back in to restore Level 2\n")
            else:
                print("[CameraManager] ❌ No webcam available — no fallback!")
                self._running = False
    
    def change_webcam(self, index: int) -> bool:
        """Hot-swap the webcam index."""
        print(f"\n[CameraManager] Switching to webcam index {index}...")
        
        with self._lock:
            # Release old
            if self._webcam:
                self._webcam.release()
            
            # Open new
            new_cam = cv2.VideoCapture(index)
            if not new_cam.isOpened():
                print(f"[CameraManager] ❌ Could not open webcam {index}. Reverting...")
                # Try to revert to config default or 0
                self._webcam = cv2.VideoCapture(config.WEBCAM_INDEX)
                return False

            # Configure
            new_cam.set(cv2.CAP_PROP_FRAME_WIDTH, config.WEBCAM_WIDTH)
            new_cam.set(cv2.CAP_PROP_FRAME_HEIGHT, config.WEBCAM_HEIGHT)
            new_cam.set(cv2.CAP_PROP_FPS, config.WEBCAM_FPS)
            
            self._webcam = new_cam
            # Update global config so it persists if we restart logic
            config.WEBCAM_INDEX = index 
            print(f"[CameraManager] ✅ Switched to webcam {index}")
            return True

    # ── Frame retrieval ─────────────────────────────────

    def get_frame(self):
        """Get latest frame from best available source."""
        if not self._running:
            return None

        if self._level == 2 and self._r3d_connected:
            frame = self._get_lidar_frame()
            if frame is not None:
                return frame
            # LiDAR frame not ready yet — fall through to webcam if available

        if self._webcam_ok:
            return self._get_webcam_frame()

        return None

    def _get_lidar_frame(self):
        with self._lock:
            if self._r3d_rgb is None:
                return None
            rgb = self._r3d_rgb.copy()
            depth = self._r3d_depth.copy() if self._r3d_depth is not None else None
            intrinsics = self._r3d_intrinsics.copy() if self._r3d_intrinsics is not None else self._webcam_intrinsics
            pose = self._r3d_pose.copy() if self._r3d_pose is not None else None

        self._tick_fps()
        return CameraSource(rgb=rgb, depth=depth, intrinsics=intrinsics,
                            camera_pose=pose, depth_source="lidar",
                            source_name="iPhone LiDAR (Record3D)")


        self._tick_fps()
        return CameraSource(rgb=frame, depth=depth, intrinsics=self._webcam_intrinsics,
                            camera_pose=None, depth_source="midas",
                            source_name=f"Webcam + MiDaS ({config.MIDAS_MODEL})")

    def check_for_upgrade(self):
        """Check if iPhone was plugged in (Level 1 → 2)."""
        if self._level >= 2 or not RECORD3D_AVAILABLE or self._r3d_connected:
            return

        try:
            devs = record3d.Record3DStream.get_connected_devices()
            if devs:
                print("\n[CameraManager] 🔌 iPhone detected! Upgrading to Level 2...")
                self._r3d_device = record3d.Record3DStream()
                self._r3d_device.on_new_frame = self._on_r3d_frame
                self._r3d_device.on_stream_stopped = self._on_r3d_stopped
                self._r3d_device.connect(devs[0])
                self._r3d_connected = True
                self._level = 2
                print("[CameraManager] ✅ Level 2 active (LiDAR)!\n")
        except Exception:
            pass

    def _tick_fps(self):
        self._frame_count += 1
        now = time.time()
        elapsed = now - self._fps_time
        if elapsed >= 1.0:
            self._fps = self._frame_count / elapsed
            self._frame_count = 0
            self._fps_time = now

    @property
    def level(self):
        return self._level

    @property
    def level_name(self):
        if self._level == 2:
            return "Level 2: iPhone LiDAR (Record3D)"
        elif self._level == 1:
            return "Level 1: Webcam + MiDaS AI Depth"
        return "Not started"

    @property
    def depth_source(self):
        return "lidar" if self._level == 2 else "midas"

    @property
    def fps(self):
        return self._fps

    @property
    def is_running(self):
        return self._running

    def stop(self):
        self._running = False
        if self._webcam is not None:
            self._webcam.release()
        # Release extra cameras
        for cam_id, cap in self._extra_cams.items():
            try:
                cap.release()
            except Exception:
                pass
        self._extra_cams.clear()
        self._extra_cam_ok.clear()
        self._r3d_connected = False
        print("[CameraManager] Stopped")
import sys
import os
import time
import json
import math
import asyncio
import threading
import random
import tempfile
from contextlib import asynccontextmanager
import torch.multiprocessing as mp
import queue

import numpy as np
import cv2
import msgpack
from fastapi import FastAPI, WebSocket, WebSocketDisconnect, Body, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, StreamingResponse

import config
from detector import ObjectDetector
from depth_mapper import DepthMapper
from tracker import ObjectTracker
from kalman_tracker import KalmanTrackerManager
from analytics import AnalyticsEngine
from camera_pose_provider import create_pose_provider, CameraPoseProvider

# Import Re-ID handler
try:
    from reid_handler import ReIDHandler
    REID_AVAILABLE = True
except ImportError:
    REID_AVAILABLE = False
    print("Warning: Re-ID handler not available.")

# Import new HUD module
try:
    from hud import HeadsUpDisplay
    HUD_AVAILABLE = True
except ImportError:
    HUD_AVAILABLE = False
    print("Warning: MediaPipe not found. HUD disabled.")

USE_MOCK = "--mock" in sys.argv

# ── Type imports for annotations ──
from typing import Optional, TYPE_CHECKING
if TYPE_CHECKING:
    from camera_manager import CameraManager

# Global State
camera_manager: Optional["CameraManager"] = None
detector: Optional[ObjectDetector] = None
depth_mapper: Optional[DepthMapper] = None
tracker: Optional[ObjectTracker] = None
kalman_manager: Optional["KalmanTrackerManager"] = None
analytics_engine: Optional[AnalyticsEngine] = None
hud_engine: Optional["HeadsUpDisplay"] = None
reid_handler: Optional["ReIDHandler"] = None

# Multi-Camera: per-camera tracker and depth_mapper instances
# Key = cam_id ("cam0", "cam1", …). Populated in init_pipeline().
cam_trackers: dict[str, ObjectTracker] = {}
cam_depth_mappers: dict[str, DepthMapper] = {}

# Multiprocessing State
yolo_in_queue = None
yolo_out_queue = None
yolo_process = None
yolo_pause_event = None  # Multiprocessing Event to pause inference during training

# Control Flags
target_class = None
hud_enabled = False

# Shared state
latest_detections_3d = []
latest_detections_by_cam: dict[str, list] = {}   # cam_id → [Detection3D, ...]
detections_lock = threading.Lock()
latest_payload = {}
payload_lock = threading.Lock()
ws_clients_lock = asyncio.Lock()
ws_clients: set = set()

# Latest video frame for Re-ID (works in both mock and real mode)
latest_video_frame = None
video_frame_lock = threading.Lock()

# Clean frame for training capture (BEFORE any cv2 drawing operations)
latest_clean_frame = None
clean_frame_lock = threading.Lock()

# Purge lock: held during full state reset to prevent tracking thread corruption
purge_lock = threading.Lock()

# ── Video Replay (HIL Simulation) ──
# When set, detection thread reads from this video file instead of mock sim.
# Written by /api/video/upload_mock, read by detection thread.
active_mock_video_path: str | None = None
mock_video_lock = threading.Lock()
_replay_detector: ObjectDetector | None = None     # Lazy-loaded YOLO for replay
_replay_midas = None                                # Lazy-loaded MiDaS for replay

# Control
pipeline_running = False
frame_count = 0
detection_fps = 0.0
tracking_fps = 0.0

# Frame skipping state
last_yolo_frame = 0
last_yolo_detections = []

# Shared velocity cache: tracking thread writes, detection thread reads
# Format: {track_id: {"class_name": str, "x": float, "z": float, "vx": float, "vy": float, "vz": float, "bbox": tuple}}
# Using track_id keys avoids spatial grid collisions when objects are close together
kalman_velocity_cache = {}
velocity_cache_lock = threading.Lock()

# Shared track labels: tracking thread writes, detection thread reads for webcam overlay
# Format: {(x, y, z): (track_id, class_name)}
latest_track_labels = {}
track_labels_lock = threading.Lock()

# Source info
source_info = {
    "level": 0,
    "depth_source": "mock",
    "source_name": "Starting...",
}
source_lock = threading.Lock()

# Camera pose (world-space transform)
camera_yaw = 0.0          # radians — shared between detection & tracking threads
camera_yaw_lock = threading.Lock()
pose_provider: CameraPoseProvider | None = None

# Video Streaming
latest_webcam_jpeg = None
latest_phone_jpeg = None
video_lock = threading.Lock()


def _cleanup_replay_file(path: str):
    """Safely delete an ephemeral replay video from the OS temp directory."""
    if not path:
        return
    try:
        if os.path.exists(path):
            os.remove(path)
            print(f"[Replay] Cleaned up temp file: {os.path.basename(path)}")
    except OSError as e:
        print(f"[Replay] Warning: could not delete temp file: {e}")


# ── SMART MOCK ENGINE ───────────────────────────────────
class SmartMockSimulation:
    """
    Physics-based simulation for mock mode with class-specific kinematics.

    Movement models:
      • Vehicles  — Ackermann-like steering with turning-radius constraints.
      • Pedestrians — Weave/pause/speed-change, loitering, direction reversal.
      • Animals   — Erratic burst-and-freeze, sharp heading changes.
      • Flyers (bird/kite/airplane) — Full 6DOF: altitude sweeps, lateral
        banking, climb/dive oscillation.

    Scene layout (metres, right-hand Y-up):
        X: -6 … +6     (lateral)
        Y:  0 … 15      (altitude — ground objects ≈ 0-2 m)
        Z: -2 … 30      (depth — camera at origin looking +Z)

    Re-ID stress tests:
      • Lateral occlusion crossings (person walks behind a car).
      • Departed objects re-enter from a random edge with the same color
        fingerprint so the Re-ID network must stitch the ID back together.
    """

    # ── visible-area bounds ──
    X_MIN, X_MAX = -6, 6
    Y_MIN, Y_MAX = 0, 15       # altitude ceiling (flyers only)
    Z_MIN, Z_MAX = -2, 30

    # ── Ackermann minimum turning radii (metres) per class ──
    _TURN_RADIUS = {
        "car": 5.5, "truck": 8.0, "bus": 11.0,
        "motorcycle": 3.0, "bicycle": 2.0,
    }

    def __init__(self):
        self.objects: list[dict] = []
        self._class_colors: dict[int, tuple] = {}
        self.departed: list[dict] = []
        self._returned_ids: set[int] = set()
        self._next_crossing: float = time.time() + random.uniform(10, 20)

        # ── Stress-test state (manual trigger only) ──
        INF = float("inf")
        self._stress_tests = {
            "crossover":       {"next": INF, "interval": (15, 30)},
            "swarm":           {"next": INF, "active": False, "end": 0},
            "scale_variance":  {"next": INF, "interval": (25, 40)},
            "frame_drop":      {"next": INF, "dropping": False, "end": 0},
            "false_positive":  {"next": INF, "interval": (20, 35),
                                "transients": []},
        }
        self._stress_log: list[dict] = []  # structured results journal
        self._max_objects = 8              # normal cap (raised to 150 during swarm)

        # Command registry — easy to extend
        self.STRESS_COMMANDS: dict[str, dict] = {
            "crossover":      {"label": "Cross-Over",       "desc": "Two same-class entities cross paths (ID-swap test)"},
            "swarm":          {"label": "Swarm",            "desc": "Spawn N entities for D seconds (configurable)"},
            "scale_variance": {"label": "Scale Variance",   "desc": "Entity rushes Z=25 → Z=0.5 (50× scale change)"},
            "frame_drop":     {"label": "Frame Drop",       "desc": "3-second camera freeze (hardware interrupt)"},
            "false_positive": {"label": "False Positives",  "desc": "Inject 3-frame transient ghost detections"},
        }

        # Seed scene
        self.spawn_entity("car",     x=-2, z=20, speed=5.0,
                          heading=-math.pi/2 + random.uniform(-0.15, 0.15))
        self.spawn_entity("person",  x=1,  z=8,  speed=1.2,
                          heading=random.uniform(-math.pi, math.pi))
        self.spawn_entity("bicycle", x=-1, z=15, speed=4.0,
                          heading=-math.pi/2 + random.uniform(-0.1, 0.1))
        self.spawn_entity("dog",     x=2,  z=5,  speed=2.0,
                          heading=random.uniform(-math.pi, math.pi))
        self.spawn_entity("bird",    x=0,  z=12, speed=3.5,
                          heading=random.uniform(-math.pi, math.pi), y=5.0)

    # ── colour fingerprint ───────────────────────────────────────────
    def _ensure_color(self, obj_id: int):
        if obj_id not in self._class_colors:
            hue = (obj_id * 37) % 180
            sat = 180 + (obj_id % 75)
            val = 180 + ((obj_id * 13) % 75)
            self._class_colors[obj_id] = (hue, sat, val)

    # ── edge spawning ────────────────────────────────────────────────
    def _random_edge_spawn(self, is_flyer=False, inside=False):
        """Position + inward heading on a random edge of the visible volume.
        
        Args:
            inside: If True, spawn just INSIDE bounds (for returning objects)
                    so they aren't culled on the same tick they appear.
        """
        # Offset: negative = outside bounds (new arrivals), positive = inside
        off = 0.3 if inside else -0.5
        edge = random.choice(["left", "right", "far", "close"])
        if edge == "left":
            x, z = self.X_MIN + off, random.uniform(2, 25)
            heading = random.uniform(-math.pi/4, math.pi/4)
        elif edge == "right":
            x, z = self.X_MAX - off, random.uniform(2, 25)
            heading = random.uniform(3*math.pi/4, 5*math.pi/4)
        elif edge == "far":
            x, z = random.uniform(-4, 4), self.Z_MAX - (off if inside else -1)
            heading = random.uniform(-3*math.pi/4, -math.pi/4)
        else:
            x, z = random.uniform(-4, 4), self.Z_MIN + (off if inside else -1)
            heading = random.uniform(math.pi/4, 3*math.pi/4)
        y = random.uniform(3, 10) if is_flyer else 0
        return x, y, z, heading

    # ── spawn ────────────────────────────────────────────────────────
    def spawn_entity(self, cls, x, z, speed, heading=None, obj_id=None, y=0.0):
        if obj_id is None:
            obj_id = random.randint(1000, 9999)
        if heading is None:
            heading = random.uniform(-math.pi, math.pi)
        self._ensure_color(obj_id)

        is_flyer = cls in ("bird", "kite", "airplane")

        obj = {
            "class": cls,
            "x": x, "y": y, "z": z,
            "heading": heading,    # XZ-plane direction (radians)
            "speed": speed,
            "vx": speed * math.cos(heading),
            "vy": 0.0,            # vertical velocity (flyers)
            "vz": speed * math.sin(heading),
            "id": obj_id,
            "t_offset": random.random() * 10,
            # ── steering schedule ──
            "next_turn": time.time() + random.uniform(1, 4),
            # ── pedestrian pause ──
            "paused_until": 0.0,
            # ── Ackermann wheel angle (vehicles) ──
            "steer_angle": 0.0,             # current front-wheel angle (rad)
            "target_steer": 0.0,            # desired wheel angle
            "wheelbase": 2.5 if cls in ("car", "truck", "bus") else 1.4,
            # ── 6DOF flyer state ──
            "pitch": 0.0,                   # nose pitch (rad) — climb/dive
            "target_alt": y if is_flyer else 0.0,
        }
        self.objects.append(obj)

    # ── per-class steering helpers ───────────────────────────────────
    @staticmethod
    def _clamp(val, lo, hi):
        return max(lo, min(hi, val))

    def _steer_vehicle(self, obj, dt, t):
        """Ackermann-like steering: smoothly interpolate wheel angle,
        compute heading change from turning radius."""
        cls = obj["class"]
        min_r = self._TURN_RADIUS.get(cls, 5.0)
        max_steer = math.atan(obj["wheelbase"] / min_r)  # max front-wheel angle

        # Pick a new target wheel angle periodically
        if t > obj["next_turn"]:
            obj["target_steer"] = random.uniform(-max_steer, max_steer)
            obj["next_turn"] = t + random.uniform(3, 8)

        # Smooth interpolation toward target (simulates mechanical lag)
        steer_rate = 0.8 * dt  # rad/s
        diff = obj["target_steer"] - obj["steer_angle"]
        obj["steer_angle"] += self._clamp(diff, -steer_rate, steer_rate)

        # Heading change = speed * tan(steer) / wheelbase  (bicycle model)
        if abs(obj["steer_angle"]) > 0.001:
            turn_rate = (obj["speed"] * math.tan(obj["steer_angle"])) / obj["wheelbase"]
            obj["heading"] += turn_rate * dt

        obj["vx"] = obj["speed"] * math.cos(obj["heading"])
        obj["vz"] = obj["speed"] * math.sin(obj["heading"])
        obj["x"] += obj["vx"] * dt
        obj["z"] += obj["vz"] * dt

        # Ground-locked height
        if cls in ("car", "truck", "bus"):
            obj["y"] = 1.2 + math.sin(t * 3 + obj["t_offset"]) * 0.01
        else:
            obj["y"] = 1.0 + math.sin(t * 5 + obj["t_offset"]) * 0.02

    def _steer_pedestrian(self, obj, dt, t):
        """Weave, pause, change speed, reverse direction."""
        # ── Pause / loiter ──
        if t < obj["paused_until"]:
            # Stationary — tiny weight shift
            obj["x"] += math.sin(t * 0.5 + obj["t_offset"]) * 0.002
            obj["y"] = 1.0
            return

        if t > obj["next_turn"]:
            roll = random.random()
            if roll < 0.15:
                # 15 % chance: full stop / loiter 1-4 s
                obj["paused_until"] = t + random.uniform(1, 4)
                obj["next_turn"] = obj["paused_until"] + random.uniform(1, 3)
                return
            elif roll < 0.35:
                # 20 % chance: sharp 90-180° reversal (someone forgot something)
                obj["heading"] += random.uniform(math.pi * 0.5, math.pi)
            else:
                # Normal weave
                obj["heading"] += random.uniform(-math.pi/3, math.pi/3)

            obj["speed"] = self._clamp(
                obj["speed"] * random.uniform(0.5, 1.5), 0.3, 2.2
            )
            obj["next_turn"] = t + random.uniform(1.5, 4)

        obj["vx"] = obj["speed"] * math.cos(obj["heading"])
        obj["vz"] = obj["speed"] * math.sin(obj["heading"])
        obj["x"] += obj["vx"] * dt
        obj["z"] += obj["vz"] * dt

        # Walking bob
        obj["y"] = 1.0 + math.sin(t * 10 + obj["t_offset"]) * 0.03

    def _steer_animal(self, obj, dt, t):
        """Erratic burst-and-freeze: sharp turns, speed spikes."""
        if t > obj["next_turn"]:
            if random.random() < 0.25:
                # Freeze (sniff / look around)
                obj["speed"] = 0.1
                obj["next_turn"] = t + random.uniform(0.5, 2)
            else:
                obj["heading"] += random.uniform(-math.pi * 0.8, math.pi * 0.8)
                obj["speed"] = self._clamp(
                    random.uniform(0.5, 5.0), 0.3, 5.0
                )
                obj["next_turn"] = t + random.uniform(0.3, 2)

        obj["vx"] = obj["speed"] * math.cos(obj["heading"])
        obj["vz"] = obj["speed"] * math.sin(obj["heading"])
        obj["x"] += obj["vx"] * dt
        obj["z"] += obj["vz"] * dt
        # Low centre of gravity
        cls = obj["class"]
        base_y = 0.35 if cls == "dog" else 0.25  # cat
        obj["y"] = base_y + math.sin(t * 15 + obj["t_offset"]) * 0.02

    def _steer_flyer(self, obj, dt, t):
        """6DOF: lateral sweeps, altitude oscillation, banking."""
        if t > obj["next_turn"]:
            obj["heading"] += random.uniform(-math.pi/2, math.pi/2)
            obj["target_alt"] = self._clamp(
                obj["target_alt"] + random.uniform(-3, 3), 2, 12
            )
            obj["speed"] = self._clamp(
                obj["speed"] * random.uniform(0.6, 1.4), 1.0, 8.0
            )
            obj["next_turn"] = t + random.uniform(1, 4)

        # ── Altitude PD controller ──
        alt_err = obj["target_alt"] - obj["y"]
        obj["vy"] += self._clamp(alt_err * 2.0, -6, 6) * dt  # spring
        obj["vy"] *= 0.95  # damping
        obj["y"] += obj["vy"] * dt
        obj["y"] = self._clamp(obj["y"], 1.0, self.Y_MAX)

        # ── Lateral + depth ──
        obj["vx"] = obj["speed"] * math.cos(obj["heading"])
        obj["vz"] = obj["speed"] * math.sin(obj["heading"])
        obj["x"] += obj["vx"] * dt
        obj["z"] += obj["vz"] * dt

    def _steer_small(self, obj, dt, t):
        """Small rolling / bouncing objects (sports ball, bottle)."""
        if t > obj["next_turn"]:
            obj["heading"] += random.uniform(-math.pi/3, math.pi/3)
            obj["speed"] = self._clamp(obj["speed"] * random.uniform(0.7, 1.3), 0.1, 3.0)
            obj["next_turn"] = t + random.uniform(2, 6)

        obj["vx"] = obj["speed"] * math.cos(obj["heading"])
        obj["vz"] = obj["speed"] * math.sin(obj["heading"])
        obj["x"] += obj["vx"] * dt
        obj["z"] += obj["vz"] * dt

        if obj["class"] == "sports ball":
            obj["y"] = 0.15 + abs(math.sin(t * 4 + obj["t_offset"])) * 0.3
        else:
            obj["y"] = 0.2

    # ── occlusion crossing spawner ───────────────────────────────────
    def _maybe_spawn_crossing(self, t):
        """Periodically create a lateral crossing event — two objects on
        intersecting paths so one occludes the other, forcing a Re-ID stitch."""
        if t < self._next_crossing:
            return

        self._next_crossing = t + random.uniform(15, 30)

        # Pick a depth where the crossing will happen
        cross_z = random.uniform(5, 20)

        # Object A: person moving left → right across the frame
        self.spawn_entity("person", x=self.X_MIN - 0.5, z=cross_z,
                          speed=random.uniform(1.0, 1.8), heading=0.0)     # → +X

        # Object B: car or truck moving right → left (will occlude the person)
        occluder = random.choice(["car", "truck"])
        self.spawn_entity(occluder, x=self.X_MAX + 1, z=cross_z + random.uniform(-1, 1),
                          speed=random.uniform(3.0, 5.0), heading=math.pi)  # → -X

        print(f"[Mock] Spawned lateral crossing at z≈{cross_z:.0f} — "
              f"person vs {occluder} (Re-ID stress test)")

    # ── STRESS TEST LOG ──────────────────────────────────────────────
    def _log_test(self, test_name: str, detail: dict):
        entry = {"test": test_name, "time": time.time(), **detail}
        self._stress_log.append(entry)
        if len(self._stress_log) > 200:
            self._stress_log.pop(0)
        print(f"[StressTest/{test_name}] {detail}")

    def get_stress_log(self) -> list[dict]:
        """Return structured stress-test journal (JSON-serialisable)."""
        return list(self._stress_log)

    # Scene presets for swarm spawning
    SWARM_SCENES = {
        "all":     ["person", "car", "dog", "bicycle", "bird", "truck", "motorcycle"],
        "outdoor": ["person", "bird", "dog", "cat"],
        "traffic": ["car", "truck"],
    }

    def trigger_test(self, name: str, params: dict | None = None) -> dict:
        """Manually fire a stress test by name. Returns status dict.
        
        For 'swarm', accepts optional params:
            count (int): number of entities to spawn (default 150, max 500)
            duration (float): seconds to keep swarm alive (default 10, max 120)
            scene (str): 'all', 'outdoor', or 'traffic'
        """
        if name not in self.STRESS_COMMANDS:
            return {"status": "error", "message": f"Unknown test: {name}"}
        # Force-schedule it to run on the very next update() tick
        st = self._stress_tests[name]
        if name == "swarm" and st["active"]:
            return {"status": "busy", "message": "Swarm already active"}
        if name == "frame_drop" and st["dropping"]:
            return {"status": "busy", "message": "Frame drop already active"}
        # Swarm-specific parameters
        if name == "swarm" and params:
            st["_req_count"] = max(1, min(int(params.get("count", 150)), 500))
            st["_req_duration"] = max(1, min(float(params.get("duration", 10)), 120))
            scene = str(params.get("scene", "all")).lower()
            st["_req_scene"] = scene if scene in self.SWARM_SCENES else "all"
        st["next"] = 0  # triggers immediately on next update()
        self._log_test(name, {"action": "manual_trigger", **(params or {})})
        return {"status": "ok", "test": name}

    # ── TEST 1: CROSS-OVER (Occlusion / ID-Swap) ────────────────────
    def _run_crossover_test(self, t):
        """Two same-class entities at different depths crossing laterally.
        If the Re-ID network swaps their IDs mid-cross, it's a failure."""
        st = self._stress_tests["crossover"]
        if t < st["next"]:
            return
        st["next"] = t + random.uniform(*st["interval"])

        cross_z_a = random.uniform(6, 14)
        cross_z_b = cross_z_a + random.uniform(1.5, 3.0)  # slightly different depth

        id_a = random.randint(5000, 5499)
        id_b = random.randint(5500, 5999)

        # Both are the SAME class — maximum confusion for the tracker
        cls = random.choice(["person", "car"])
        speed = 1.5 if cls == "person" else 4.0

        # A moves left→right, B moves right→left at similar depth
        self.spawn_entity(cls, x=self.X_MIN - 0.5, z=cross_z_a,
                          speed=speed, heading=0.0, obj_id=id_a)        # → +X
        self.spawn_entity(cls, x=self.X_MAX + 0.5, z=cross_z_b,
                          speed=speed * 0.9, heading=math.pi, obj_id=id_b)  # → -X

        self._log_test("crossover", {
            "action": "spawned",
            "class": cls,
            "id_a": id_a, "z_a": round(cross_z_a, 1),
            "id_b": id_b, "z_b": round(cross_z_b, 1),
        })

    # ── TEST 2: PAYLOAD SATURATION (Swarm) ───────────────────────────
    def _run_swarm_test(self, t):
        """Flood the scene with N concurrent entities for D seconds.
        Count, duration, and scene preset are configurable via trigger_test().
        
        Entities spawn well inside the visible area with inward-biased headings
        and moderate speeds so they persist for the full duration rather than
        immediately flying out of bounds."""
        st = self._stress_tests["swarm"]
        if st["active"]:
            if t > st["end"]:
                # Swarm over — kill the extras, restore normal cap
                before = len(self.objects)
                self.objects = self.objects[:8]
                self._max_objects = 8
                st["active"] = False
                st["next"] = t + random.uniform(90, 150)  # long cooldown
                self._log_test("swarm", {
                    "action": "ended", "killed": before - len(self.objects),
                })
            return  # Let them live during the swarm window

        if t < st["next"]:
            return

        # Read user-requested count/duration/scene or fall back to defaults
        req_count = st.pop("_req_count", 150)
        req_duration = st.pop("_req_duration", 10.0)
        req_scene = st.pop("_req_scene", "all")

        st["active"] = True
        st["end"] = t + req_duration
        self._max_objects = req_count

        classes = self.SWARM_SCENES.get(req_scene, self.SWARM_SCENES["all"])

        # Speed caps per class so entities stay in the scene longer
        speed_ranges = {
            "person": (0.4, 1.6), "dog": (0.5, 2.5), "cat": (0.4, 2.0),
            "bird": (1.0, 3.0), "car": (1.5, 5.0), "truck": (1.0, 3.5),
            "motorcycle": (2.0, 5.0), "bicycle": (1.5, 4.0),
        }

        # Centre of visible area for inward-bias calculation
        cx = (self.X_MIN + self.X_MAX) / 2
        cz = (self.Z_MIN + self.Z_MAX) / 2

        spawned = 0
        for _ in range(req_count - len(self.objects)):
            cls = random.choice(classes)
            is_flyer = cls in ("bird", "kite", "airplane")

            # Spawn well inside bounds (30% margin) so they don't exit instantly
            margin_x = (self.X_MAX - self.X_MIN) * 0.3
            margin_z = (self.Z_MAX - self.Z_MIN) * 0.3
            x = random.uniform(self.X_MIN + margin_x, self.X_MAX - margin_x)
            z = random.uniform(self.Z_MIN + margin_z, self.Z_MAX - margin_z)
            y = random.uniform(2, 8) if is_flyer else 0

            lo, hi = speed_ranges.get(cls, (0.5, 3.0))
            spd = random.uniform(lo, hi)

            # Heading biased toward scene centre (±60°) so entities mill around
            angle_to_centre = math.atan2(cz - z, cx - x)
            heading = angle_to_centre + random.uniform(-math.pi / 3, math.pi / 3)

            self.spawn_entity(cls, x, z, spd, heading=heading, y=y)
            spawned += 1

        self._log_test("swarm", {
            "action": "started", "spawned": spawned,
            "total": len(self.objects), "duration_s": req_duration,
            "scene": req_scene,
        })

    # ── TEST 3: SCALE VARIANCE (far → near rush) ────────────────────
    def _run_scale_variance_test(self, t):
        """Spawn an entity at Z=25 moving fast toward Z=0.5.
        The bounding box grows ~50× in pixel area. Tests whether the Re-ID
        embedding still matches after that extreme scale change."""
        st = self._stress_tests["scale_variance"]
        if t < st["next"]:
            return
        st["next"] = t + random.uniform(*st["interval"])

        obj_id = random.randint(6000, 6999)
        cls = random.choice(["person", "car"])
        speed = 8.0 if cls == "car" else 3.5

        # Heading ≈ straight toward camera (-π/2)
        self.spawn_entity(cls, x=random.uniform(-1, 1), z=25.0,
                          speed=speed,
                          heading=-math.pi/2 + random.uniform(-0.05, 0.05),
                          obj_id=obj_id)

        self._log_test("scale_variance", {
            "action": "spawned", "class": cls, "id": obj_id,
            "start_z": 25.0, "speed": speed,
        })

    # ── TEST 4: HARDWARE INTERRUPT (frame drop) ─────────────────────
    @property
    def is_frame_dropping(self) -> bool:
        """Detection thread checks this to suppress frame output."""
        st = self._stress_tests["frame_drop"]
        if not st["dropping"]:
            return False
        if time.time() > st["end"]:
            st["dropping"] = False
            self._log_test("frame_drop", {"action": "resumed"})
            return False
        return True

    def _run_frame_drop_test(self, t):
        """Simulate a 3-second camera hardware freeze. The detection thread
        will stop emitting detections; the UI should show fading-mesh ghost
        reconstruction via velocity interpolation."""
        st = self._stress_tests["frame_drop"]
        if st["dropping"]:
            return
        if t < st["next"]:
            return

        st["dropping"] = True
        st["end"] = t + 3.0
        st["next"] = t + random.uniform(40, 70)

        self._log_test("frame_drop", {
            "action": "started", "duration_s": 3,
            "active_objects": len(self.objects),
        })

    # ── TEST 5: FALSE-POSITIVE GHOSTING (transient flash) ───────────
    def _tick_false_positives(self, t, active_dets, MockDet):
        """Inject / age transient detections that last only 3 frames."""
        st = self._stress_tests["false_positive"]

        # Spawn a new transient?
        if t > st["next"]:
            st["next"] = t + random.uniform(*st["interval"])
            fp_id = random.randint(9000, 9999)
            self._ensure_color(fp_id)
            cls = random.choice(["person", "dog", "cat", "bottle"])
            x = random.uniform(-3, 3)
            z = random.uniform(3, 18)
            y = 1.0 if cls == "person" else 0.3
            dist = max(z, 0.1)
            u = 320 + (x / dist) * 500
            v = 240 - (y / dist) * 500
            scale = 1000 / dist
            bbox = [u - scale/2, v - scale, u + scale/2, v + scale]

            st["transients"].append({
                "id": fp_id,
                "frames_left": 3,
                "det": MockDet(cls, 0.45, bbox, (x, y, z), fp_id),
            })
            self._log_test("false_positive", {
                "action": "injected", "class": cls, "id": fp_id,
                "pos": {"x": round(x, 2), "z": round(z, 2)},
            })

        # Age existing transients — emit if frames_left > 0
        surviving = []
        for tr in st["transients"]:
            if tr["frames_left"] > 0:
                active_dets.append(tr["det"])
                tr["frames_left"] -= 1
                surviving.append(tr)
            else:
                self._log_test("false_positive", {
                    "action": "expired", "id": tr["id"],
                })
        st["transients"] = surviving

    # ── main tick ────────────────────────────────────────────────────
    def update(self, dt):
        t = time.time()
        active_dets = []

        class MockDet:
            def __init__(self, cls, conf, bbox, pos, obj_id):
                self.class_name, self.confidence, self.bbox = cls, conf, bbox
                self.position_3d, self.depth_valid = pos, True
                self.class_id = abs(hash(cls)) % 90
                self.x, self.y, self.z = pos
                self.obj_id = obj_id

        # ── Run stress tests ──
        self._run_crossover_test(t)        # Test 1: ID-swap occlusion
        self._run_swarm_test(t)            # Test 2: 150-entity payload saturation
        self._run_scale_variance_test(t)   # Test 3: far→near scale rush
        self._run_frame_drop_test(t)       # Test 4: 3s camera freeze

        # ── Spawn new randoms from edges ──
        if len(self.objects) < self._max_objects and random.random() < 0.025:
            choices = [
                ("car", 5.0), ("truck", 4.0), ("motorcycle", 7.0),
                ("person", 1.3), ("dog", 2.5), ("bicycle", 4.0),
                ("bird", 3.5), ("sports ball", 1.5),
            ]
            cls, base_spd = random.choice(choices)
            spd = base_spd * random.uniform(0.7, 1.3)
            is_flyer = cls in ("bird", "kite", "airplane")
            x, y, z, heading = self._random_edge_spawn(is_flyer=is_flyer)
            self.spawn_entity(cls, x, z, spd, heading=heading, y=y)

        # ── Lateral occlusion crossings ──
        self._maybe_spawn_crossing(t)

        # ── Return departed objects (Re-ID test) ──
        returning = []
        for dep in self.departed[:]:
            elapsed = t - dep["departed_at"]
            if elapsed > random.uniform(8, 15):
                if dep["class"] in ("person", "car", "dog", "bicycle", "bird"):
                    if random.random() < 0.35:
                        is_flyer = dep["class"] in ("bird", "kite", "airplane")
                        x, y, z, heading = self._random_edge_spawn(is_flyer=is_flyer, inside=True)
                        print(f"[Mock] {dep['class']} #{dep['id']} returning from edge (Re-ID test)!")
                        self.spawn_entity(
                            dep["class"], x, z, dep["speed"],
                            heading=heading, obj_id=dep["id"], y=y,
                        )
                        self._returned_ids.add(dep["id"])
                returning.append(dep)  # remove from departed regardless
        for dep in returning:
            self.departed.remove(dep)

        # ── Move every object ──
        remaining = []
        for obj in self.objects:
            c = obj["class"]

            # Dispatch to class-specific kinematics
            if c in ("car", "truck", "bus"):
                self._steer_vehicle(obj, dt, t)
            elif c in ("motorcycle", "bicycle", "skateboard"):
                self._steer_vehicle(obj, dt, t)
            elif c == "person":
                self._steer_pedestrian(obj, dt, t)
            elif c in ("dog", "cat"):
                self._steer_animal(obj, dt, t)
            elif c in ("bird", "kite", "airplane"):
                self._steer_flyer(obj, dt, t)
            else:
                self._steer_small(obj, dt, t)

            # ── Bounds check ──
            in_bounds = (self.X_MIN < obj["x"] < self.X_MAX and
                         self.Z_MIN < obj["z"] < self.Z_MAX)
            # Flyers also have an altitude bound
            if c in ("bird", "kite", "airplane"):
                in_bounds = in_bounds and obj["y"] > 0.5

            if in_bounds:
                remaining.append(obj)
                dist = max(obj["z"], 0.1)
                u = 320 + (obj["x"] / dist) * 500
                v = 240 - (obj["y"] / dist) * 500   # higher Y → higher on screen
                scale = 1000 / dist
                bbox = [u - scale/2, v - scale, u + scale/2, v + scale]
                active_dets.append(
                    MockDet(c, 0.95, bbox,
                            (obj["x"], obj["y"], obj["z"]), obj["id"]))
            else:
                # Cache for potential Re-ID return (once only)
                if (c in ("person", "car", "dog", "bicycle", "bird")
                        and obj["id"] not in self._returned_ids):
                    self.departed.append({
                        "class": c, "id": obj["id"],
                        "speed": obj["speed"],
                        "last_x": obj["x"], "last_z": obj["z"],
                        "departed_at": t,
                    })
                    if len(self.departed) > 20:
                        self.departed.pop(0)

        self.objects = remaining

        # Test 5: inject transient false-positive detections (3 frames only)
        self._tick_false_positives(t, active_dets, MockDet)

        return active_dets
    
    def render_frame(self, detections):
        """
        Generate a video frame with colored patches for each object.
        
        CRITICAL FOR RE-ID: Each object has a unique color "fingerprint"
        so the feature extractor can distinguish between objects.
        Without this, Re-ID sees black pixels and can't match anyone.
        """
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        
        # Add simulation mode label
        cv2.putText(frame, "SIMULATION MODE", (20, 40), 
                   cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        
        # Render each object as a colored rectangle with texture
        for det in detections:
            x1, y1, x2, y2 = [max(0, min(int(v), frame.shape[1 if i%2==0 else 0]-1)) 
                             for i, v in enumerate(det.bbox)]
            
            if x2 <= x1 or y2 <= y1:
                continue
                
            # Get unique color for this object
            obj_id = getattr(det, 'obj_id', hash(det.class_name))
            if obj_id in self._class_colors:
                hue, sat, val = self._class_colors[obj_id]
            else:
                hue = (obj_id * 37) % 180
                sat, val = 200, 200
            
            # Create colored patch in HSV then convert to BGR
            h, w = y2 - y1, x2 - x1
            if h > 0 and w > 0:
                patch = np.zeros((h, w, 3), dtype=np.uint8)
                # Fill with base color
                patch[:, :, 0] = hue  # H
                patch[:, :, 1] = sat  # S
                patch[:, :, 2] = val  # V
                
                # Add noise/texture for more unique fingerprints
                noise = np.random.randint(-20, 20, (h, w), dtype=np.int16)
                patch[:, :, 2] = np.clip(patch[:, :, 2].astype(np.int16) + noise, 0, 255).astype(np.uint8)
                
                # Add stripes pattern based on class
                stripe_spacing = 8 if det.class_name in ["person", "dog"] else 15
                for i in range(0, w, stripe_spacing):
                    if i + 2 < w:
                        patch[:, i:i+2, 2] = max(0, val - 40)
                
                # Convert to BGR
                patch_bgr = cv2.cvtColor(patch, cv2.COLOR_HSV2BGR)
                
                # Blend onto frame
                frame[y1:y2, x1:x2] = patch_bgr
                
                # Draw label
                label = f"{det.class_name}"
                cv2.putText(frame, label, (x1, y1 - 5), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        
        return frame

mock_sim = SmartMockSimulation()


# ── TRUE MULTIPROCESSING WORKER ─────────────────────────
def yolo_worker(in_q, out_q, pause_event=None):
    """
    Runs YOLOv8 in a completely separate OS process to escape the Python GIL.
    
    Accepts either:
      - A raw numpy frame (legacy single-cam path)
      - A tuple (cam_id, frame) for multi-camera routing
    
    Returns:
      - (cam_id, detections) tuple.  cam_id defaults to "cam0" for
        legacy raw-frame submissions.
    
    Args:
        in_q: Input queue for frames
        out_q: Output queue for detections
        pause_event: Optional multiprocessing.Event - when set, worker pauses
                     inference to free VRAM for training operations
    """
    import traceback
    try:
        from detector import ObjectDetector
        print("[YOLO Process] Initializing model in dedicated VRAM...")
        detector = ObjectDetector()
        print("[YOLO Process] Active and waiting for frames.")
        
        while True:
            # Check pause signal (allows training to use VRAM)
            if pause_event is not None and pause_event.is_set():
                # Unload model to free VRAM
                if detector is not None:
                    del detector.model
                    detector = None
                    import torch
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                    print("[YOLO Process] Paused - VRAM freed for training")
                
                # Wait until unpaused
                while pause_event.is_set():
                    time.sleep(0.1)
                    # Check for poison pill while paused
                    try:
                        item = in_q.get_nowait()
                        if item is None:
                            return
                        # Could be (cam_id, frame) or raw frame — handle poison pill
                        if isinstance(item, tuple) and item[0] is None:
                            return
                    except:
                        pass
                
                # Reload model
                print("[YOLO Process] Resuming - reloading model...")
                detector = ObjectDetector()
                print("[YOLO Process] Model reloaded")
                continue
            
            item = in_q.get()
            if item is None:  # Poison pill
                break
            
            # Unpack: accept (cam_id, frame) tuple or raw frame
            if isinstance(item, tuple) and len(item) == 2 and isinstance(item[0], str):
                cam_id, frame = item
            else:
                cam_id, frame = "cam0", item
            
            if detector is not None:
                detections = detector.detect(frame)
                out_q.put((cam_id, detections))
            else:
                out_q.put((cam_id, []))  # Return empty if paused
    except Exception as e:
        print(f"[YOLO Process] Fatal Error: {e}")
        traceback.print_exc()


def _find_best_velocity_match(det, cache_snapshot: dict, max_dist: float = 1.5) -> tuple:
    """
    Find the best velocity match for a detection using 3D proximity search.
    
    Unlike the old grid-based approach (which caused collisions when objects
    were within 0.5m of each other), this searches all cached tracks and
    finds the closest one by Euclidean distance.
    
    Args:
        det: Detection with x, z, class_name attributes
        cache_snapshot: Copy of kalman_velocity_cache
        max_dist: Maximum 3D distance to consider a match (meters)
        
    Returns:
        (vx, vy, vz) tuple or (0, 0, 0) if no match found
    """
    best_dist = max_dist
    best_vel = (0.0, 0.0, 0.0)
    
    for track_id, data in cache_snapshot.items():
        # Only match same class
        if data["class_name"] != det.class_name:
            continue
        
        # Euclidean distance in XZ plane (ignore Y for ground-based tracking)
        dx = det.x - data["x"]
        dz = det.z - data["z"]
        dist = (dx * dx + dz * dz) ** 0.5
        
        if dist < best_dist:
            best_dist = dist
            best_vel = (data["vx"], data["vy"], data["vz"])
    
    return best_vel


def _predict_detections(last_detections, dt: float):
    """
    Apply velocity-based prediction using REAL Kalman velocities.
    
    CRITICAL: This function uses the kalman_velocity_cache which is populated
    by the tracking thread with actual Kalman filter velocities. Without real
    velocities, objects would appear to stand still during skipped frames,
    then teleport when the next YOLO detection arrives.
    
    Uses proximity-based matching (not grid keys) to avoid velocity collisions
    when multiple objects are close together.
    """
    if not last_detections:
        return []
    
    predicted = []
    
    with velocity_cache_lock:
        cache_snapshot = dict(kalman_velocity_cache)
    
    for det in last_detections:
        # Find best velocity match using 3D proximity search
        vx, vy, vz = _find_best_velocity_match(det, cache_snapshot)
        
        # Extrapolate position using velocity
        pred_x = det.x + vx * dt
        pred_y = det.y + vy * dt
        pred_z = det.z + vz * dt
        
        # Also extrapolate bbox in 2D (approximate based on depth change)
        x1, y1, x2, y2 = det.bbox
        if det.z > 0.1 and pred_z > 0.1:
            # Scale bbox based on depth change (closer = bigger)
            depth_ratio = det.z / pred_z
            cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
            hw, hh = (x2 - x1) / 2 * depth_ratio, (y2 - y1) / 2 * depth_ratio
            # Also shift center based on lateral movement
            if det.z > 0.5:
                focal_approx = 500  # Approximate focal length in pixels
                cx += vx * dt * focal_approx / det.z
                cy += vy * dt * focal_approx / det.z
            pred_bbox = (int(cx - hw), int(cy - hh), int(cx + hw), int(cy + hh))
        else:
            pred_bbox = det.bbox
        
        # Create new predicted detection
        class PredictedDet:
            def __init__(self, original, px, py, pz, pbbox, vel):
                self.class_name = original.class_name
                self.confidence = original.confidence * 0.98  # Small decay
                self.bbox = pbbox
                self.position_3d = (px, py, pz)
                self.depth_valid = original.depth_valid
                self.class_id = original.class_id
                self.x, self.y, self.z = px, py, pz
                # Store velocity for next prediction
                self._vel = vel
        
        predicted.append(PredictedDet(det, pred_x, pred_y, pred_z, pred_bbox, (vx, vy, vz)))
    
    return predicted


def init_pipeline():
    global camera_manager, detector, depth_mapper, tracker, kalman_manager, analytics_engine, hud_engine, reid_handler
    global yolo_in_queue, yolo_out_queue, yolo_process, yolo_pause_event
    global cam_trackers, cam_depth_mappers

    if HUD_AVAILABLE:
        hud_engine = HeadsUpDisplay()
    
    if REID_AVAILABLE and config.REID_ENABLED:
        reid_handler = ReIDHandler()
        
    print("=" * 60)
    print(" Startup — Tracker (High-Performance Mode)")
    print("=" * 60)
    
    # Show active camera indices
    cam_list = ", ".join(str(i) for i in config.CAMERA_INDICES)
    print(f"\n  Camera indices: [{cam_list}]")
    if len(config.CAMERA_INDICES) < 2:
        print(f"  → Single-cam mode. For dual camera, set CAMERA_INDICES = [0, 1] in config.py")

    # ── INIT TRUE MULTIPROCESSING ──
    if config.USE_MULTIPROCESSING and not USE_MOCK:
        try:
            mp.set_start_method('spawn', force=True)
        except RuntimeError:
            pass
        # Increase queue depth when multiple cameras are active
        q_size = config.DETECTION_QUEUE_SIZE * max(1, len(config.CAMERA_INDICES))
        yolo_in_queue = mp.Queue(maxsize=q_size)
        yolo_out_queue = mp.Queue(maxsize=q_size)
        yolo_pause_event = mp.Event()  # Allows training to pause inference
        yolo_process = mp.Process(target=yolo_worker, args=(yolo_in_queue, yolo_out_queue, yolo_pause_event), daemon=True)
        yolo_process.start()
    else:
        if not USE_MOCK:
            detector = ObjectDetector()

    if USE_MOCK:
        print("\n  Mode: MOCK (synthetic data)\n")
    else:
        from camera_manager import CameraManager
        camera_manager = CameraManager()
        level = camera_manager.start()
        if level == 0:
            print("\n⚠️  No cameras available — falling back to MOCK mode")
            camera_manager = None

    depth_mapper = DepthMapper()
    tracker = ObjectTracker()
    kalman_manager = KalmanTrackerManager(fps=config.WEBCAM_FPS)
    analytics_engine = AnalyticsEngine()

    # ── Multi-Camera: per-camera tracker + depth_mapper ──
    # cam0 reuses the global `tracker` and `depth_mapper` for backward compat.
    # Additional cameras get their own instances with ID offsets so Kalman
    # coordinates never collide across cameras.
    cam_trackers["cam0"] = tracker
    cam_depth_mappers["cam0"] = depth_mapper
    for i, cam_idx in enumerate(config.CAMERA_INDICES):
        cam_id = f"cam{cam_idx}"
        if cam_id == "cam0":
            continue  # Already set above as global tracker
        offset = (i + 1) * config.MULTI_CAM_ID_OFFSET
        cam_trackers[cam_id] = ObjectTracker(id_offset=offset)
        cam_depth_mappers[cam_id] = DepthMapper()
        print(f"  Per-camera tracker: {cam_id} (id_offset={offset})")

    # Pose provider — Identity for mock/webcam, Record3D for iPhone
    global pose_provider
    hw_level = 0
    if not USE_MOCK and camera_manager is not None:
        hw_level = camera_manager.level
    pose_provider = create_pose_provider(hw_level)
    print(f"  Pose provider: {pose_provider.__class__.__name__} (level {hw_level})")


# ── DETECTION THREAD (with Frame Skipping + Throttle) ──────────────
def run_detection_thread():
    global latest_detections_3d, latest_detections_by_cam, detection_fps, source_info, pipeline_running, latest_webcam_jpeg
    global last_yolo_frame, last_yolo_detections
    global latest_video_frame, latest_clean_frame, latest_track_labels
    global camera_yaw
    global _replay_detector, _replay_midas, active_mock_video_path

    intrinsics_updated = False
    intrinsics_updated_per_cam: dict[str, bool] = {}  # Multi-cam intrinsics tracking
    det_count = 0
    det_fps_time = time.time()
    last_loop = time.time()
    local_frame_count = 0

    print(f"[Detection] Thread started (frame_skip={config.FRAME_SKIP_ENABLED}, interval={config.FRAME_SKIP_INTERVAL})")

    while pipeline_running:
        try:
            current_time = time.time()
            dt = current_time - last_loop
            last_loop = current_time
            local_frame_count += 1
            
            # ── VIDEO REPLAY PATH (HIL Simulation) ──
            # When a test video has been uploaded, read frames from it
            # through real YOLO + MiDaS instead of the mock sim.
            with mock_video_lock:
                _replay_path = active_mock_video_path

            if _replay_path and (USE_MOCK or camera_manager is None):
                # Lazy-init YOLO + MiDaS on first replay frame
                if _replay_detector is None:
                    print("[Replay] Initializing YOLO detector for video replay...")
                    _replay_detector = ObjectDetector()
                    print("[Replay] YOLO ready.")
                if _replay_midas is None:
                    print("[Replay] Initializing MiDaS depth estimator...")
                    from midas_depth import MidasDepthEstimator
                    _replay_midas = MidasDepthEstimator()
                    print("[Replay] MiDaS ready.")

                # Open capture if not already open or path changed
                if not hasattr(run_detection_thread, '_replay_cap') or \
                   run_detection_thread._replay_cap is None or \
                   getattr(run_detection_thread, '_replay_cap_path', None) != _replay_path:
                    if hasattr(run_detection_thread, '_replay_cap') and run_detection_thread._replay_cap is not None:
                        run_detection_thread._replay_cap.release()
                    run_detection_thread._replay_cap = cv2.VideoCapture(_replay_path)
                    run_detection_thread._replay_cap_path = _replay_path
                    run_detection_thread._replay_last_yolo_frame = 0
                    run_detection_thread._replay_last_dets = []
                    print(f"[Replay] Opened video: {os.path.basename(_replay_path)}")

                cap = run_detection_thread._replay_cap
                ret, frame_bgr = cap.read()

                if not ret:
                    # End of video — loop back to start
                    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    ret, frame_bgr = cap.read()

                if not ret:
                    # Truly unreadable — clean up and revert to mock
                    print("[Replay] Video unreadable, reverting to mock simulation.")
                    cap.release()
                    run_detection_thread._replay_cap = None
                    _cleanup_replay_file(_replay_path)
                    with mock_video_lock:
                        active_mock_video_path = None
                    continue  # Skip this tick, next iteration falls to mock path
                else:
                    # Frame skipping: only run YOLO+MiDaS every N frames,
                    # use velocity-based prediction on skipped frames.
                    frames_since_yolo = local_frame_count - run_detection_thread._replay_last_yolo_frame
                    run_yolo = (not config.FRAME_SKIP_ENABLED or
                                frames_since_yolo >= config.FRAME_SKIP_INTERVAL or
                                local_frame_count == 1 or
                                not run_detection_thread._replay_last_dets)

                    if run_yolo:
                        frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
                        raw_dets = _replay_detector.detect(frame_rgb)
                        depth_map = _replay_midas.estimate(frame_bgr)
                        detections_3d = depth_mapper.map(raw_dets, depth_map, depth_source="midas")

                        run_detection_thread._replay_last_yolo_frame = local_frame_count
                        run_detection_thread._replay_last_dets = detections_3d
                        last_yolo_frame = local_frame_count
                        last_yolo_detections = detections_3d
                    else:
                        # Velocity-based prediction (same as real hardware path)
                        detections_3d = _predict_detections(run_detection_thread._replay_last_dets, dt)

                    video_frame = frame_bgr.copy()

                    # Store clean frame for training capture / Re-ID
                    with clean_frame_lock:
                        latest_clean_frame = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB).copy()

                    # Update tracker frame size for edge gating
                    h_f, w_f = frame_bgr.shape[:2]
                    tracker.update_frame_size(w_f, h_f)

                    with camera_yaw_lock:
                        camera_yaw = 0.0
                    with source_lock:
                        source_info = {"level": 1, "depth_source": "midas", "source_name": "Video Replay"}

            # ── SMART MOCK PATH ──
            elif USE_MOCK or camera_manager is None:
                # Test 4: hardware interrupt — suppress detections for 3s
                if mock_sim.is_frame_dropping:
                    # Still tick the sim (objects keep moving internally)
                    mock_sim.update(dt)
                    # Emit ZERO detections — camera is "frozen"
                    detections_3d = []
                    # Keep showing last frame (frozen camera effect)
                    video_frame = None
                    with video_frame_lock:
                        if latest_video_frame is not None:
                            video_frame = latest_video_frame  # reuse stale frame
                    if video_frame is None:
                        video_frame = np.zeros((480, 640, 3), dtype=np.uint8)
                        cv2.putText(video_frame, "CAMERA INTERRUPT", (120, 240),
                                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
                else:
                    detections_3d = mock_sim.update(dt)
                    # Use textured rendering for Re-ID to work in mock mode
                    video_frame = mock_sim.render_frame(detections_3d)
                
                # Mock detections are already in world-space; yaw stays 0
                with camera_yaw_lock:
                    camera_yaw = 0.0
                with source_lock:
                    source_info = {"level": 0, "depth_source": "mock", "source_name": "Smart Sim"}
                time.sleep(1.0 / config.WEBCAM_FPS)

            # ── REAL HARDWARE PATH (Multi-Camera Late Fusion) ──
            # Fetches frames from ALL active cameras, submits them through the
            # single YOLO worker tagged with (cam_id, frame) tuples, then routes
            # results to per-camera depth mappers and trackers.
            #
            # Queue blocking analysis:
            #   The YOLO worker processes sequentially (~30ms/frame on GPU).
            #   With 2 cameras at FRAME_SKIP_INTERVAL=3 and 60fps tick rate,
            #   effective submission rate is ~40 frames/sec vs ~33 YOLO capacity.
            #   Excess frames are gracefully dropped via `block=False` + queue.Full.
            else:
                camera_frames = camera_manager.get_frames()
                if not camera_frames:
                    time.sleep(0.002)
                    continue

                primary_source = camera_frames[0]  # cam0 for video display / MJPEG

                # Per-camera intrinsics update (first frame only)
                for source in camera_frames:
                    cid = source.cam_id
                    if not intrinsics_updated_per_cam.get(cid) and source.intrinsics is not None:
                        dm = cam_depth_mappers.get(cid, depth_mapper)
                        dm.update_intrinsics(source.intrinsics)
                        intrinsics_updated_per_cam[cid] = True
                    if not intrinsics_updated and source.intrinsics is not None:
                        depth_mapper.update_intrinsics(source.intrinsics)
                        intrinsics_updated = True

                run_yolo = True
                if config.FRAME_SKIP_ENABLED:
                    frames_since_yolo = local_frame_count - last_yolo_frame
                    run_yolo = frames_since_yolo >= config.FRAME_SKIP_INTERVAL or local_frame_count == 1

                all_detections_3d = []
                per_cam_dets: dict[str, list] = {}

                if run_yolo:
                    # ── Submit all camera frames to YOLO ──
                    if config.USE_MULTIPROCESSING and yolo_in_queue is not None:
                        # Clear stale results from previous tick
                        while not yolo_out_queue.empty():
                            try: yolo_out_queue.get_nowait()
                            except: pass

                        # Submit tagged frames (non-blocking — drop if worker is busy)
                        submitted_ids = []
                        for source in camera_frames:
                            try:
                                yolo_in_queue.put((source.cam_id, source.rgb), block=False)
                                submitted_ids.append(source.cam_id)
                            except queue.Full:
                                break  # Worker saturated — drop remaining this tick

                        # Collect one result per submitted frame (FIFO order guaranteed)
                        yolo_results: dict[str, list] = {}
                        for _ in submitted_ids:
                            try:
                                cam_id, detections = yolo_out_queue.get(timeout=2.0)
                                yolo_results[cam_id] = detections
                            except queue.Empty:
                                print("[Detection] YOLO process timeout!")
                                break
                    else:
                        # Single-process fallback — run YOLO sequentially per camera
                        yolo_results = {}
                        for source in camera_frames:
                            yolo_results[source.cam_id] = detector.detect(source.rgb)

                    # ── Per-camera depth mapping + world-space transform ──
                    for source in camera_frames:
                        cid = source.cam_id
                        if cid not in yolo_results:
                            continue

                        dm = cam_depth_mappers.get(cid, depth_mapper)
                        cam_dets_3d = dm.map(
                            yolo_results[cid], source.depth,
                            depth_source=source.depth_source or "midas",
                        )

                        # Update pose provider with latest sensor data
                        if pose_provider is not None:
                            pose_provider.update(camera_pose=source.camera_pose)

                        # World-space transform (rotate camera-space XZ by yaw)
                        if pose_provider is not None:
                            current_yaw = pose_provider.yaw
                            with camera_yaw_lock:
                                camera_yaw = current_yaw
                            for det in cam_dets_3d:
                                det.x, det.y, det.z = pose_provider.camera_to_world(det.x, det.y, det.z)

                        # Update per-camera tracker frame size for edge gating
                        ct = cam_trackers.get(cid, tracker)
                        h_f, w_f = source.rgb.shape[:2]
                        ct.update_frame_size(w_f, h_f)

                        per_cam_dets[cid] = cam_dets_3d
                        all_detections_3d.extend(cam_dets_3d)

                    last_yolo_frame = local_frame_count
                    last_yolo_detections = all_detections_3d
                    detections_3d = all_detections_3d
                else:
                    # Frame-skip prediction — velocity-based forward integration
                    detections_3d = _predict_detections(last_yolo_detections, dt)
                    per_cam_dets = {"cam0": detections_3d}
                    time.sleep(1.0 / config.WEBCAM_FPS)

                # Use primary camera for video display / source info
                source = primary_source

                with source_lock:
                    source_info = {
                        "level": camera_manager.level,
                        "depth_source": source.depth_source,
                        "source_name": source.source_name,
                    }
                
                # CRITICAL: Capture clean frame BEFORE any cv2 drawing operations
                # This ensures training samples don't have neon bounding boxes baked in
                with clean_frame_lock:
                    latest_clean_frame = source.rgb.copy()

                # Update tracker with actual frame dimensions for edge gating
                h_frame, w_frame = source.rgb.shape[:2]
                tracker.update_frame_size(w_frame, h_frame)
                
                # Store per-camera detections for tracking thread
                with detections_lock:
                    latest_detections_by_cam = dict(per_cam_dets)
                
                video_frame = source.rgb.copy()

            # Filter targets
            if target_class:
                detections_3d = [d for d in detections_3d if d.class_name == target_class]

            with detections_lock:
                latest_detections_3d = detections_3d
                # Also filter per-camera detections for multi-cam tracking thread
                if target_class and latest_detections_by_cam:
                    latest_detections_by_cam = {
                        cid: [d for d in dets if d.class_name == target_class]
                        for cid, dets in latest_detections_by_cam.items()
                    }

            # Draw boxes for MJPEG stream
# Color mapping dictionary matching App.jsx (BGR format for OpenCV)
            ui_colors = {
                "person": (123, 232, 0), "bicycle": (204, 255, 0), "car": (51, 51, 255),
                "motorcycle": (0, 238, 255), "bus": (0, 170, 255), "truck": (0, 102, 255),
                "cat": (255, 102, 204), "dog": (255, 102, 204), "chair": (255, 85, 136),
                "cell phone": (119, 85, 255), "laptop": (255, 221, 85),
                "bottle": (48, 160, 240), "cup": (255, 144, 48)
            }

            # Draw boxes for MJPEG stream
            for d in detections_3d:
                x1, y1, x2, y2 = [int(v) for v in d.bbox]
                # Default to a bright blue if class isn't in mapping
                color = ui_colors.get(d.class_name, (255, 144, 48)) 
                
                # Override to bright green if it is the specifically targeted class
                if target_class and d.class_name == target_class:
                    color = (0, 255, 0)
                
                cv2.rectangle(video_frame, (x1, y1), (x2, y2), color, 2)
                
                # Try to find matching track ID from tracking thread
                label = f"{d.class_name} {int(d.confidence * 100)}%"
                with track_labels_lock:
                    # Search for nearby track position (within 0.2m tolerance)
                    for (tx, ty, tz), (tid, tclass) in latest_track_labels.items():
                        dx = abs(d.x - tx)
                        dy = abs(d.y - ty)
                        dz = abs(d.z - tz)
                        if dx < 0.2 and dy < 0.2 and dz < 0.2:
                            label = f"{tclass} #{tid}"
                            break
                
                (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
                cv2.rectangle(video_frame, (x1, y1 - th - 6), (x1 + tw + 4, y1), color, -1)
                cv2.putText(video_frame, label, (x1 + 2, y1 - 4), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)
            
            if hud_enabled and hud_engine:
                video_frame = hud_engine.process(video_frame)

            # Store video frame for Re-ID (before JPEG compression)
            with video_frame_lock:
                latest_video_frame = video_frame.copy()

            _, jpeg = cv2.imencode(".jpg", video_frame, [cv2.IMWRITE_JPEG_QUALITY, 70])
            with video_lock:
                latest_webcam_jpeg = jpeg.tobytes()

            # Stats
            det_count += 1
            if current_time - det_fps_time >= 1.0:
                detection_fps = det_count / (current_time - det_fps_time)
                det_count = 0
                det_fps_time = current_time

        except Exception as e:
            print(f"[Detection] Error: {e}")
            time.sleep(0.1)


# ── TRACKING THREAD (with Re-ID) ────────────────────────
def run_tracking_thread():
    global frame_count, latest_payload, tracking_fps, pipeline_running, latest_track_labels

    target_interval = 1.0 / config.WS_BROADCAST_RATE
    trk_count = 0
    trk_fps_time = time.time()
    
    prev_track_ids = set()
    prev_track_classes = {}
    prev_smoothed_states = {}

    print(f"[Tracking] Thread started ({config.WS_BROADCAST_RATE}fps)")

    while pipeline_running:
        try:
            # Brief yield to purge operations (non-blocking check)
            if purge_lock.locked():
                time.sleep(0.01)
                continue

            loop_start = time.time()
            frame_count += 1

            with detections_lock:
                current_detections_3d = list(latest_detections_3d)
                current_dets_by_cam = dict(latest_detections_by_cam) if latest_detections_by_cam else {}
            with source_lock:
                current_source = source_info.copy()

            # ── Per-camera tracking (prevents Kalman coordinate collision) ──
            # Each camera's detections are routed to its own ObjectTracker
            # instance (with offset IDs).  Results are merged into a single
            # `tracked_objects` list for unified Kalman/Re-ID/analytics.
            tracked_objects = []
            if current_dets_by_cam:
                for cid, cam_dets in current_dets_by_cam.items():
                    ct = cam_trackers.get(cid, tracker)
                    cam_tracked = ct.update(cam_dets, frame_count)
                    # Tag each track with its source camera
                    for t in cam_tracked:
                        t.source_cam = cid
                    tracked_objects.extend(cam_tracked)
            else:
                # Fallback: single-camera / mock mode
                tracked_objects = tracker.update(current_detections_3d, frame_count)

            smoothed_states = {}
            for t in tracked_objects:
                state = kalman_manager.update(t.track_id, t.position_3d, t.depth_valid)
                if state is not None:
                    smoothed_states[t.track_id] = state

            with velocity_cache_lock:
                kalman_velocity_cache.clear()
                for t in tracked_objects:
                    state = smoothed_states.get(t.track_id)
                    if state:
                        kalman_velocity_cache[t.track_id] = {
                            "class_name": t.class_name,
                            "x": state.x, "y": state.y, "z": state.z,
                            "vx": state.vx, "vy": state.vy, "vz": state.vz,
                            "bbox": t.bbox
                        }
            
            with track_labels_lock:
                latest_track_labels.clear()
                for t in tracked_objects:
                    state = smoothed_states.get(t.track_id)
                    if state:
                        key = (round(state.x, 1), round(state.y, 1), round(state.z, 1))
                        latest_track_labels[key] = (t.track_id, t.class_name)

            active_ids = {t.track_id for t in tracked_objects}
            
            # ── RE-ID PROCESSING ──
            entity_ids = {}
            ghost_targets = []
            
            if reid_handler and config.REID_ENABLED:
                new_tracks = [t for t in tracked_objects if t.state == "new" and t.track_id not in prev_track_ids]
                
                # CRITICAL FIX: Calculate newly lost tracks manually without get_all_tracks()
                newly_lost_ids = prev_track_ids - active_ids
                
                class DummyLostTrack:
                    def __init__(self, tid, cls_name, loss_reason=""):
                        self.track_id = tid
                        self.class_name = cls_name
                        self.position_3d = (0, 0, 0)
                        self.loss_reason = loss_reason
                
                # Pull loss_reason from ALL per-camera trackers' internal state
                all_internal = {}
                for ct in cam_trackers.values():
                    for t in ct.get_all_tracks():
                        all_internal[t.track_id] = t
                # Fallback: also check global tracker (mock mode)
                if not all_internal:
                    all_internal = {t.track_id: t for t in tracker.get_all_tracks()}
                lost_tracks = []
                for tid in newly_lost_ids:
                    cls = prev_track_classes.get(tid, "unknown")
                    reason = getattr(all_internal.get(tid), 'loss_reason', '') if tid in all_internal else ''
                    lost_tracks.append(DummyLostTrack(tid, cls, reason))
                
                reid_frame = None
                if new_tracks:
                    if USE_MOCK or camera_manager is None:
                        with video_frame_lock:
                            if latest_video_frame is not None:
                                reid_frame = latest_video_frame.copy()
                    else:
                        try:
                            source = camera_manager.get_frame()
                            if source is not None:
                                reid_frame = source.rgb
                        except Exception:
                            pass
                
                if new_tracks and reid_frame is not None:
                    entity_ids = reid_handler.process_new_tracks(reid_frame, new_tracks, active_ids)
                
                if lost_tracks:
                    reid_handler.process_lost_tracks(lost_tracks, prev_smoothed_states, tracked_objects)
                
                ghost_targets = reid_handler.get_ghost_targets()
                reid_handler.cleanup()
                reid_handler.prune()  # GC: evict stale gallery entries every PRUNE_INTERVAL
            
            prev_track_ids = active_ids.copy()
            prev_track_classes = {t.track_id: t.class_name for t in tracked_objects}
            prev_smoothed_states = dict(smoothed_states)
            
            for t in tracked_objects:
                if reid_handler:
                    eid = reid_handler.get_entity_id(t.track_id)
                    if eid:
                        entity_ids[t.track_id] = eid

            kalman_manager.cleanup(active_ids)

            # Sum total_tracks_created across all per-camera trackers
            total_created = sum(ct.total_tracks_created for ct in cam_trackers.values()) if cam_trackers else tracker.total_tracks_created

            obj_analytics, scene_analytics = analytics_engine.update(
                tracked_objects, smoothed_states, frame_count,
                total_created, tracking_fps,
            )
            
            # Build track_id → source_cam map for multi-camera tagging
            track_cam_map = {t.track_id: getattr(t, 'source_cam', 'cam0') for t in tracked_objects}
            
            for obj in obj_analytics:
                if obj.track_id in entity_ids:
                    obj.entity_id = entity_ids[obj.track_id]
                obj.source_cam = track_cam_map.get(obj.track_id, "cam0")

            t = time.time()

            with camera_yaw_lock:
                current_yaw = camera_yaw

            # ── Telemetry: real sensor data or honest static values ──
            # Mock/Level 1: no IMU → report stationary. Level 2: derive from ARKit pose.
            #
            # ACCELEROMETER: stationary device reads (0, 9.81, 0) — pure gravity.
            # Real IMU integration would require a physical sensor; we don't fake motion.
            #
            # GYROSCOPE: derive angular rates from camera_yaw delta (Level 2 only).
            #
            # DEVICE POSE: real from pose_provider (Level 2) or fixed at camera height.
            #
            # GPS: static placeholder — no GPS hardware connected.

            # Gyroscope: compute yaw rate from inter-frame yaw delta
            if not hasattr(run_tracking_thread, '_prev_yaw'):
                run_tracking_thread._prev_yaw = current_yaw
                run_tracking_thread._prev_yaw_time = t
            yaw_dt = t - run_tracking_thread._prev_yaw_time
            yaw_rate = (current_yaw - run_tracking_thread._prev_yaw) / yaw_dt if yaw_dt > 0.001 else 0.0
            run_tracking_thread._prev_yaw = current_yaw
            run_tracking_thread._prev_yaw_time = t

            # Device pose: real from pose_provider (Level 2) or fixed origin
            if pose_provider is not None and hasattr(pose_provider, 'pose_matrix'):
                pm = pose_provider.pose_matrix
                dev_x = round(float(pm[0, 3]), 4)
                dev_y = round(float(pm[1, 3]), 4)
                dev_z = round(float(pm[2, 3]), 4)
            else:
                dev_x, dev_y, dev_z = 0.0, round(config.CAMERA_HEIGHT, 4), 0.0

            telemetry = {
                "accelerometer": {
                    "x": 0.0,
                    "y": 9.81,
                    "z": 0.0,
                },
                "gyroscope": {
                    "pitch": 0.0,
                    "roll": 0.0,
                    "yaw": round(yaw_rate, 4),
                },
                "device_pose": {
                    "x": dev_x,
                    "y": dev_y,
                    "z": dev_z,
                },
                "gps": {
                    "lat": 34.0522,
                    "lon": -118.2437,
                    "alt": 71.0,
                },
                "update_rate": round(tracking_fps, 1),
            }

            payload = {
                "timestamp": time.time(),
                "creation_ts": time.time(),
                "frame": frame_count,
                "system": {
                    "level": current_source["level"],
                    "depth_source": current_source["depth_source"],
                    "source_name": current_source.get("source_name", ""),
                    "fps": round(tracking_fps, 1),
                    "detection_fps": round(detection_fps, 1),
                    "camera_yaw": round(current_yaw, 4),
                },
                "scene": scene_analytics.to_dict(),
                "objects": [a.to_dict() for a in obj_analytics],
                "ghost_targets": ghost_targets, 
                "hud": hud_engine.data.to_dict() if hud_engine and hud_enabled else None,
                "telemetry": telemetry,
            }

            with payload_lock:
                latest_payload = payload

            trk_count += 1
            now = time.time()
            if now - trk_fps_time >= 1.0:
                tracking_fps = trk_count / (now - trk_fps_time)
                trk_count = 0
                trk_fps_time = now

            elapsed = time.time() - loop_start
            sleep_time = target_interval - elapsed
            if sleep_time > 0:
                time.sleep(sleep_time)

        # CRITICAL FIX: Prevent silent thread death
        except Exception as e:
            import traceback
            print(f"[Tracking] Fatal Error: {e}")
            traceback.print_exc()
            time.sleep(0.5)

# ── FastAPI Lifecycle ───────────────────────────────────
@asynccontextmanager
async def lifespan(app: FastAPI):
    global pipeline_running, yolo_in_queue, yolo_process
    init_pipeline()
    pipeline_running = True

    det_thread = threading.Thread(target=run_detection_thread, daemon=True, name="detection")
    trk_thread = threading.Thread(target=run_tracking_thread, daemon=True, name="tracking")
    det_thread.start()
    trk_thread.start()

    broadcast_task = asyncio.create_task(ws_broadcaster())
    yield
    pipeline_running = False
    broadcast_task.cancel()
    
    if camera_manager: 
        camera_manager.stop()
        
    # Safely shutdown the Multiprocessing YOLO Worker
    if config.USE_MULTIPROCESSING and not USE_MOCK and yolo_in_queue:
        try:
            yolo_in_queue.put(None)
        except Exception:
            pass
        if yolo_process:
            yolo_process.join(timeout=2)

    # Clean up any ephemeral replay video on shutdown
    with mock_video_lock:
        if active_mock_video_path:
            _cleanup_replay_file(active_mock_video_path)
            
    print("[Vellum] Shutdown complete")

app = FastAPI(title="Vellum", version="0.4.0", lifespan=lifespan)
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_credentials=True,
                   allow_methods=["*"], allow_headers=["*"])

@app.get("/")
async def root():
    return {"status": "ok", "name": "Vellum", "version": "0.4.0", "ws": "/ws"}

async def ws_broadcaster():
    last_frame = -1
    while True:
        try:
            async with ws_clients_lock:
                clients = list(ws_clients)
            if clients:
                with payload_lock:
                    payload = latest_payload.copy() if latest_payload else None
                if payload and payload.get("frame", -1) != last_frame:
                    last_frame = payload.get("frame", -1)
                    data = msgpack.packb(payload, use_bin_type=True)
                    for ws in clients:
                        try: await ws.send_bytes(data)
                        except: pass
        except asyncio.CancelledError: break
        except Exception: pass
        await asyncio.sleep(1.0 / config.WS_BROADCAST_RATE)

@app.websocket("/ws")
async def websocket_endpoint(ws: WebSocket):
    await ws.accept()
    async with ws_clients_lock: ws_clients.add(ws)
    try:
        while True: await ws.receive()
    except: pass
    finally:
        async with ws_clients_lock: ws_clients.discard(ws)

# Routes
@app.post("/api/target")
async def set_target(target: dict = Body(...)):
    global target_class
    t = target.get("target", "").strip()
    target_class = t if t else None
    return {"status": "ok", "target": target_class}

@app.post("/api/hud")
async def toggle_hud(data: dict = Body(...)):
    global hud_enabled
    hud_enabled = data.get("enabled", False)
    return {"status": "ok", "hud": hud_enabled}

@app.post("/api/webcam/index")
async def change_cam_index(data: dict = Body(...)):
    """Switch to a different webcam index"""
    idx = data.get("index", 0)
    success = False
    if camera_manager:
        success = camera_manager.change_webcam(idx)
    return {"status": "ok" if success else "error", "index": idx}

@app.post("/api/db/wipe")
async def wipe_database():
    """Full state reset: Re-ID gallery, trackers, Kalman, analytics, mock sim.
    
    Thread-safe: acquires purge_lock to prevent tracking thread corruption.
    Frontend should reset local state on 200 OK.
    """
    purged = []

    # CRITICAL: Acquire purge lock so tracking thread yields
    with purge_lock:
        # 1. Re-ID gallery + entity manager (already has internal lock)
        if reid_handler:
            with reid_handler._manager._lock:
                reid_handler._manager._gallery.clear()
                reid_handler._manager._track_to_entity.clear()
                reid_handler._manager.save_gallery()
            purged.append("reid")

        # 2. Persistent gallery file (graceful file handling)
        import os
        try:
            if os.path.exists("entity_gallery.json"):
                os.remove("entity_gallery.json")
                purged.append("gallery_file")
        except OSError as e:
            print(f"[Purge] Warning: could not delete gallery file: {e}")

        # 3. Per-camera trackers (reset ID counters + track state)
        # dict.clear() is atomic in CPython, safe without explicit lock
        for cid, ct in cam_trackers.items():
            ct._tracks.clear()
            ct._next_id = ct._id_offset + 1
            purged.append(f"tracker_{cid}")

        # 4. Kalman filters (atomic dict operations)
        if kalman_manager:
            kalman_manager._filters.clear()
            kalman_manager._frames_without_measurement.clear()
            kalman_manager._hibernated_states.clear()
            purged.append("kalman")

        # 5. Analytics engine history (atomic dict operations)
        if analytics_engine:
            analytics_engine._first_positions.clear()
            analytics_engine._first_seen.clear()
            analytics_engine._prev_speeds.clear()
            analytics_engine._zone_entry_times.clear()
            analytics_engine._last_headings.clear()
            purged.append("analytics")

        # 6. Shared caches (with locks)
        with velocity_cache_lock:
            kalman_velocity_cache.clear()
        with track_labels_lock:
            latest_track_labels.clear()
        purged.append("caches")

        # 7. Mock sim departed / returned state
        if USE_MOCK or camera_manager is None:
            mock_sim.departed.clear()
            mock_sim._returned_ids.clear()
            mock_sim._class_colors.clear()
            purged.append("mock_sim")

    print(f"[Vellum] FULL PURGE: {', '.join(purged)}")
    return {"status": "purged", "cleared": purged}

@app.get("/api/db/view")
async def view_database():
    """View the current contents of the entity gallery"""
    import os, json
    if os.path.exists("entity_gallery.json"):
        with open("entity_gallery.json", "r") as f:
            return json.load(f)
    return {"status": "empty"}

@app.get("/api/stress-log")
async def get_stress_log():
    """Return structured JSON log of all stress-test events (mock mode only)."""
    if mock_sim is not None:
        return {"tests": mock_sim.get_stress_log()}
    return {"tests": [], "error": "not in mock mode"}

@app.get("/api/stress/commands")
async def get_stress_commands():
    """Return the list of available stress-test commands."""
    if mock_sim is not None:
        return {"commands": mock_sim.STRESS_COMMANDS}
    return {"commands": {}, "error": "not in mock mode"}

@app.post("/api/stress")
async def trigger_stress_test(data: dict = Body(...)):
    """Manually trigger a stress test: {\"command\": \"crossover\"}.
    For swarm: {\"command\": \"swarm\", \"count\": 50, \"duration\": 15}"""
    if mock_sim is None:
        return {"status": "error", "message": "not in mock mode"}
    cmd = data.get("command", "").strip()
    if not cmd:
        return {"status": "error", "message": "missing 'command' field"}
    params = {k: v for k, v in data.items() if k != "command"}
    return mock_sim.trigger_test(cmd, params or None)

@app.post("/api/train_custom")
async def train_custom_object(data: dict = Body(...)):
    """
    API Endpoint to manage custom object training.
    
    Actions:
        - "create": Create new training job and start collecting samples
        - "capture": Capture a training sample from current frame
        - "start": Start training (auto-starts when samples collected)
        - "status": Get current job status
        - "list": List all training jobs
    """
    from custom_trainer import get_trainer
    
    action = data.get("action", "status")
    trainer = get_trainer()
    
    if action == "create":
        class_name = data.get("class_name", "custom_object")
        samples_required = data.get("samples_required", 50)
        job = trainer.create_job(class_name, samples_required)
        return {"status": "ok", "job_id": job.job_id, "action": "collecting"}
    
    elif action == "capture":
        # Get current frame and bbox from request
        bbox = data.get("bbox")  # [x1, y1, x2, y2]
        job_id = data.get("job_id")
        
        if not bbox:
            return {"status": "error", "message": "bbox required for capture"}
        
        # CRITICAL: Use clean frame (before cv2 drawing) for training samples
        # Using latest_video_frame would bake neon bounding boxes into training data
        with clean_frame_lock:
            if latest_clean_frame is None:
                return {"status": "error", "message": "No video frame available"}
            frame = latest_clean_frame.copy()
        
        result = trainer.capture_sample(frame, tuple(bbox), job_id)
        return result
    
    elif action == "start":
        job_id = data.get("job_id")
        result = trainer.start_training(job_id)
        return result
    
    elif action == "status":
        job_id = data.get("job_id")
        return trainer.get_progress(job_id)
    
    elif action == "list":
        return {"jobs": trainer.list_jobs()}
    
    else:
        return {"status": "error", "message": f"Unknown action: {action}"}

@app.get("/api/video/webcam")
async def video_webcam():
    return StreamingResponse(mjpeg_generator("webcam"), media_type="multipart/x-mixed-replace; boundary=frame")

@app.get("/api/video/phone")
async def video_phone():
    return StreamingResponse(mjpeg_generator("phone"), media_type="multipart/x-mixed-replace; boundary=frame")

@app.post("/api/video/upload_mock")
async def upload_mock_video(file: UploadFile = File(...)):
    """Upload a test video for HIL replay. Mock mode only.
    
    Saves to OS temp dir (ephemeral) and signals the detection thread
    to switch from SmartMockSimulation to real YOLO + MiDaS on the video frames.
    Auto-cleans previous replay file if one exists.
    """
    global active_mock_video_path

    if not USE_MOCK and camera_manager is not None:
        return {"status": "error", "message": "Video replay only available in mock mode"}

    # Validate file type (loose check — cv2 will do the real validation)
    if file.content_type and not file.content_type.startswith("video/"):
        return {"status": "error", "message": f"Expected video/*, got {file.content_type}"}

    # Clean up previous replay file if any
    with mock_video_lock:
        if active_mock_video_path:
            _cleanup_replay_file(active_mock_video_path)
            active_mock_video_path = None

    # Write to OS temp dir (NOT project directory)
    suffix = os.path.splitext(file.filename or "replay.mp4")[1] or ".mp4"
    try:
        tmp = tempfile.NamedTemporaryFile(delete=False, suffix=suffix, prefix="vellum_replay_")
        content = await file.read()
        tmp.write(content)
        tmp.close()
        temp_path = tmp.name
    except Exception as e:
        return {"status": "error", "message": f"Failed to write temp file: {e}"}

    # Verify cv2 can actually open it
    test_cap = cv2.VideoCapture(temp_path)
    if not test_cap.isOpened():
        test_cap.release()
        _cleanup_replay_file(temp_path)
        return {"status": "error", "message": "cv2 cannot decode this video file"}
    frame_count = int(test_cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = test_cap.get(cv2.CAP_PROP_FPS)
    w = int(test_cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(test_cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    test_cap.release()

    with mock_video_lock:
        active_mock_video_path = temp_path

    size_mb = len(content) / (1024 * 1024)
    print(f"[Replay] Uploaded: {file.filename} ({size_mb:.1f} MB, {w}x{h}, {fps:.0f}fps, {frame_count} frames)")
    return {
        "status": "ok",
        "filename": file.filename,
        "size_mb": round(size_mb, 2),
        "resolution": f"{w}x{h}",
        "fps": round(fps, 1),
        "frames": frame_count,
    }

@app.post("/api/video/stop_replay")
async def stop_replay():
    """Stop video replay and revert to mock simulation."""
    global active_mock_video_path
    with mock_video_lock:
        path = active_mock_video_path
        active_mock_video_path = None
    # Release capture if open
    if hasattr(run_detection_thread, '_replay_cap') and run_detection_thread._replay_cap is not None:
        run_detection_thread._replay_cap.release()
        run_detection_thread._replay_cap = None
    if path:
        _cleanup_replay_file(path)
    return {"status": "ok", "message": "Replay stopped, reverted to mock simulation"}

async def mjpeg_generator(source: str):
    while True:
        with video_lock:
            jpeg = latest_webcam_jpeg if source == "webcam" else latest_phone_jpeg
        if jpeg:
            yield (b"--frame\r\n" b"Content-Type: image/jpeg\r\n\r\n" + jpeg + b"\r\n")
        await asyncio.sleep(1.0 / 15)

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host=config.HOST, port=config.PORT, reload=False, log_level="error")
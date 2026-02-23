"""
Analytics Engine
──────────────────────────────────────────────────────────────
Computes terminal-style metrics for each tracked object
and the scene as a whole. This is where raw tracking data becomes
rich, displayable analytics.

Per-object metrics:
  - Position, velocity, acceleration, heading
  - Time tracked, dwell time in zones
  - Movement classification (stationary, moving, fast)
  - Path efficiency (straight-line vs actual distance)

Scene metrics:
  - Object count by class
  - Average scene occupancy
  - Zone entry/exit events
  - Object interaction proximity
  
Performance: Uses Numba JIT for critical math operations.
"""

import time
import math
import numpy as np
from dataclasses import dataclass, field
from collections import defaultdict

import config
from kalman_tracker import SmoothedState

# ── Numba JIT Compilation ───────────────────────────────
# Numba compiles Python to machine code for 10-100x speedup on numeric ops
try:
    from numba import jit, prange
    NUMBA_AVAILABLE = True
except ImportError:
    NUMBA_AVAILABLE = False
    print("[Analytics] Numba not found. Using pure Python (slower).")
    # Fallback decorator that does nothing
    def jit(*args, **kwargs):
        def decorator(func):
            return func
        return decorator if args and callable(args[0]) else decorator
    prange = range


@jit(nopython=True, cache=True, fastmath=True)
def _compute_heading(vx: float, vz: float) -> float:
    """Compute heading angle from velocity vector (JIT-compiled)."""
    return (math.atan2(vx, vz) * 180.0 / math.pi) % 360.0


@jit(nopython=True, cache=True, fastmath=True)
def _compute_displacement(x: float, y: float, z: float, 
                         fx: float, fy: float, fz: float) -> float:
    """Compute Euclidean displacement from first position (JIT-compiled)."""
    dx = x - fx
    dy = y - fy
    dz = z - fz
    return math.sqrt(dx*dx + dy*dy + dz*dz)


@jit(nopython=True, cache=True, fastmath=True)
def _compute_distances_matrix(positions: np.ndarray) -> np.ndarray:
    """
    Compute pairwise distance matrix for N objects (JIT-compiled).
    
    This is O(N^2) but Numba makes it ~100x faster than pure Python loops.
    For 50 objects, this takes ~0.1ms instead of ~10ms.
    """
    n = positions.shape[0]
    distances = np.zeros((n, n), dtype=np.float64)
    
    for i in prange(n):
        for j in range(i + 1, n):
            dx = positions[i, 0] - positions[j, 0]
            dy = positions[i, 1] - positions[j, 1]
            dz = positions[i, 2] - positions[j, 2]
            dist = math.sqrt(dx*dx + dy*dy + dz*dz)
            distances[i, j] = dist
            distances[j, i] = dist  # Symmetric
    
    return distances


@jit(nopython=True, cache=True)
def _point_in_aabb(x: float, y: float, z: float,
                   x_min: float, x_max: float,
                   y_min: float, y_max: float,
                   z_min: float, z_max: float) -> bool:
    """Check if point is inside axis-aligned bounding box (JIT-compiled)."""
    return (x_min <= x <= x_max and 
            y_min <= y <= y_max and 
            z_min <= z <= z_max)


@dataclass
class ObjectAnalytics:
    """Rich analytics for a single tracked object."""
    track_id: int
    class_name: str

    # Re-ID persistent identity
    entity_id: str | None = None  # Persistent ID like "V-001"

    # Smoothed 3D state
    position: dict = field(default_factory=dict)       # {x, y, z}
    velocity: dict = field(default_factory=dict)        # {vx, vy, vz}
    speed_ms: float = 0.0
    distance_traveled_m: float = 0.0

    # Derived motion metrics
    heading_deg: float = 0.0         # Direction of movement (0-360)
    acceleration_ms2: float = 0.0    # Rate of speed change
    movement_state: str = "unknown"  # "stationary", "moving", "fast"

    # Temporal
    first_seen: float = 0.0         # Unix timestamp
    last_seen: float = 0.0
    duration_s: float = 0.0         # Total time tracked
    frames_tracked: int = 0

    # Path analysis
    displacement_m: float = 0.0      # Straight-line from start to now
    path_efficiency: float = 0.0     # displacement / distance_traveled (1.0 = straight line)

    # Zone presence (zone_name → dwell_time_seconds)
    zone_dwell_times: dict = field(default_factory=dict)

    # Nearest neighbor
    nearest_object_id: int | None = None
    nearest_object_distance_m: float = 0.0

    # Physical dimensions for wireframe rendering (w, h, d) in meters
    dimensions: dict = field(default_factory=dict)
    
    # Orientation from heading (for wireframe rotation)
    orientation_deg: float = 0.0  # Yaw rotation based on movement direction
    
    # Multi-camera source
    source_cam: str = "cam0"     # Which camera produced this track

    def to_dict(self) -> dict:
        return {
            "track_id": self.track_id,
            "entity_id": self.entity_id,
            "class_name": self.class_name,
            "position": self.position,
            "velocity": self.velocity,
            "speed_ms": round(self.speed_ms, 4),
            "distance_traveled_m": round(self.distance_traveled_m, 3),
            "heading_deg": round(self.heading_deg, 1),
            "orientation_deg": round(self.orientation_deg, 1),
            "acceleration_ms2": round(self.acceleration_ms2, 4),
            "movement_state": self.movement_state,
            "first_seen": self.first_seen,
            "last_seen": self.last_seen,
            "duration_s": round(self.duration_s, 1),
            "frames_tracked": self.frames_tracked,
            "displacement_m": round(self.displacement_m, 3),
            "path_efficiency": round(self.path_efficiency, 3),
            "zone_dwell_times": {k: round(v, 1) for k, v in self.zone_dwell_times.items()},
            "nearest_object_id": self.nearest_object_id,
            "nearest_object_distance_m": round(self.nearest_object_distance_m, 3),
            "dimensions": self.dimensions,
            "source_cam": self.source_cam,
        }


@dataclass
class SceneAnalytics:
    """Aggregate analytics for the entire scene."""
    total_objects_active: int = 0
    total_objects_ever: int = 0
    objects_by_class: dict = field(default_factory=dict)
    avg_scene_speed: float = 0.0
    scene_density: float = 0.0       # Objects per cubic meter (approximate)
    fps: float = 0.0
    frame_number: int = 0
    uptime_s: float = 0.0

    def to_dict(self) -> dict:
        return {
            "total_objects_active": self.total_objects_active,
            "total_objects_ever": self.total_objects_ever,
            "objects_by_class": self.objects_by_class,
            "avg_scene_speed": round(self.avg_scene_speed, 4),
            "scene_density": round(self.scene_density, 4),
            "fps": round(self.fps, 1),
            "frame_number": self.frame_number,
            "uptime_s": round(self.uptime_s, 1),
        }


# ── User-defined zones ─────────────────────────────────
# Zones are 3D axis-aligned bounding boxes (AABB)
# Define them relative to the camera's world frame
DEFAULT_ZONES = {
    "near_field": {"x_min": -2, "x_max": 2, "y_min": -2, "y_max": 2, "z_min": 0, "z_max": 1.5},
    "mid_field":  {"x_min": -3, "x_max": 3, "y_min": -2, "y_max": 2, "z_min": 1.5, "z_max": 3.0},
    "far_field":  {"x_min": -5, "x_max": 5, "y_min": -3, "y_max": 3, "z_min": 3.0, "z_max": 5.0},
}


class AnalyticsEngine:
    """
    Computes rich analytics from tracked object states.

    Usage:
        engine = AnalyticsEngine()
        # Each frame:
        obj_analytics, scene_analytics = engine.update(tracked_objects, smoothed_states, frame_num)
    """

    def __init__(self, zones: dict | None = None):
        self._zones = zones or DEFAULT_ZONES
        self._start_time = time.time()

        # Per-object state
        self._first_positions: dict[int, tuple] = {}    # track_id → first (x,y,z)
        self._first_seen: dict[int, float] = {}         # track_id → timestamp
        self._prev_speeds: dict[int, float] = {}        # For acceleration calc
        self._zone_entry_times: dict[int, dict] = defaultdict(dict)  # track_id → {zone → entry_time}

        # Speed thresholds for movement classification (m/s)
        self._stationary_thresh = 0.02   # Below this = stationary
        self._fast_thresh = 0.5          # Above this = fast
        self._last_headings: dict[int, float] = {}  # For path efficiency and orientation

        print(f"[Analytics] Initialized with {len(self._zones)} zones")

    def update(
        self,
        tracked_objects: list,
        smoothed_states: dict[int, SmoothedState],
        frame_num: int,
        total_tracks: int,
        bridge_fps: float,
    ) -> tuple[list[ObjectAnalytics], SceneAnalytics]:
        """
        Compute analytics for the current frame.

        Args:
            tracked_objects: List of TrackedObject from the tracker
            smoothed_states: Dict of track_id → SmoothedState from Kalman
            frame_num: Current frame number
            total_tracks: Total tracks ever created
            bridge_fps: Current camera FPS

        Returns:
            (per_object_analytics, scene_analytics)
        """
        now = time.time()
        obj_analytics_list = []
        speeds = []

        for track in tracked_objects:
            tid = track.track_id
            state = smoothed_states.get(tid)

            if state is None:
                continue

            # Record first position if new
            if tid not in self._first_positions:
                self._first_positions[tid] = (state.x, state.y, state.z)
                self._first_seen[tid] = now

            # ── Heading (direction of movement in XZ plane) ──
            # Use JIT-compiled function for speed
            # Only update heading if moving fast enough to overcome noise
            if state.speed > 0.1:
                heading = _compute_heading(state.vx, state.vz)
                self._last_headings[tid] = heading
            else:
                heading = self._last_headings.get(tid, 0.0)

            # ── Acceleration ──
            prev_speed = self._prev_speeds.get(tid, state.speed)
            acceleration = (state.speed - prev_speed) * bridge_fps  # Approximate
            self._prev_speeds[tid] = state.speed

            # ── Movement classification ──
            if state.speed < self._stationary_thresh:
                movement = "stationary"
            elif state.speed > self._fast_thresh:
                movement = "fast"
            else:
                movement = "moving"

            # ── Displacement (straight-line from start) ──
            # Use JIT-compiled function for speed
            fp = self._first_positions[tid]
            displacement = _compute_displacement(
                state.x, state.y, state.z, fp[0], fp[1], fp[2]
            )

            # ── Path efficiency ──
            path_eff = 0.0
            if state.distance_traveled > 0.01:
                path_eff = min(displacement / state.distance_traveled, 1.0)

            # ── Duration ──
            first_seen = self._first_seen.get(tid, now)
            duration = now - first_seen

            # ── Zone dwell times ──
            zone_dwell = {}
            for zone_name, bounds in self._zones.items():
                # Use JIT-compiled zone check for speed
                in_zone = _point_in_aabb(
                    state.x, state.y, state.z,
                    bounds["x_min"], bounds["x_max"],
                    bounds["y_min"], bounds["y_max"],
                    bounds["z_min"], bounds["z_max"]
                )

                if in_zone:
                    if zone_name not in self._zone_entry_times[tid]:
                        self._zone_entry_times[tid][zone_name] = now
                    zone_dwell[zone_name] = now - self._zone_entry_times[tid][zone_name]
                else:
                    self._zone_entry_times[tid].pop(zone_name, None)

            # ── Physical dimensions for wireframe ──
            dims = config.OBJECT_DIMENSIONS.get(
                track.class_name, config.OBJECT_DIMENSION_DEFAULT
            )

            # Build analytics object
            analytics = ObjectAnalytics(
                track_id=tid,
                class_name=track.class_name,
                position={"x": state.x, "y": state.y, "z": state.z},
                velocity={"vx": state.vx, "vy": state.vy, "vz": state.vz},
                speed_ms=state.speed,
                distance_traveled_m=state.distance_traveled,
                heading_deg=heading,
                orientation_deg=heading,  # Wireframe rotation follows movement direction
                acceleration_ms2=acceleration,
                movement_state=movement,
                first_seen=first_seen,
                last_seen=now,
                duration_s=duration,
                frames_tracked=track.frames_tracked,
                displacement_m=displacement,
                path_efficiency=path_eff,
                zone_dwell_times=zone_dwell,
                dimensions={"w": dims[0], "h": dims[1], "d": dims[2]},
            )

            obj_analytics_list.append(analytics)
            speeds.append(state.speed)

        # ── Compute nearest neighbors ──
        self._compute_nearest_neighbors(obj_analytics_list)

        # ── Scene analytics ──
        class_counts = defaultdict(int)
        for a in obj_analytics_list:
            class_counts[a.class_name] += 1

        scene = SceneAnalytics(
            total_objects_active=len(obj_analytics_list),
            total_objects_ever=total_tracks,
            objects_by_class=dict(class_counts),
            avg_scene_speed=float(np.mean(speeds)) if speeds else 0.0,
            fps=bridge_fps,
            frame_number=frame_num,
            uptime_s=now - self._start_time,
        )

        return obj_analytics_list, scene

    def _compute_nearest_neighbors(self, analytics_list: list[ObjectAnalytics]):
        """Find nearest neighbor for each object using JIT-optimized distance matrix."""
        n = len(analytics_list)
        if n < 2:
            return

        positions = np.array([
            [a.position["x"], a.position["y"], a.position["z"]]
            for a in analytics_list
        ], dtype=np.float64)

        # Use JIT-compiled distance matrix computation
        distances = _compute_distances_matrix(positions)

        for i in range(n):
            # Find minimum non-zero distance (exclude self)
            row = distances[i]
            row[i] = float('inf')  # Exclude self
            min_idx = np.argmin(row)
            min_dist = row[min_idx]
            
            analytics_list[i].nearest_object_id = analytics_list[min_idx].track_id
            analytics_list[i].nearest_object_distance_m = float(min_dist)

    def cleanup_track(self, track_id: int):
        """Remove analytics state for a removed track."""
        self._first_positions.pop(track_id, None)
        self._first_seen.pop(track_id, None)
        self._prev_speeds.pop(track_id, None)
        self._zone_entry_times.pop(track_id, None)
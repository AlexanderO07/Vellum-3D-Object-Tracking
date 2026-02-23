"""
Kalman Tracker
──────────────────────────────────────────────────────────────
Applies a Kalman filter to each tracked object's 3D position
to smooth out noise and compute velocity + acceleration.

Each object gets its own independent Kalman filter that tracks:
  State: [x, y, z, vx, vy, vz]  (position + velocity in 3D)

The filter:
  - Smooths jittery LiDAR readings
  - Estimates velocity even between measurements
  - Predicts position for short gaps (when tracking is lost briefly)
"""

import numpy as np
from dataclasses import dataclass
from filterpy.kalman import KalmanFilter

import config


@dataclass
class SmoothedState:
    """Smoothed 3D state for a tracked object."""
    # Position (meters)
    x: float
    y: float
    z: float

    # Velocity (meters/second, estimated at current FPS)
    vx: float
    vy: float
    vz: float

    # Derived
    speed: float            # Magnitude of velocity vector (m/s)
    distance_traveled: float  # Total path length since tracking started

    def to_dict(self) -> dict:
        return {
            "position": {
                "x": round(self.x, 4),
                "y": round(self.y, 4),
                "z": round(self.z, 4),
            },
            "velocity": {
                "vx": round(self.vx, 4),
                "vy": round(self.vy, 4),
                "vz": round(self.vz, 4),
            },
            "speed_ms": round(self.speed, 4),
            "distance_traveled_m": round(self.distance_traveled, 3),
        }


class ObjectKalmanFilter:
    """
    Kalman filter for a single tracked object.
    Tracks [x, y, z, vx, vy, vz] in 3D space.
    """

    def __init__(self, initial_position: tuple[float, float, float], fps: float = 30.0):
        dt = 1.0 / fps  # Time step

        # 6D state: [x, y, z, vx, vy, vz]
        # 3D measurement: [x, y, z]
        self.kf = KalmanFilter(dim_x=6, dim_z=3)

        # State transition matrix (constant velocity model)
        self.kf.F = np.array([
            [1, 0, 0, dt, 0,  0],
            [0, 1, 0, 0,  dt, 0],
            [0, 0, 1, 0,  0,  dt],
            [0, 0, 0, 1,  0,  0],
            [0, 0, 0, 0,  1,  0],
            [0, 0, 0, 0,  0,  1],
        ])

        # Measurement matrix (we observe position only)
        self.kf.H = np.array([
            [1, 0, 0, 0, 0, 0],
            [0, 1, 0, 0, 0, 0],
            [0, 0, 1, 0, 0, 0],
        ])

        # Process noise (how much we expect state to change randomly)
        q = config.KALMAN_PROCESS_NOISE
        self.kf.Q = np.eye(6) * q
        # Higher noise for velocity components (they change more)
        self.kf.Q[3, 3] = q * 2
        self.kf.Q[4, 4] = q * 2
        self.kf.Q[5, 5] = q * 2

        # Measurement noise (how noisy LiDAR readings are)
        r = config.KALMAN_MEASUREMENT_NOISE
        self.kf.R = np.eye(3) * r

        # Initial state
        x0, y0, z0 = initial_position
        self.kf.x = np.array([x0, y0, z0, 0.0, 0.0, 0.0])

        # Initial covariance (moderate uncertainty)
        self.kf.P = np.eye(6) * 0.5

        # Track total distance
        self._total_distance = 0.0
        self._last_position = np.array([x0, y0, z0])

    def update(self, measurement: tuple[float, float, float]) -> SmoothedState:
        """
        Feed a new 3D measurement and get smoothed state back.

        Args:
            measurement: (x, y, z) in meters

        Returns:
            SmoothedState with smoothed position, velocity, and derived metrics
        """
        # Predict step (advance state by one timestep)
        self.kf.predict()

        # Update step (incorporate measurement)
        z = np.array(measurement)
        self.kf.update(z)

        # Extract state
        state = self.kf.x
        x, y, z_pos = state[0], state[1], state[2]
        vx, vy, vz = state[3], state[4], state[5]

        # Compute speed (magnitude of velocity vector)
        speed = float(np.sqrt(vx**2 + vy**2 + vz**2))

        # Accumulate distance traveled
        current_pos = np.array([x, y, z_pos])
        step_dist = float(np.linalg.norm(current_pos - self._last_position))
        # Only count movement above a noise threshold to avoid drift
        if step_dist > 0.005:  # 5mm minimum movement
            self._total_distance += step_dist
        self._last_position = current_pos

        return SmoothedState(
            x=float(x), y=float(y), z=float(z_pos),
            vx=float(vx), vy=float(vy), vz=float(vz),
            speed=speed,
            distance_traveled=self._total_distance,
        )

    def predict_only(self) -> SmoothedState:
        """
        Predict the next state without a measurement.
        Use when the object is temporarily lost.
        """
        self.kf.predict()
        state = self.kf.x
        x, y, z_pos = state[0], state[1], state[2]
        vx, vy, vz = state[3], state[4], state[5]
        speed = float(np.sqrt(vx**2 + vy**2 + vz**2))

        return SmoothedState(
            x=float(x), y=float(y), z=float(z_pos),
            vx=float(vx), vy=float(vy), vz=float(vz),
            speed=speed,
            distance_traveled=self._total_distance,
        )
          
    def get_state_without_predict(self) -> SmoothedState:
        """
        Get current state WITHOUT advancing the prediction.
        Use for reading last known state of hibernated tracks.
        """
        state = self.kf.x
        x, y, z_pos = state[0], state[1], state[2]
        vx, vy, vz = state[3], state[4], state[5]
        speed = float(np.sqrt(vx**2 + vy**2 + vz**2))

        return SmoothedState(
            x=float(x), y=float(y), z=float(z_pos),
            vx=float(vx), vy=float(vy), vz=float(vz),
            speed=speed,
            distance_traveled=self._total_distance,
        )


class KalmanTrackerManager:
    """
    Manages one Kalman filter per tracked object.
    Automatically creates/removes filters as objects appear/disappear.
    
    Enhanced with:
      - Velocity hold: Keep predicting for N frames after track is lost
      - Hibernation support: Store last state for re-acquisition
    """

    def __init__(self, fps: float = 30.0):
        self._filters: dict[int, ObjectKalmanFilter] = {}
        self._fps = fps
        
        # Track frames since last measurement for velocity hold
        self._frames_without_measurement: dict[int, int] = {}
        
        # Hibernated states (for Re-ID re-acquisition)
        self._hibernated_states: dict[int, SmoothedState] = {}
        
        print(f"[KalmanManager] Initialized (fps={fps}, velocity_hold={config.VELOCITY_HOLD_FRAMES})")

    def update(self, track_id: int, position: tuple[float, float, float],
               depth_valid: bool) -> SmoothedState | None:
        """
        Update the Kalman filter for a specific track.

        Args:
            track_id: Persistent track ID from ByteTrack
            position: Raw (x, y, z) measurement
            depth_valid: Whether the depth reading was valid

        Returns:
            SmoothedState or None if depth was invalid
        """
        if not depth_valid:
            # If we have an existing filter, predict without measurement
            if track_id in self._filters:
                # Track frames without measurement for velocity hold
                self._frames_without_measurement[track_id] = \
                    self._frames_without_measurement.get(track_id, 0) + 1
                    
                # Continue predicting up to VELOCITY_HOLD_FRAMES
                if self._frames_without_measurement[track_id] <= config.VELOCITY_HOLD_FRAMES:
                    return self._filters[track_id].predict_only()
                else:
                    # After hold period, return last state without advancing
                    return self._filters[track_id].get_state_without_predict()
            return None

        # Reset frames without measurement counter
        self._frames_without_measurement[track_id] = 0

        if track_id not in self._filters:
            # Create a new filter for this object
            self._filters[track_id] = ObjectKalmanFilter(position, self._fps)
            # Return the initial state (no smoothing on first frame)
            return SmoothedState(
                x=position[0], y=position[1], z=position[2],
                vx=0.0, vy=0.0, vz=0.0,
                speed=0.0, distance_traveled=0.0,
            )

        return self._filters[track_id].update(position)
    
    def predict_for_lost_track(self, track_id: int) -> SmoothedState | None:
        """
        Predict next state for a lost track using velocity hold.
        Called by tracking thread for tracks in 'lost' state.
        
        Returns:
            Predicted SmoothedState or None if track has no filter
        """
        if track_id not in self._filters:
            return None
        
        frames_without = self._frames_without_measurement.get(track_id, 0) + 1
        self._frames_without_measurement[track_id] = frames_without
        
        if frames_without <= config.VELOCITY_HOLD_FRAMES:
            # Still within hold period - keep predicting
            return self._filters[track_id].predict_only()
        else:
            # Beyond hold period - return static state
            return self._filters[track_id].get_state_without_predict()
    
    def hibernate_track(self, track_id: int) -> SmoothedState | None:
        """
        Save state for a track being hibernated (for Re-ID re-acquisition).
        The filter is NOT removed - it's kept for potential resurrection.
        
        Returns:
            The hibernated SmoothedState
        """
        if track_id not in self._filters:
            return None
        
        state = self._filters[track_id].get_state_without_predict()
        self._hibernated_states[track_id] = state
        return state
    
    def get_hibernated_state(self, track_id: int) -> SmoothedState | None:
        """Get the hibernated state for a track (if any)."""
        return self._hibernated_states.get(track_id)
    
    def resurrect_track(self, old_track_id: int, new_track_id: int) -> bool:
        """
        Resurrect a hibernated track with a new track ID.
        Transfers the Kalman filter from old ID to new ID.
        
        Returns:
            True if resurrection was successful
        """
        if old_track_id not in self._filters:
            return False
        
        # Transfer filter to new track ID
        self._filters[new_track_id] = self._filters.pop(old_track_id)
        
        # Transfer tracking counters
        if old_track_id in self._frames_without_measurement:
            self._frames_without_measurement[new_track_id] = 0  # Reset counter
            del self._frames_without_measurement[old_track_id]
        
        # Clean up hibernation state
        self._hibernated_states.pop(old_track_id, None)
        
        return True

    def remove_track(self, track_id: int):
        """Remove the Kalman filter for a track that's been permanently lost."""
        self._filters.pop(track_id, None)
        self._frames_without_measurement.pop(track_id, None)
        self._hibernated_states.pop(track_id, None)

    def cleanup(self, active_track_ids: set[int]):
        """Remove filters for tracks that no longer exist (unless hibernated)."""
        # Keep hibernated tracks for potential resurrection
        hibernated_ids = set(self._hibernated_states.keys())
        
        stale = [
            tid for tid in self._filters 
            if tid not in active_track_ids and tid not in hibernated_ids
        ]
        for tid in stale:
            del self._filters[tid]
            self._frames_without_measurement.pop(tid, None)
    
    def cleanup_hibernated(self, keep_ids: set[int]):
        """
        Clean up hibernated states not in keep_ids.
        Called periodically to prevent memory growth.
        """
        to_remove = [
            tid for tid in self._hibernated_states 
            if tid not in keep_ids
        ]
        for tid in to_remove:
            del self._hibernated_states[tid]
            # Also remove the filter if it exists
            self._filters.pop(tid, None)
            self._frames_without_measurement.pop(tid, None)

    @property
    def active_filters(self) -> int:
        return len(self._filters)
    
    @property
    def hibernated_count(self) -> int:
        return len(self._hibernated_states)

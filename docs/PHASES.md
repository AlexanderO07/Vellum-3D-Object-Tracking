# Project Phases

## Phase 1-3: Foundation (Complete)

### What's built:
- **Record3D Bridge** (`record3d_bridge.py`) — Connects to iPhone LiDAR, provides RGB + depth frames
- **Mock Bridge** — Synthetic data mode for testing without an iPhone
- **YOLOv8 Detector** (`detector.py`) — Real-time object detection on RGB frames
- **Depth Mapper** (`depth_mapper.py`) — Projects 2D detections → 3D using LiDAR depth + camera intrinsics
- **ByteTrack Tracker** (`tracker.py`) — Persistent object IDs across frames
- **Kalman Filter** (`kalman_tracker.py`) — Smooths positions, estimates velocity/acceleration
- **Analytics Engine** (`analytics.py`) — Per-object + scene-level metrics
- **FastAPI Server** (`main.py`) — WebSocket broadcast of all data at 30 FPS

### How to test:
```bash
cd backend
pip install -r requirements.txt

# Without iPhone (mock mode):
python main.py --mock

# With iPhone + Record3D:
python main.py
```

Then open `http://localhost:8000` — you'll see live JSON streaming in the browser.

### WebSocket payload structure:
```json
{
  "timestamp": 1707500000.123,
  "frame": 142,
  "scene": {
    "total_objects_active": 3,
    "total_objects_ever": 5,
    "objects_by_class": {"person": 1, "cup": 1, "bottle": 1},
    "avg_scene_speed": 0.15,
    "fps": 29.8,
    "frame_number": 142,
    "uptime_s": 47.3
  },
  "objects": [
    {
      "track_id": 1,
      "class_name": "person",
      "position": {"x": 0.42, "y": -0.15, "z": 2.31},
      "velocity": {"vx": 0.05, "vy": 0.0, "vz": -0.02},
      "speed_ms": 0.054,
      "distance_traveled_m": 1.23,
      "heading_deg": 112.5,
      "acceleration_ms2": 0.001,
      "movement_state": "moving",
      "duration_s": 15.2,
      "frames_tracked": 456,
      "displacement_m": 0.89,
      "path_efficiency": 0.724,
      "zone_dwell_times": {"near_field": 8.3},
      "nearest_object_id": 2,
      "nearest_object_distance_m": 1.45
    }
  ],
  "detections_raw": 4
}
```

---

## 🔜 Phase 4: React + Three.js Dashboard

### What to build:
- 3D viewport (Three.js) showing:
  - Tracked objects as labeled spheres/nodes in 3D space
  - Velocity vectors as arrows
  - Trail/path lines showing movement history
  - Zone boundaries as semi-transparent boxes
  - Optional: LiDAR point cloud background
- Analytics panels (React + Recharts):
  - Object list with live stats (like Bloomberg ticker)
  - Speed/distance charts per object
  - Class breakdown pie chart
  - Zone dwell time bars
  - Scene summary header (FPS, uptime, object count)
- WebSocket connection to `ws://localhost:8000/ws`

### Suggested tech:
- Vite + React + TypeScript
- Three.js via `@react-three/fiber` + `@react-three/drei`
- Recharts for 2D charts
- Tailwind CSS for layout

---

## 🔜 Phase 5: Laptop Webcam Fusion

### What to build:
- Add laptop webcam as a second detection source
- Run YOLOv8 on both iPhone RGB and laptop webcam
- Cross-reference detections (same object seen by both cameras)
- Extend tracking coverage beyond iPhone's field of view

---

## 🔜 Phase 6: Advanced ML

### Ideas:
- **Trajectory prediction**: LSTM on position history → predict next 2-3 seconds
- **Activity classification**: Classify movement patterns (pacing, sitting, entering)
- **Re-identification**: Embedding network to recognize objects that leave and return
- **Custom YOLO training**: Fine-tune on your specific objects
- **AR overlay**: Send annotated frames back to phone for AR display

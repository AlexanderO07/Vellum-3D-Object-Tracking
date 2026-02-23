# Vellum

**Real-time 3D object tracking with graceful hardware degradation, world-space coordinate transforms, and binary telemetry with client-side dead reckoning.**

Works with just a laptop webcam. Automatically upgrades to iPhone LiDAR when available.

---

## Quick Start

### Windows (one-click)

```
mock.bat          # Launch in mock mode (no cameras needed)
live.bat          # Launch in live mode (webcam / LiDAR)
kill.bat          # Shut down all processes
```

### Manual Setup

**Backend**
```bash
cd backend
python -m venv venv
venv\Scripts\activate          # Mac/Linux: source venv/bin/activate
pip install -r requirements.txt

python main.py --mock          # Mock mode (no cameras)
python main.py                 # Live mode (auto-detects hardware)
```
Backend starts at `http://localhost:8000`

**Frontend**
```bash
cd frontend
npm install
npm run dev
```
Dashboard opens at `http://localhost:5173`

### Dashboard Access PIN (Optional)

By default, the dashboard loads immediately with no login screen. To enable a PIN-protected access portal, create `frontend/.env` and set:

```
VITE_ACCESS_PIN=1234
```

Replace `1234` with any PIN you want. Leave it empty or remove the variable to disable the portal. See `frontend/.env.example`.

### Upgrade to LiDAR (Optional)

1. Install [Record3D](https://record3d.app/) on your iPhone (~$5)
2. Record3D → Settings → USB Streaming → ON
3. Plug iPhone into laptop via USB
4. System auto-detects and upgrades to Level 2

---

## Architecture

```
┌─────────────────┐     ┌──────────────────┐
│      Webcam      │     │  iPhone LiDAR    │
│  (always active) │     │  (optional USB)  │
└────────┬────────┘     └────────┬─────────┘
         │                       │
         ▼                       ▼
┌─────────────────────────────────────────┐
│        Camera Manager                    │
│   Auto-detects → Level 0 / 1 / 2       │
│   Live upgrade/degrade                   │
└────────────────┬────────────────────────┘
                 │
    ┌────────────▼────────────┐
    │   YOLOv8 Detection      │
    │   (Multiprocessing)     │
    └────────────┬────────────┘
                 │
    ┌────────────▼────────────┐
    │   Depth Mapping          │
    │   LiDAR / MiDaS /       │
    │   Ground Plane Geometry  │
    └────────────┬────────────┘
                 │
    ┌────────────▼────────────┐
    │   World-Space Transform  │
    │   CameraPoseProvider     │
    └────────────┬────────────┘
                 │
    ┌────────────▼────────────┐
    │   ByteTrack Tracker      │
    │   Persistent IDs         │
    └────────────┬────────────┘
                 │
    ┌────────────▼────────────┐
    │   Kalman Filter          │
    │   Smooth + Velocity      │
    └────────────┬────────────┘
                 │
    ┌────────────▼────────────┐
    │   Re-ID (OSNet)          │
    │   EMA + Spatial Gate     │
    └────────────┬────────────┘
                 │
    ┌────────────▼────────────┐
    │   Analytics Engine       │
    └────────────┬────────────┘
                 │ Binary msgpack @ 20Hz
                 │ + Dead Reckoning → 60fps
                 ▼
    ┌─────────────────────────┐
    │   React + Three.js       │
    │   3D Viewer + AWACS Radar│
    └─────────────────────────┘
```

---

## Hardware Levels

| Level | Hardware | Depth Source | Accuracy |
|-------|----------|-------------|----------|
| 0 | No cameras (mock) | Physics-based simulation | N/A |
| 1 | Webcam only | MiDaS AI + ground-plane constraint | ~±30cm |
| 2 | Webcam + iPhone LiDAR | LiDAR sensor + ARKit pose | ~±1cm |

---

## Project Structure

```
backend/
  main.py                 # FastAPI + WebSocket server + mock simulation
  config.py               # All tunable constants
  camera_manager.py       # Graceful degradation (webcam ↔ LiDAR)
  camera_pose_provider.py # World-space transform (Identity / Record3D ARKit)
  detector.py             # YOLOv8 detection (multiprocessing)
  depth_mapper.py         # 2D bbox → 3D coordinates + ground-plane constraint
  tracker.py              # ByteTrack persistent object tracking
  kalman_tracker.py       # Kalman filter (smoothing + velocity)
  reid_handler.py         # Re-ID with EMA momentum + spatial-temporal gating
  analytics.py            # Per-object + scene analytics engine
  custom_trainer.py       # Transfer learning on live feed with VRAM arbitration
  midas_depth.py          # MiDaS depth estimation (Level 1)
  record3d_bridge.py      # Record3D iPhone connection
  hud.py                  # MediaPipe body overlay (optional)

frontend/
  src/App.jsx             # Dashboard — 3D viewer, AWACS radar, analytics
  src/main.jsx            # React entry point
  vite.config.js          # Vite config (proxies /ws and /api to backend)
```

---

## Key Systems

| System | Description |
|--------|-------------|
| **Binary Telemetry** | msgpack at 20Hz replaces JSON — 10× less GC pressure |
| **Dead Reckoning** | Client forward-integrates `pos + velocity × dt` to fill 60fps from 20Hz |
| **World-Space Transform** | Pluggable `CameraPoseProvider` rotates XZ by camera yaw |
| **Ground-Plane Depth** | `Z = fy × camera_height / (y_feet − cy)` — posture-invariant monocular depth |
| **Re-ID (OSNet)** | EMA embedding momentum (α=0.05) absorbs appearance drift |
| **Spatial-Temporal Gate** | Cosine threshold relaxed 15% when Kalman prediction within 2m |
| **AWACS Radar** | 2D bird's-eye world map with FOV cone overlay |
| **Transfer Learning** | Capture samples on live feed, train custom YOLO classes with VRAM arbitration |

---

## Configuration

All backend tuning is in [`backend/config.py`](backend/config.py) — detection thresholds, tracking parameters, depth settings, Re-ID tuning, and more.

## Custom Training

Train custom object classes on your live camera feed:

1. Use the Target Acquisition UI in the dashboard to draw bounding boxes
2. Capture training samples via the `/api/train` endpoint
3. Training runs with automatic VRAM management (pauses inference during training)
4. New model is hot-loaded after training completes

See the dashboard's training panel for the full workflow.

---

## Requirements

- **Python** 3.10+
- **Node.js** 18+
- Windows, macOS, or Linux
- Webcam (optional — mock mode works without one)
- iPhone with Record3D (optional — for LiDAR upgrade)


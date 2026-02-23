# Copilot instructions

## Project snapshot
- Vellum is a two-part system: FastAPI backend streaming tracking telemetry over WebSocket and a Vite/React/Three.js dashboard.
- Data pipeline: camera input -> detection (multiprocessing YOLO) -> depth mapping -> tracking -> Kalman smoothing -> Re-ID -> analytics -> WebSocket payload.
- The backend supports graceful degradation: Level 0 (mock simulation), Level 1 (webcam + MiDaS), and Level 2 (iPhone LiDAR via Record3D).
- Custom training: transfer learning on live camera feed with automatic VRAM management and clean frame capture.
- Performance: frame skipping with velocity-based prediction, FP16 inference, Numba JIT compilation, true multiprocessing for GIL escape.
- Binary transport: msgpack at 20Hz with client-side dead reckoning filling 60fps rendering.
- World-space architecture: pluggable `CameraPoseProvider` rotates camera-space detections into a fixed world frame; frontend applies inverse yaw for visualization.

## Where the core logic lives
- Pipeline entry point and API/WS endpoints: [backend/main.py](backend/main.py).
- Hardware selection and live upgrade/downgrade logic: [backend/camera_manager.py](backend/camera_manager.py).
- Camera pose estimation and world-space transforms: [backend/camera_pose_provider.py](backend/camera_pose_provider.py).
- Detection, depth mapping, tracking, analytics: [backend/detector.py](backend/detector.py), [backend/depth_mapper.py](backend/depth_mapper.py), [backend/tracker.py](backend/tracker.py), [backend/kalman_tracker.py](backend/kalman_tracker.py), [backend/analytics.py](backend/analytics.py).
- Custom object training and transfer learning: [backend/custom_trainer.py](backend/custom_trainer.py).
- Entity re-identification across tracking losses: [backend/reid_handler.py](backend/reid_handler.py).
- Frontend dashboard, Three.js scene, and Target Acquisition UI: [frontend/src/App.jsx](frontend/src/App.jsx).

## Key runtime workflows
- Windows launchers: mock mode [mock.bat](mock.bat), live mode [live.bat](live.bat), cleanup [kill.bat](kill.bat).
- Manual backend runs (from [README.md](README.md)): `python main.py --mock` or `python main.py` from the backend venv.
- Frontend dev server: `npm run dev` in [frontend](frontend).

## Data contracts and integration points
- WebSocket endpoint is `/ws`; payload is **binary msgpack** produced in [backend/main.py](backend/main.py). If you add fields to payloads, update UI consumers in [frontend/src/App.jsx](frontend/src/App.jsx).
- Payload includes `creation_ts` (server `time.time()`) so the client can dead-reckon positions between 20Hz broadcasts.
- `camera_yaw` is included in every payload so the frontend can orient its world-space viewers.
- HTTP controls: `/api/target` (class filter), `/api/hud` (toggle MediaPipe overlay). Video MJPEG streams at `/api/video/webcam` and `/api/video/phone` (see [backend/main.py](backend/main.py)).
- Training API: `/api/train` with actions: `create` (new job), `capture` (add sample), `start` (begin training), `status` (check progress), `list` (all jobs).
- Vite dev proxy routes `/ws` and `/api` to the backend; config is in [frontend/vite.config.js](frontend/vite.config.js).

## Project-specific conventions
- OpenCV frames are BGR throughout the backend; depth maps are meters (MiDaS is normalized to metric ranges).
- Mock mode uses a physics-based simulation (`SmartMockSimulation`) in [backend/main.py](backend/main.py) and bypasses real camera sources.
- HUD overlay is optional; if MediaPipe is missing, HUD is disabled at import time (see [backend/main.py](backend/main.py) and [backend/hud.py](backend/hud.py)).
- **Clean frame capture**: `latest_clean_frame` is captured BEFORE any `cv2.rectangle` operations to prevent training data corruption (neon boxes baked into samples).
- **Multiprocessing architecture**: YOLO inference runs in separate OS process via `yolo_worker()` to escape Python GIL; uses `Queue(maxsize=4)` with non-blocking puts to prevent deadlocks.
- **VRAM management**: `yolo_pause_event` allows training to pause inference and free VRAM, preventing CUDA OOM errors on laptop GPUs.
- **Velocity cache**: `kalman_velocity_cache` uses track_id keys (not spatial grid) to share Kalman velocities between tracking and detection threads for frame-skip prediction.

## World-space architecture
- **CameraPoseProvider** ([backend/camera_pose_provider.py](backend/camera_pose_provider.py)): pluggable abstraction.
  - `IdentityPoseProvider` (Level 0/1): camera = origin, no rotation. Zero-cost passthrough.
  - `Record3DPoseProvider` (Level 2): extracts yaw from ARKit 4×4 camera_pose via `atan2(R[0,2], R[2,2])`.
- Detection thread calls `provider.update()` each frame, then applies `camera_to_world()` yaw rotation in the XZ plane (Y altitude unchanged).
- `camera_yaw` is sent in every WS payload so the frontend can orient its world-space viewers.

## Binary telemetry and dead reckoning
- **Transport**: JSON replaced by `msgpack.packb()` / `ws.send_bytes()` at 20Hz (`WS_BROADCAST_RATE`). Frontend decodes via `@msgpack/msgpack`.
- **Dead reckoning**: each payload carries `creation_ts`. Client computes `dt = min(now - creation_ts, 0.5)` and forward-integrates `render_pos = payload_pos + velocity * dt` per entity in both `PointCloudViewer` and `RadarViewer`. This fills 60fps on the client from 20Hz server updates.

## Depth mapping and ground-plane constraint
- **LiDAR path (Level 2)**: standard center-point depth sampling + pinhole back-projection in [backend/depth_mapper.py](backend/depth_mapper.py).
- **MiDaS path (Level 1)**: for ground-based classes (`GROUND_PLANE_CLASSES` in config), depth is derived from ground-plane geometry: `Z = fy * CAMERA_HEIGHT / (y_feet - cy)`. This uses the bbox bottom edge (feet) instead of the depth map center sample, making Z **posture-invariant** — crouching no longer causes false depth jumps.
- `depth_mapper.map()` accepts a `depth_source` parameter (`"lidar"`, `"midas"`, `"mock"`) and selects the appropriate strategy per detection.
- MiDaS returns approximate meters via inversion + scaling in [backend/midas_depth.py](backend/midas_depth.py); range is `[DEPTH_MIN_RANGE, DEPTH_MAX_RANGE]`.

## Re-ID system
- Feature extraction: OSNet-x0.25 (512-d embeddings) in [backend/reid_handler.py](backend/reid_handler.py).
- **EMA embedding momentum**: gallery embeddings update with `α = REID_EMA_ALPHA` (0.05) on every active-track refresh. Half-life ≈ 13 frames (≈0.7s at 20fps), absorbing gradual appearance changes (shadow, clothing) without letting single aberrant frames pollute identity.
- **Spatial-temporal gating**: `query_match()` accepts optional `detection_position`. When a new detection is within `REID_SPATIAL_GATE_RADIUS` (2.0m) of a hibernating entity's last Kalman-predicted position, the cosine threshold is relaxed by `REID_SPATIAL_GATE_DISCOUNT` (×0.85). Geometry corroborates identity when appearance alone is borderline.
- EntityManager lifecycle: active → hibernating (lost) → resurrected (re-acquired) or archived (TTL expired).

## Frontend dashboard
- **3D PointCloudViewer**: Three.js scene with wireframe hitboxes, lerp smoothing, fading meshes for lost tracks.
  - `worldGroup` applies inverse `effectiveYaw` to orient scene in world-space.
  - Left/Right arrow keys adjust `virtualYawOffsetRef` for manual panning.
  - Edge indicators overlay arrows for off-screen targets.
- **AWACS RadarViewer**: 2D bird's-eye world map with FOV cone overlay.
  - Right-click drag rotates `virtualYawOffsetRef` for virtual panning.
  - FOV cone drawn from camera origin at `effectiveYaw = cameraYaw + virtualYawOffset`.
  - Recenter button lerps offset back to 0 (0.92× decay per frame).
- **Decoupled virtual yaw**: `virtualYawOffsetRef` (useRef) is a zero-rerender hot-path shared between PointCloudViewer and RadarViewer. No React state re-renders — updated in rAF loops only.
- **Dead reckoning** in both viewers: `render_pos = payload_pos + velocity * dt` using `creation_ts` from server.

## External dependencies to keep in mind
- `record3d` for iPhone LiDAR, `ultralytics` for YOLOv8, `torch` for MiDaS, `mediapipe` for HUD, `msgpack` for binary transport (see [backend/requirements.txt](backend/requirements.txt)).
- Frontend: `@msgpack/msgpack` for binary WebSocket decode (see [frontend/package.json](frontend/package.json)).

## Examples to follow
- Velocity prediction during frame skipping: [backend/main.py](backend/main.py) `_predict_detections()` and `_find_best_velocity_match()`.
- Custom training workflow with VRAM pause: [backend/custom_trainer.py](backend/custom_trainer.py) `_run_training()`.
- Re-ID feature extraction and matching: [backend/reid_handler.py](backend/reid_handler.py).
- Frontend draw-box UI for training capture: [frontend/src/App.jsx](frontend/src/App.jsx) `TargetAcquisitionOverlay` component.
- 3D mesh lerping/fade-out on data loss: [frontend/src/App.jsx](frontend/src/App.jsx) `PointCloudViewer` with `fadingMeshes` ref.
- Depth mapping from 2D detections: [backend/depth_mapper.py](backend/depth_mapper.py).
- ByteTrack-style association and track lifecycle: [backend/tracker.py](backend/tracker.py).
- Analytics output structure used by the frontend: [backend/analytics.py](backend/analytics.py).
- Ground-plane depth estimation: [backend/depth_mapper.py](backend/depth_mapper.py) `_ground_plane_depth()`.
- Spatial-temporal Re-ID gating: [backend/reid_handler.py](backend/reid_handler.py) `EntityManager.query_match()`.

The architecture has grown from a straightforward detect→track→display loop into something with real production patterns — multiprocessing, VRAM arbitration, world-space coordinate transforms, binary telemetry with dead reckoning, ground-plane depth stabilization, re-identification with EMA momentum and spatial gating, and a training feedback loop. The codebase is organized around these core features, with clear integration points and data contracts between components. The frontend is tightly coupled to the backend's telemetry structure, so changes to the WebSocket payload or analytics output will require corresponding updates in the React dashboard.
"""
Configuration constants for the LiDAR Object Tracker.
Supports graceful degradation:
  Level 1: Webcam only + AI depth estimation (MiDaS)
  Level 2: Webcam + iPhone LiDAR via Record3D (USB)
"""

# ── Server ──────────────────────────────────────────────
HOST = "0.0.0.0"
PORT = 8000
WS_BROADCAST_RATE = 30          # Broadcast FPS (dead reckoning fills 60fps on client)

# ── Input Sources ───────────────────────────────────────
WEBCAM_INDEX = 0                # OpenCV camera index (0 = default). 1 or 2 for external webcam (Camo).
WEBCAM_WIDTH = 640
WEBCAM_HEIGHT = 480
WEBCAM_FPS = 60                 # Target FPS (increased from 30)

# ── Multi-Camera Late Fusion ────────────────────────────
# Feed multiple UVC streams through one YOLO worker. Each camera
# gets its own Kalman tracker (offset IDs prevent physics collision);
# Re-ID unifies cross-camera identity via shared gallery.
CAMERA_INDICES = [0]            # Active camera indices. [0, 1] for dual camera functionality. 
MULTI_CAM_ID_OFFSET = 100000   # Track ID offset per camera to prevent Kalman collision

# ── Performance / Multiprocessing ───────────────────────
USE_MULTIPROCESSING = True      # Enable torch.multiprocessing for parallel inference
DETECTION_QUEUE_SIZE = 4        # Max detection results to buffer
TRACKING_QUEUE_SIZE = 4         # Max tracking results to buffer
USE_FP16 = True                 # Use half-precision (FP16) for 2x speed on GPU
USE_TENSORRT = False            # Export to TensorRT for 2-5x speed (NVIDIA only)

# ── Frame Skipping (Hybrid Tracking) ────────────────────
FRAME_SKIP_ENABLED = True       # Run YOLO every N frames, predict in between
FRAME_SKIP_INTERVAL = 3         # Run YOLO on frame 1, predict on frames 2-3, repeat
PREDICTION_ONLY_MAX = 5         # Max consecutive frames to predict without detection

# ── Re-ID (Feature Embeddings) ──────────────────────────
REID_ENABLED = True             # Enable Re-ID for persistent identity
REID_MODEL = "osnet_x0_25"      # Lightweight Re-ID model (osnet_x0_25, osnet_x1_0)
REID_EMBEDDING_DIM = 512        # Embedding vector dimension
REID_MATCH_THRESHOLD = 0.95     # Cosine similarity threshold for Re-ID match (95%)
REID_RUN_INTERVAL = 5           # Run Re-ID every N frames (not every frame)
REID_EMA_ALPHA = 0.05           # EMA momentum for gallery embedding updates (half-life ~13 frames)
REID_SPATIAL_GATE_RADIUS = 2.0  # Meters — if Kalman prediction within this, relax threshold
REID_SPATIAL_GATE_DISCOUNT = 0.85  # Multiply threshold by this when spatially close
REID_GALLERY_TTL = 300          # Seconds to keep embeddings in gallery (5 min)
REID_BATCH_SIZE = 8             # Max crops to batch for Re-ID inference

# ── Re-ID Pruning / Garbage Collection ──────────────────
# Prevents entity_gallery.json from growing unbounded over long sessions.
# Any entity unseen for PRUNE_TTL_SECONDS is evicted from memory AND disk.
PRUNE_TTL_SECONDS = 60          # Evict gallery entries unseen for 1 minute
PRUNE_MAX_GALLERY = 200         # Hard cap on total gallery size (LRU eviction)
PRUNE_INTERVAL = 10             # Seconds between prune sweeps

# ── Hibernation (Lost Track Memory) ─────────────────────
HIBERNATE_ENABLED = True        # Keep lost tracks in hibernation for re-acquisition
HIBERNATE_TTL = 30              # Seconds to keep hibernated tracks (30 sec for testing, 600 for production)
HIBERNATE_MAX_TRACKS = 100      # Max hibernated tracks to store
VELOCITY_HOLD_FRAMES = 30       # Frames to hold velocity prediction after track lost                

# Record3D (auto-detected when iPhone is plugged in via USB)
RECORD3D_FPS = 60               # Increased from 30
RECORD3D_TIMEOUT = 5            # Seconds to wait for Record3D device

# ── Depth Estimation ────────────────────────────────────
# When LiDAR is unavailable, MiDaS provides AI-estimated depth
MIDAS_MODEL = "MiDaS_small"    # Options: "DPT_Large", "DPT_Hybrid", "MiDaS_small"
MIDAS_DEPTH_SCALE = 5.0         # Scale factor: MiDaS relative depth → approx meters
MIDAS_USE_FP16 = True           # Use FP16 for MiDaS inference

DEPTH_CONFIDENCE_THRESHOLD = 2  # 0=low, 1=medium, 2=high (LiDAR only)

# ── YOLOv8 Detection ───────────────────────────────────
YOLO_MODEL = "yolov8n_openvino_model/"  # OpenVINO-optimized nano — same accuracy, ~2x faster on CPU
# YOLO_MODEL = "yolov8n.pt"       # nano model for speed (auto-downloads ~6MB)
# YOLO_MODEL = "yolov8s.pt"       # small model for better accuracy (auto-downloads ~14MB)
# YOLO_MODEL = "yolov8m.pt"       # medium model for balanced speed and accuracy (auto-downloads ~40MB) 
YOLO_CONFIDENCE = 0.40          # Min confidence to keep a detection
YOLO_IOU_THRESHOLD = 0.45       # NMS IoU threshold
YOLO_DEVICE = "cpu"             # "cpu", "mps" (Apple Silicon), or "cuda" (NVIDIA GPU)
YOLO_IMG_SIZE = 640             # Input resolution
YOLO_FP16 = True                # Use FP16 half-precision for faster inference

# Classes to track (COCO dataset IDs)
# None = track everything, or set like {0, 39, 41, 56, 67} for specific items see trackable.txt folder
# 0=person, 39=bottle, 41=cup, 56=chair, 67=cell phone
YOLO_CLASSES = None

# ── ByteTrack ───────────────────────────────────────────
TRACK_HIGH_THRESH = 0.5
TRACK_LOW_THRESH = 0.1
TRACK_MATCH_THRESH = 0.7
TRACK_BUFFER = 30
TRACK_FRAME_RATE = 30

# ── Track Loss Classification (Spatial Edge Gating) ─────
# When a track is lost, classify WHY based on last bbox position:
#   DEPARTED  — bbox was touching frame edge → walked out of FOV → off-screen ghost
#   OCCLUDED  — bbox was in frame interior → object can't teleport → lock Kalman velocity
FRAME_EDGE_MARGIN = 0.05        # Fraction of frame dims (5%) that counts as "edge"

# ── Kalman Filter ───────────────────────────────────────
KALMAN_PROCESS_NOISE = 0.05
KALMAN_MEASUREMENT_NOISE = 0.1        # For LiDAR depth
KALMAN_MEASUREMENT_NOISE_AI = 0.3     # Higher noise for AI-estimated depth
KALMAN_INITIAL_VELOCITY = 0.0

# ── Depth Mapping ───────────────────────────────────────
DEPTH_SAMPLE_RADIUS = 5
DEPTH_MAX_RANGE = 5.0           # Max depth in meters
DEPTH_MIN_RANGE = 0.1           # Min valid depth in meters

# ── Ground Plane Constraint ─────────────────────────────
# For monocular depth (MiDaS), use ground-plane geometry instead of
# sampling the depth map. Anchoring depth to feet (bbox y_max) makes
# Z invariant to posture changes (crouching, bending).
# Math: Z = fy * CAMERA_HEIGHT / (y_feet - cy)
CAMERA_HEIGHT = 1.2             # Camera mounting height above ground (meters)
GROUND_PLANE_CLASSES = {        # Classes whose feet touch the ground
    "person", "bicycle", "car", "motorcycle", "bus", "truck",
    "cat", "dog", "chair", "couch", "dining table", "bed",
}

# ── Analytics ───────────────────────────────────────────
ANALYTICS_HISTORY_LENGTH = 300
VELOCITY_WINDOW = 5
ZONE_CHECK_INTERVAL = 10

# ── Object Dimensions (width_m, height_m, depth_m) ─────
# Used for wireframe hitbox rendering on the dashboard.
# Format: class_name → (width_x, height_y, depth_z) in meters
OBJECT_DIMENSIONS = {
    "person":       (0.50, 1.75, 0.40),
    "bicycle":      (0.60, 1.10, 1.80),
    "car":          (1.80, 1.50, 4.50),
    "motorcycle":   (0.80, 1.10, 2.20),
    "bus":          (2.50, 3.00, 12.0),
    "truck":        (2.50, 3.50, 8.00),
    "cat":          (0.25, 0.30, 0.45),
    "dog":          (0.35, 0.50, 0.60),
    "bird":         (0.15, 0.12, 0.20),
    "airplane":     (3.00, 1.50, 4.00),
    "kite":         (0.80, 0.60, 0.05),
    "chair":        (0.50, 0.90, 0.50),
    "couch":        (2.00, 0.90, 0.90),
    "dining table": (1.20, 0.75, 0.80),
    "bed":          (1.60, 0.60, 2.00),
    "tv":           (1.00, 0.60, 0.10),
    "laptop":       (0.35, 0.02, 0.25),
    "mouse":        (0.06, 0.03, 0.10),
    "keyboard":     (0.45, 0.03, 0.15),
    "cell phone":   (0.07, 0.15, 0.01),
    "book":         (0.20, 0.25, 0.03),
    "bottle":       (0.07, 0.25, 0.07),
    "cup":          (0.08, 0.10, 0.08),
    "bowl":         (0.18, 0.08, 0.18),
    "backpack":     (0.35, 0.50, 0.20),
    "umbrella":     (1.00, 0.10, 1.00),
    "remote":       (0.05, 0.18, 0.03),
    "clock":        (0.30, 0.30, 0.05),
    "vase":         (0.15, 0.30, 0.15),
    "scissors":     (0.08, 0.20, 0.02),
    "teddy bear":   (0.25, 0.35, 0.20),
    "toothbrush":   (0.02, 0.18, 0.02),
}
OBJECT_DIMENSION_DEFAULT = (0.30, 0.30, 0.30)  # Fallback for unknown classes

# ── Dashboard ───────────────────────────────────────────
DASHBOARD_URL = "http://localhost:5173"
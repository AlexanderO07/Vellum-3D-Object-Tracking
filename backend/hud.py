"""
Vellum HUD — MediaPipe Overlay Engine
──────────────────────────────────────────────────────────────
Runs face mesh, hand tracking, pose estimation, and iris tracking
on a given frame and draws the overlay directly onto it.

Extracted from Omniscan. Only includes: face mesh, iris/eyes,
hands wireframe, and body pose skeleton.

Usage:
    hud = HeadsUpDisplay()
    annotated_frame = hud.process(bgr_frame)
    # annotated_frame has all overlays drawn on it

The HUD data (landmarks, gaze, finger states) is also available
via hud.data for the WebSocket payload.
"""

import cv2
import mediapipe as mp
import numpy as np
import math
from dataclasses import dataclass, field

# ── MediaPipe Setup ─────────────────────────────────────
# Note: mp.solutions uses dynamic imports — type checkers can't resolve these,
# but they work correctly at runtime.

mp_face_mesh = mp.solutions.face_mesh  # type: ignore[attr-defined]
mp_hands = mp.solutions.hands  # type: ignore[attr-defined]
mp_pose = mp.solutions.pose  # type: ignore[attr-defined]

# ── Topology Constants ──────────────────────────────────

FACE_OUTLINE = [10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361,
                288, 397, 365, 379, 378, 400, 377, 152, 148, 176, 149,
                150, 136, 172, 58, 132, 93, 234, 127, 162, 21, 54, 103,
                67, 109, 10]

LEFT_EYE = [362, 382, 381, 380, 374, 373, 390, 249, 263, 466, 388, 387, 386, 385, 384, 398, 362]
RIGHT_EYE = [33, 7, 163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161, 246, 33]
LEFT_IRIS = [474, 475, 476, 477]
RIGHT_IRIS = [469, 470, 471, 472]
NOSE_BRIDGE = [168, 6, 197, 195, 5, 4, 1, 19]
LIPS_OUTER = [61, 146, 91, 181, 84, 17, 314, 405, 321, 375, 291, 409, 270, 269, 267, 0, 37, 39, 40, 185, 61]

LEFT_EYE_EAR = [362, 385, 387, 263, 373, 380]
RIGHT_EYE_EAR = [33, 160, 158, 133, 153, 144]

POSE_CONNECTIONS = [
    (11, 12), (11, 13), (13, 15), (12, 14), (14, 16),
    (11, 23), (12, 24), (23, 24),
    (23, 25), (25, 27), (24, 26), (26, 28),
    (15, 17), (15, 19), (16, 18), (16, 20),
    (27, 29), (27, 31), (28, 30), (28, 32),
]

HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (0, 9), (9, 10), (10, 11), (11, 12),
    (0, 13), (13, 14), (14, 15), (15, 16),
    (0, 17), (17, 18), (18, 19), (19, 20),
    (5, 9), (9, 13), (13, 17),
]

# ── Colors (BGR) ────────────────────────────────────────
C_PRIMARY = (0, 232, 123)      # Green
C_SECONDARY = (0, 180, 90)
C_ACCENT = (255, 180, 0)       # Amber
C_DIM = (0, 80, 50)
C_IRIS = (0, 255, 255)         # Cyan
C_HAND = (255, 140, 50)        # Blue-orange
C_POSE = (200, 120, 255)       # Purple
C_JOINT = (255, 255, 255)


@dataclass
class HUDData:
    """Serializable HUD state for WebSocket."""
    face_count: int = 0
    hands_count: int = 0
    pose_detected: bool = False
    iris_left: tuple = (0, 0)
    iris_right: tuple = (0, 0)
    head_pitch: float = 0.0
    head_yaw: float = 0.0
    fingers_up: list = field(default_factory=list)
    eye_aspect_left: float = 0.0
    eye_aspect_right: float = 0.0

    def to_dict(self):
        return {
            "face_count": self.face_count,
            "hands_count": self.hands_count,
            "pose_detected": self.pose_detected,
            "iris_left": list(self.iris_left),
            "iris_right": list(self.iris_right),
            "head_pitch": round(self.head_pitch, 1),
            "head_yaw": round(self.head_yaw, 1),
            "fingers_up": self.fingers_up,
            "eye_aspect_left": round(self.eye_aspect_left, 3),
            "eye_aspect_right": round(self.eye_aspect_right, 3),
        }


class HeadsUpDisplay:
    """MediaPipe-based HUD overlay engine."""

    def __init__(self):
        self.face_mesh = mp_face_mesh.FaceMesh(
            max_num_faces=2,
            refine_landmarks=True,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5,
        )
        self.hands = mp_hands.Hands(
            max_num_hands=2,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5,
        )
        self.pose = mp_pose.Pose(
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5,
        )
        self.data = HUDData()
        print("[HUD] MediaPipe models loaded (face, hands, pose)")

    def process(self, frame_bgr):
        """
        Run all MediaPipe models and draw overlays.
        Returns the annotated frame (same array, modified in-place).
        Also updates self.data with latest tracking state.
        """
        h, w = frame_bgr.shape[:2]
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        rgb.flags.writeable = False

        face_results = self.face_mesh.process(rgb)
        hand_results = self.hands.process(rgb)
        pose_results = self.pose.process(rgb)

        self.data = HUDData()

        # Face mesh + iris
        faces = face_results.multi_face_landmarks or []
        self.data.face_count = len(faces)
        for face_lms in faces:
            self._draw_face(frame_bgr, face_lms, w, h)
            # self._draw_iris(frame_bgr, face_lms, w, h) #Shows iris tracking but can be noisy, especially on webcams. Optional.

        # Hands
        if hand_results.multi_hand_landmarks:
            self.data.hands_count = len(hand_results.multi_hand_landmarks)
            for hand_lms in hand_results.multi_hand_landmarks:
                self._draw_hand(frame_bgr, hand_lms, w, h)

        # Pose skeleton
        if pose_results.pose_landmarks:
            self.data.pose_detected = True
            self._draw_pose(frame_bgr, pose_results.pose_landmarks, w, h)

        return frame_bgr

    def _lm(self, landmarks, idx, w, h):
        """Get pixel coordinates for a landmark index."""
        lm = landmarks.landmark[idx]
        return int(lm.x * w), int(lm.y * h)

    def _draw_face(self, frame, face_lms, w, h):
        """Draw face mesh wireframe."""
        # Outline
        pts = [self._lm(face_lms, i, w, h) for i in FACE_OUTLINE]
        for i in range(len(pts) - 1):
            cv2.line(frame, pts[i], pts[i + 1], C_PRIMARY, 1, cv2.LINE_AA)

        # Eyes
        for eye_idx in [LEFT_EYE, RIGHT_EYE]:
            pts = [self._lm(face_lms, i, w, h) for i in eye_idx]
            for i in range(len(pts) - 1):
                cv2.line(frame, pts[i], pts[i + 1], C_PRIMARY, 1, cv2.LINE_AA)

        # Nose bridge
        pts = [self._lm(face_lms, i, w, h) for i in NOSE_BRIDGE]
        for i in range(len(pts) - 1):
            cv2.line(frame, pts[i], pts[i + 1], C_DIM, 1, cv2.LINE_AA)

        # Lips
        pts = [self._lm(face_lms, i, w, h) for i in LIPS_OUTER]
        for i in range(len(pts) - 1):
            cv2.line(frame, pts[i], pts[i + 1], C_SECONDARY, 1, cv2.LINE_AA)

        # EAR (eye aspect ratio) for blink detection
        left_ear = self._compute_ear(face_lms, LEFT_EYE_EAR, w, h)
        right_ear = self._compute_ear(face_lms, RIGHT_EYE_EAR, w, h)
        self.data.eye_aspect_left = left_ear
        self.data.eye_aspect_right = right_ear

    def _draw_iris(self, frame, face_lms, w, h):
        """Draw iris tracking circles and gaze direction."""
        for iris_ids, label in [(LEFT_IRIS, "L"), (RIGHT_IRIS, "R")]:
            pts = [self._lm(face_lms, i, w, h) for i in iris_ids]
            cx = sum(p[0] for p in pts) // len(pts)
            cy = sum(p[1] for p in pts) // len(pts)

            # Iris circle
            cv2.circle(frame, (cx, cy), 3, C_IRIS, -1, cv2.LINE_AA)
            cv2.circle(frame, (cx, cy), 8, C_IRIS, 1, cv2.LINE_AA)

            # Store
            if label == "L":
                self.data.iris_left = (cx, cy)
            else:
                self.data.iris_right = (cx, cy)

    def _draw_hand(self, frame, hand_lms, w, h):
        """Draw hand wireframe with joint dots."""
        pts = {}
        for i in range(21):
            lm = hand_lms.landmark[i]
            pts[i] = (int(lm.x * w), int(lm.y * h))

        # Connections
        for a, b in HAND_CONNECTIONS:
            if a in pts and b in pts:
                cv2.line(frame, pts[a], pts[b], C_HAND, 1, cv2.LINE_AA)

        # Joints
        for i, pt in pts.items():
            r = 3 if i in [4, 8, 12, 16, 20] else 2  # Fingertips bigger
            cv2.circle(frame, pt, r, C_JOINT, -1, cv2.LINE_AA)

        # Finger state detection
        fingers = self._detect_fingers(hand_lms)
        self.data.fingers_up.append(fingers)

        # Count display near wrist
        wrist = pts[0]
        count = sum(fingers)
        cv2.putText(frame, str(count), (wrist[0] - 10, wrist[1] + 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, C_ACCENT, 2, cv2.LINE_AA)

    def _draw_pose(self, frame, pose_lms, w, h):
        """Draw body pose skeleton."""
        pts = {}
        for i, lm in enumerate(pose_lms.landmark):
            if lm.visibility > 0.5:
                pts[i] = (int(lm.x * w), int(lm.y * h))

        # Skeleton connections
        for a, b in POSE_CONNECTIONS:
            if a in pts and b in pts:
                cv2.line(frame, pts[a], pts[b], C_POSE, 2, cv2.LINE_AA)

        # Joints
        for i, pt in pts.items():
            r = 4 if i in [11, 12, 23, 24] else 3  # Bigger for shoulders/hips
            cv2.circle(frame, pt, r, C_JOINT, -1, cv2.LINE_AA)

    def _compute_ear(self, face_lms, eye_pts, w, h):
        """Compute Eye Aspect Ratio."""
        pts = [self._lm(face_lms, i, w, h) for i in eye_pts]
        if len(pts) < 6:
            return 0.0
        # Vertical distances
        v1 = math.dist(pts[1], pts[5])
        v2 = math.dist(pts[2], pts[4])
        # Horizontal distance
        hz = math.dist(pts[0], pts[3])
        if hz == 0:
            return 0.0
        return (v1 + v2) / (2.0 * hz)

    def _detect_fingers(self, hand_lms):
        """Detect which fingers are up. Returns [thumb, index, middle, ring, pinky]."""
        lm = hand_lms.landmark
        fingers = []

        # Thumb: compare x of tip vs IP joint (works for right hand, approximate)
        fingers.append(1 if lm[4].x < lm[3].x else 0)

        # Other fingers: tip y < pip y means extended
        for tip, pip in [(8, 6), (12, 10), (16, 14), (20, 18)]:
            fingers.append(1 if lm[tip].y < lm[pip].y else 0)

        return fingers
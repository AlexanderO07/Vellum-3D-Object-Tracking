"""
Object Tracker (ByteTrack-style)
──────────────────────────────────────────────────────────────
Assigns persistent IDs to detected objects across frames using
IoU-based matching. Objects keep their ID even when they
temporarily disappear and reappear.

This is a simplified ByteTrack implementation that handles:
  - High-confidence detection matching (first pass)
  - Low-confidence detection matching (second pass)
  - Lost track management (keep alive for N frames)
  - Track lifecycle: New → Tracked → Lost → Removed
"""

import numpy as np
from dataclasses import dataclass, field
from collections import defaultdict

import config
from depth_mapper import Detection3D


@dataclass
class TrackedObject:
    """A tracked object with persistent ID and history."""
    track_id: int
    class_name: str
    class_id: int
    confidence: float

    # Current state
    bbox: tuple[int, int, int, int] = (0, 0, 0, 0)
    position_3d: tuple[float, float, float] = (0.0, 0.0, 0.0)
    depth_valid: bool = False

    # Lifecycle
    state: str = "new"              # "new", "tracked", "lost"
    frames_tracked: int = 0
    frames_lost: int = 0
    first_seen_frame: int = 0
    last_seen_frame: int = 0
    loss_reason: str = ""           # "departed" (left FOV edge) or "occluded" (vanished mid-frame)

    # History (for analytics)
    position_history: list = field(default_factory=list)
    bbox_history: list = field(default_factory=list)
    
    # Multi-camera source
    source_cam: str = "cam0"        # Which camera produced this track

    def to_dict(self) -> dict:
        return {
            "track_id": self.track_id,
            "class_name": self.class_name,
            "class_id": self.class_id,
            "confidence": round(self.confidence, 3),
            "bbox": list(self.bbox),
            "position_3d": {
                "x": round(self.position_3d[0], 4),
                "y": round(self.position_3d[1], 4),
                "z": round(self.position_3d[2], 4),
            },
            "depth_valid": self.depth_valid,
            "state": self.state,
            "frames_tracked": self.frames_tracked,
            "frames_lost": self.frames_lost,
            "loss_reason": self.loss_reason,
            "source_cam": self.source_cam,
        }


def _compute_iou(bbox_a: tuple, bbox_b: tuple) -> float:
    """Compute Intersection over Union between two bboxes (x1,y1,x2,y2)."""
    x1 = max(bbox_a[0], bbox_b[0])
    y1 = max(bbox_a[1], bbox_b[1])
    x2 = min(bbox_a[2], bbox_b[2])
    y2 = min(bbox_a[3], bbox_b[3])

    intersection = max(0, x2 - x1) * max(0, y2 - y1)
    if intersection == 0:
        return 0.0

    area_a = (bbox_a[2] - bbox_a[0]) * (bbox_a[3] - bbox_a[1])
    area_b = (bbox_b[2] - bbox_b[0]) * (bbox_b[3] - bbox_b[1])
    union = area_a + area_b - intersection

    return intersection / union if union > 0 else 0.0


def _compute_iou_matrix(bboxes_a: list[tuple], bboxes_b: list[tuple]) -> np.ndarray:
    """Compute IoU matrix between two lists of bboxes."""
    n, m = len(bboxes_a), len(bboxes_b)
    iou_matrix = np.zeros((n, m), dtype=np.float32)

    for i in range(n):
        for j in range(m):
            iou_matrix[i, j] = _compute_iou(bboxes_a[i], bboxes_b[j])

    return iou_matrix


def _greedy_assignment(cost_matrix: np.ndarray, threshold: float) -> list[tuple[int, int]]:
    """
    Simple greedy matching: pick the best match iteratively.
    For a production system you'd use the Hungarian algorithm (scipy.optimize.linear_sum_assignment),
    but greedy works well enough for moderate object counts.
    """
    matches = []
    if cost_matrix.size == 0:
        return matches

    # Work with a copy
    costs = cost_matrix.copy()

    while True:
        # Find the best remaining match
        idx = np.unravel_index(np.argmax(costs), costs.shape)
        if costs[idx] < threshold:
            break

        i, j = int(idx[0]), int(idx[1])
        matches.append((i, j))

        # Mark this row and column as used
        costs[i, :] = -1
        costs[:, j] = -1

    return matches


class ObjectTracker:
    """
    Persistent multi-object tracker using IoU-based association.

    Usage:
        tracker = ObjectTracker()
        tracked = tracker.update(detections_3d, frame_number)
        for obj in tracked:
            print(f"ID {obj.track_id}: {obj.class_name} at {obj.position_3d}")
    """

    def __init__(self, id_offset: int = 0):
        self._next_id = id_offset + 1
        self._id_offset = id_offset
        self._tracks: dict[int, TrackedObject] = {}
        self._frame_count = 0
        self._frame_w = config.WEBCAM_WIDTH
        self._frame_h = config.WEBCAM_HEIGHT
        print(f"[Tracker] Initialized (ByteTrack-style IoU matching, id_offset={id_offset})")

    def update_frame_size(self, w: int, h: int):
        """Update frame dimensions for edge gating (called when camera starts)."""
        if w > 0 and h > 0:
            self._frame_w = w
            self._frame_h = h

    def _classify_track_loss(self, track: TrackedObject) -> str:
        """
        Classify WHY a track was lost using Spatial Edge Gating.

        Checks the last known bbox against frame edges:
          - DEPARTED: bbox was touching the outer 5% of the frame → naturally left FOV
          - OCCLUDED: bbox was in the interior → vanished mid-frame (behind pillar, lighting change)
        """
        x1, y1, x2, y2 = track.bbox
        margin_x = self._frame_w * config.FRAME_EDGE_MARGIN
        margin_y = self._frame_h * config.FRAME_EDGE_MARGIN

        at_left   = x1 <= margin_x
        at_right  = x2 >= self._frame_w - margin_x
        at_top    = y1 <= margin_y
        at_bottom = y2 >= self._frame_h - margin_y

        if at_left or at_right or at_top or at_bottom:
            return "departed"
        return "occluded"

    def _create_track(self, det: Detection3D, frame_num: int) -> TrackedObject:
        """Create a new tracked object from a detection."""
        track = TrackedObject(
            track_id=self._next_id,
            class_name=det.class_name,
            class_id=det.class_id,
            confidence=det.confidence,
            bbox=det.bbox,
            position_3d=(det.x, det.y, det.z),
            depth_valid=det.depth_valid,
            state="new",
            frames_tracked=1,
            frames_lost=0,
            first_seen_frame=frame_num,
            last_seen_frame=frame_num,
        )
        self._next_id += 1
        return track

    def update(self, detections: list[Detection3D], frame_num: int) -> list[TrackedObject]:
        """
        Update tracker with new detections.

        Args:
            detections: List of 3D detections for this frame
            frame_num: Current frame number

        Returns:
            List of all currently active TrackedObjects
        """
        self._frame_count = frame_num

        # ── Split detections by confidence ──
        high_conf = [d for d in detections if d.confidence >= config.TRACK_HIGH_THRESH]
        low_conf = [d for d in detections if d.confidence < config.TRACK_HIGH_THRESH]

        # Get currently tracked and lost tracks
        tracked_ids = [tid for tid, t in self._tracks.items() if t.state in ("tracked", "new")]
        lost_ids = [tid for tid, t in self._tracks.items() if t.state == "lost"]

        # ── First pass: match high-confidence detections to tracked objects ──
        matched_track_ids = set()
        matched_det_indices = set()

        if tracked_ids and high_conf:
            track_bboxes = [self._tracks[tid].bbox for tid in tracked_ids]
            det_bboxes = [d.bbox for d in high_conf]
            iou_matrix = _compute_iou_matrix(track_bboxes, det_bboxes)

            matches = _greedy_assignment(iou_matrix, 1.0 - config.TRACK_MATCH_THRESH)

            for ti, di in matches:
                tid = tracked_ids[ti]
                det = high_conf[di]
                self._update_track(tid, det, frame_num)
                matched_track_ids.add(tid)
                matched_det_indices.add(di)

        # ── Second pass: match remaining detections to lost tracks ──
        unmatched_dets = [d for i, d in enumerate(high_conf) if i not in matched_det_indices]
        unmatched_dets.extend(low_conf)  # Also try low-confidence

        if lost_ids and unmatched_dets:
            track_bboxes = [self._tracks[tid].bbox for tid in lost_ids]
            det_bboxes = [d.bbox for d in unmatched_dets]
            iou_matrix = _compute_iou_matrix(track_bboxes, det_bboxes)

            matches = _greedy_assignment(iou_matrix, 1.0 - config.TRACK_MATCH_THRESH)

            rematched_det_indices = set()
            for ti, di in matches:
                tid = lost_ids[ti]
                det = unmatched_dets[di]
                self._update_track(tid, det, frame_num)
                self._tracks[tid].state = "tracked"  # Recovered!
                matched_track_ids.add(tid)
                rematched_det_indices.add(di)

            unmatched_dets = [d for i, d in enumerate(unmatched_dets)
                              if i not in rematched_det_indices]

        # ── Create new tracks for unmatched high-confidence detections ──
        for det in unmatched_dets:
            if det.confidence >= config.TRACK_HIGH_THRESH:
                track = self._create_track(det, frame_num)
                self._tracks[track.track_id] = track

        # ── Mark unmatched tracks as lost ──
        for tid in tracked_ids:
            if tid not in matched_track_ids:
                track = self._tracks[tid]
                track.state = "lost"
                track.frames_lost += 1
                # Classify the loss reason on the first frame of loss
                if track.frames_lost == 1:
                    track.loss_reason = self._classify_track_loss(track)

        for tid in lost_ids:
            if tid not in matched_track_ids:
                self._tracks[tid].frames_lost += 1

        # ── Remove tracks that have been lost too long ──
        to_remove = []
        for tid, track in self._tracks.items():
            if track.state == "lost" and track.frames_lost > config.TRACK_BUFFER:
                to_remove.append(tid)

        for tid in to_remove:
            del self._tracks[tid]

        # ── Promote "new" tracks to "tracked" ──
        for track in self._tracks.values():
            if track.state == "new" and track.frames_tracked >= 3:
                track.state = "tracked"

        # Return active tracks (tracked + new, not lost)
        return [t for t in self._tracks.values() if t.state in ("tracked", "new")]

    def _update_track(self, track_id: int, det: Detection3D, frame_num: int):
        """Update an existing track with a new detection."""
        track = self._tracks[track_id]
        track.bbox = det.bbox
        track.confidence = det.confidence
        
        # FIX: Allow class name to change if YOLO is confident
        # Prevents getting stuck as "cat" when you're actually a "person"
        if det.confidence > 0.75:
            track.class_name = det.class_name
            track.class_id = det.class_id
        
        track.position_3d = (det.x, det.y, det.z)
        track.depth_valid = det.depth_valid
        track.frames_tracked += 1
        track.frames_lost = 0
        track.last_seen_frame = frame_num

        # Store position history (capped)
        track.position_history.append((det.x, det.y, det.z))
        if len(track.position_history) > config.ANALYTICS_HISTORY_LENGTH:
            track.position_history.pop(0)

    def get_all_tracks(self) -> list[TrackedObject]:
        """Get all tracks including lost ones (for analytics)."""
        return list(self._tracks.values())

    def get_active_tracks(self) -> list[TrackedObject]:
        """Get only actively tracked objects."""
        active_tracks = [t for t in self._tracks.values() if t.state in ("tracked", "new")]
        print(f"active_tracks: {len(active_tracks)}") # Debug print to verify active track count
        return active_tracks

    @property
    def active_count(self) -> int:
        return len(self.get_active_tracks())

    @property
    def total_tracks_created(self) -> int:
        return self._next_id - 1

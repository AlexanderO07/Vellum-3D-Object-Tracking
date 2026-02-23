"""
Re-ID Handler — Feature Embeddings & Entity Management
──────────────────────────────────────────────────────────────
Provides persistent identity tracking by extracting visual feature
embeddings from detected objects and matching them across time.

Key Features:
  - Lightweight OSNet feature extractor (512-d embeddings)
  - Gallery of known identities with TTL expiration
  - Cosine similarity matching for re-acquisition
  - Hibernation/resurrection of lost tracks
  - Batch processing for efficiency
  - Persistent JSON database storage

When to run Re-ID:
  - When a NEW track appears (to check against gallery)
  - When a track is LOST for > 5 frames
  - Every 30th frame as a sanity check
  - NOT every single frame (too expensive)
"""

import os
import json
import time
import threading
import numpy as np
from dataclasses import dataclass, field
from collections import OrderedDict
from typing import Optional
import cv2

try:
    import torch
    import torch.nn.functional as F
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False
    print("[ReID] PyTorch not found. Re-ID disabled.")

try:
    import torchreid
    TORCHREID_AVAILABLE = True
except ImportError:
    TORCHREID_AVAILABLE = False

import config


@dataclass
class EntityEmbedding:
    """Stored embedding for a known entity."""
    entity_id: str              # Unique identifier (e.g., "V-001")
    track_id: int               # Associated ByteTrack ID
    class_name: str             # Object class
    embedding: np.ndarray       # Feature vector (512-d)
    created_at: float           # Unix timestamp
    last_seen: float            # Last time this entity was matched
    match_count: int = 0        # How many times this embedding matched
    state: str = "active"       # "active", "hibernating", "expired"
    last_position: tuple = (0.0, 0.0, 0.0)  # Last known 3D position
    last_velocity: tuple = (0.0, 0.0, 0.0)  # Last known velocity
    dimensions: tuple = (0.3, 0.3, 0.3)     # Object dimensions (w, h, d)
    loss_reason: str = ""                     # "departed" (left FOV) or "occluded" (vanished mid-frame)
    
    def to_dict(self) -> dict:
        return {
            "entity_id": self.entity_id,
            "track_id": self.track_id,
            "class_name": self.class_name,
            "state": self.state,
            "last_seen": self.last_seen,
            "match_count": self.match_count,
            "age_seconds": round(time.time() - self.created_at, 1),
            "last_position": {
                "x": round(self.last_position[0], 3),
                "y": round(self.last_position[1], 3),
                "z": round(self.last_position[2], 3),
            },
        }


class FeatureExtractor:
    """
    Lightweight feature extractor using OSNet.
    Produces 512-dimensional embeddings for each cropped image.
    """
    
    def __init__(self):
        if not TORCH_AVAILABLE:
            self._model = None
            return
            
        self._device = self._select_device()
        self._model = None
        self._transform = None
        self._loaded = False
        
    def _select_device(self) -> str:
        """Select best available device for inference."""
        if torch.cuda.is_available():
            return "cuda"
        elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return "mps"
        return "cpu"
    
    def load(self):
        """Lazy-load the Re-ID model (called on first use)."""
        if self._loaded or not TORCH_AVAILABLE:
            return
            
        print(f"[ReID] Loading {config.REID_MODEL} model...")
        print(f"[ReID] Device: {self._device}")
        
        try:
            if TORCHREID_AVAILABLE:
                # Use torchreid if available (better models)
                self._model = torchreid.models.build_model(
                    name=config.REID_MODEL,
                    num_classes=1000,
                    pretrained=True,
                )
                self._model = self._model.to(self._device)
                self._model.eval()
            else:
                # Fallback: use a simple ResNet from torchvision
                import torchvision.models as models
                base_model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
                # Modify to output 512-d features (remove classification head)
                self._model = torch.nn.Sequential(*list(base_model.children())[:-1], torch.nn.Flatten())
                self._model = self._model.to(self._device)
                self._model.eval()
                
            # Use FP16 if configured
            if config.USE_FP16 and self._device != "cpu":
                self._model = self._model.half()
                
            self._loaded = True
            print(f"[ReID] Model loaded successfully!")
            
        except Exception as e:
            print(f"[ReID] Failed to load model: {e}")
            self._model = None
    
    def _preprocess(self, crop: np.ndarray) -> torch.Tensor:
        """Preprocess a BGR crop for the model."""
        # Resize to standard Re-ID input size (128x256 for person)
        resized = cv2.resize(crop, (128, 256))
        # BGR to RGB
        rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
        # Normalize to [0, 1] then standard ImageNet normalization
        tensor = torch.from_numpy(rgb).float().permute(2, 0, 1) / 255.0
        mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
        std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
        tensor = (tensor - mean) / std
        return tensor
    
    def extract(self, frame: np.ndarray, bboxes: list[tuple]) -> list[np.ndarray]:
        """
        Extract embeddings for multiple bounding box crops.
        """
        if self._model is None:
            self.load()
            
        if self._model is None or len(bboxes) == 0:
            return [np.zeros(config.REID_EMBEDDING_DIM) for _ in bboxes]
        
        valid_crops = []
        valid_indices = []
        embeddings = [np.zeros(config.REID_EMBEDDING_DIM)] * len(bboxes)
        
        h, w = frame.shape[:2]
        
        for i, (x1, y1, x2, y2) in enumerate(bboxes):
            x1, y1 = max(0, int(x1)), max(0, int(y1))
            x2, y2 = min(w, int(x2)), min(h, int(y2))
            
            if x2 > x1 + 10 and y2 > y1 + 10:
                crop = frame[y1:y2, x1:x2]
                valid_crops.append(crop)
                valid_indices.append(i)
        
        if not valid_crops:
            return embeddings
            
        batch = torch.stack([self._preprocess(c) for c in valid_crops])
        batch = batch.to(self._device)
        
        if config.USE_FP16 and self._device != "cpu":
            batch = batch.half()
        
        with torch.no_grad():
            features = self._model(batch)
            features = F.normalize(features, p=2, dim=1)
        
        features_np = features.cpu().numpy().astype(np.float32)
        
        for idx, feat in zip(valid_indices, features_np):
            embeddings[idx] = feat
            
        return embeddings
    
    def extract_single(self, frame: np.ndarray, bbox: tuple) -> np.ndarray:
        """Extract embedding for a single crop."""
        result = self.extract(frame, [bbox])
        return result[0] if result else np.zeros(config.REID_EMBEDDING_DIM)


class EntityManager:
    """
    Manages known entity identities with embeddings.
    Supports hibernation and re-acquisition of lost tracks.
    Includes persistent JSON database storage.
    """
    
    def __init__(self):
        self._gallery: OrderedDict[str, EntityEmbedding] = OrderedDict()
        self._track_to_entity: dict[int, str] = {}  # track_id → entity_id
        self._next_entity_num = 1
        self._lock = threading.Lock()
        
        self._total_created = 0
        self._total_reacquired = 0
        
        self._db_file = "entity_gallery.json"
        self.load_gallery()
        
        print("[EntityManager] Initialized")
        
    def load_gallery(self):
        """Load saved identities from disk."""
        if not os.path.exists(self._db_file):
            return
            
        try:
            with open(self._db_file, "r") as f:
                data = json.load(f)
                
            now = time.time()
            for eid, edata in data.items():
                self._gallery[eid] = EntityEmbedding(
                    entity_id=edata["entity_id"],
                    track_id=-1,
                    class_name=edata["class_name"],
                    embedding=np.array(edata["embedding"], dtype=np.float32),
                    created_at=edata.get("created_at", now),
                    last_seen=now,
                    match_count=edata.get("match_count", 0),
                    state="archived",  # Loaded entities start as archived until matched
                    last_position=tuple(edata.get("last_position", (0.0, 0.0, 0.0))),
                    last_velocity=tuple(edata.get("last_velocity", (0.0, 0.0, 0.0)))
                )
                num = int(eid.split("-")[1])
                if num >= self._next_entity_num:
                    self._next_entity_num = num + 1
                    
            print(f"[EntityManager] Loaded {len(self._gallery)} entities from memory.")
        except Exception as e:
            print(f"[EntityManager] Failed to load gallery: {e}")
            
    def save_gallery(self):
        """Save known identities to disk."""
        with self._lock:
            data = {}
            for eid, entity in self._gallery.items():
                data[eid] = {
                    "entity_id": entity.entity_id,
                    "class_name": entity.class_name,
                    "embedding": entity.embedding.tolist(),
                    "created_at": entity.created_at,
                    "match_count": entity.match_count,
                    "last_position": entity.last_position,
                    "last_velocity": entity.last_velocity
                }
            try:
                with open(self._db_file, "w") as f:
                    json.dump(data, f)
            except Exception as e:
                print(f"[EntityManager] Failed to save gallery: {e}")
    
    def _generate_entity_id(self) -> str:
        """Generate a unique entity ID like 'V-001'."""
        eid = f"V-{self._next_entity_num:03d}"
        self._next_entity_num += 1
        return eid
    
    def register(
        self, 
        track_id: int, 
        class_name: str, 
        embedding: np.ndarray,
        position: tuple = (0.0, 0.0, 0.0),
        velocity: tuple = (0.0, 0.0, 0.0),
        dimensions: tuple = (0.3, 0.3, 0.3),
    ) -> str:
        """Register a new entity or update existing."""
        with self._lock:
            now = time.time()
            
            if track_id in self._track_to_entity:
                eid = self._track_to_entity[track_id]
                if eid in self._gallery:
                    entity = self._gallery[eid]
                    entity.last_seen = now
                    entity.match_count += 1
                    entity.last_position = position
                    entity.last_velocity = velocity
                    entity.dimensions = dimensions
                    entity.state = "active"
                    alpha = config.REID_EMA_ALPHA
                    entity.embedding = (1 - alpha) * entity.embedding + alpha * embedding
                    return eid
            
            eid = self._generate_entity_id()
            entity = EntityEmbedding(
                entity_id=eid,
                track_id=track_id,
                class_name=class_name,
                embedding=embedding,
                created_at=now,
                last_seen=now,
                last_position=position,
                last_velocity=velocity,
                dimensions=dimensions,
                state="active",
            )
            
            self._gallery[eid] = entity
            self._track_to_entity[track_id] = eid
            self._total_created += 1
            
            return eid
    
    def hibernate(self, track_id: int, position: tuple, velocity: tuple, dimensions: tuple = (0.3, 0.3, 0.3), loss_reason: str = ""):
        """Move a lost track to hibernation state."""
        with self._lock:
            if track_id not in self._track_to_entity:
                return
                
            eid = self._track_to_entity[track_id]
            if eid in self._gallery:
                entity = self._gallery[eid]
                entity.state = "hibernating"
                entity.last_position = position
                entity.last_velocity = velocity
                entity.dimensions = dimensions
                entity.loss_reason = loss_reason
                del self._track_to_entity[track_id]
    
    def query_match(
        self, 
        embedding: np.ndarray, 
        class_name: str,
        exclude_track_ids: set[int] | None = None,
        detection_position: tuple | None = None,
    ) -> Optional[str]:
        """Query the gallery for a matching hibernating entity.
        
        Spatial-temporal gating: when `detection_position` is provided and
        a hibernating entity's Kalman-predicted position is within
        REID_SPATIAL_GATE_RADIUS, the cosine threshold is relaxed by
        REID_SPATIAL_GATE_DISCOUNT.  This lets appearance-changed targets
        (shadow, partial occlusion) re-acquire when geometry confirms
        proximity.
        """
        exclude = exclude_track_ids or set()
        best_match = None
        best_similarity = config.REID_MATCH_THRESHOLD
        
        with self._lock:
            for eid, entity in self._gallery.items():
                if entity.state not in ["hibernating", "archived"]:
                    continue
                if entity.class_name != class_name:
                    continue
                if entity.track_id in exclude:
                    continue
                
                # ── Spatial-temporal gate ──
                # If the new detection is spatially close to where the
                # hibernating entity was last seen (Kalman-predicted),
                # relax the cosine threshold — geometry corroborates identity.
                threshold = config.REID_MATCH_THRESHOLD
                if detection_position is not None and entity.last_position is not None:
                    dx = detection_position[0] - entity.last_position[0]
                    dy = detection_position[1] - entity.last_position[1]
                    dz = detection_position[2] - entity.last_position[2]
                    dist = (dx*dx + dy*dy + dz*dz) ** 0.5
                    if dist < config.REID_SPATIAL_GATE_RADIUS:
                        threshold *= config.REID_SPATIAL_GATE_DISCOUNT
                
                similarity = float(np.dot(embedding, entity.embedding))
                
                if similarity > threshold and similarity > best_similarity:
                    best_similarity = similarity
                    best_match = eid
        
        return best_match
    
    def resurrect(self, entity_id: str, new_track_id: int) -> bool:
        """Resurrect a hibernating entity with a new track ID."""
        with self._lock:
            if entity_id not in self._gallery:
                return False
                
            entity = self._gallery[entity_id]
            entity.track_id = new_track_id
            entity.state = "active"
            entity.last_seen = time.time()
            entity.match_count += 1
            
            self._track_to_entity[new_track_id] = entity_id
            self._total_reacquired += 1
            
            return True
    
    def get_entity_id(self, track_id: int) -> Optional[str]:
        """Get entity ID for a track."""
        return self._track_to_entity.get(track_id)
    
    def get_entity(self, entity_id: str) -> Optional[EntityEmbedding]:
        """Get entity by ID."""
        return self._gallery.get(entity_id)
    
    def get_hibernating(self) -> list[EntityEmbedding]:
        """Get all hibernating entities (ghost targets)."""
        with self._lock:
            return [e for e in self._gallery.values() if e.state == "hibernating"]
    
    def cleanup(self):
        """Remove expired entities from the gallery (ghost display TTL)."""
        now = time.time()
        ttl = config.HIBERNATE_TTL if config.HIBERNATE_ENABLED else 60
        max_count = config.HIBERNATE_MAX_TRACKS
        
        with self._lock:
            expired = [
                eid for eid, e in self._gallery.items()
                if (now - e.last_seen) > ttl
            ]
            for eid in expired:
                del self._gallery[eid]
            
            if len(self._gallery) > max_count:
                hibernating = [
                    (eid, e.last_seen) 
                    for eid, e in self._gallery.items() 
                    if e.state == "hibernating"
                ]
                hibernating.sort(key=lambda x: x[1])
                
                to_remove = len(self._gallery) - max_count
                for eid, _ in hibernating[:to_remove]:
                    track_ids_to_remove = [
                        tid for tid, e in self._track_to_entity.items() 
                        if e == eid
                    ]
                    for tid in track_ids_to_remove:
                        del self._track_to_entity[tid]
                    del self._gallery[eid]

    def prune_stale_entities(self) -> int:
        """
        Garbage-collect stale embeddings from the gallery.

        Two-pass eviction:
          1. TTL sweep — any entity (active, hibernating, or archived) whose
             `last_seen` is older than `PRUNE_TTL_SECONDS` is deleted.
          2. LRU cap  — if the gallery still exceeds `PRUNE_MAX_GALLERY`,
             the oldest-seen non-active entries are evicted until under the cap.

        Returns the number of entities pruned.
        """
        now = time.time()
        pruned = 0

        with self._lock:
            # ── Pass 1: TTL sweep ──
            stale = [
                eid for eid, e in self._gallery.items()
                if (now - e.last_seen) > config.PRUNE_TTL_SECONDS
            ]
            for eid in stale:
                # Clean reverse mapping
                orphan_tids = [
                    tid for tid, mapped_eid in self._track_to_entity.items()
                    if mapped_eid == eid
                ]
                for tid in orphan_tids:
                    del self._track_to_entity[tid]
                del self._gallery[eid]
                pruned += 1

            # ── Pass 2: LRU cap ──
            if len(self._gallery) > config.PRUNE_MAX_GALLERY:
                # Sort all non-active entries by last_seen ascending (oldest first)
                candidates = sorted(
                    [(eid, e.last_seen) for eid, e in self._gallery.items()
                     if e.state != "active"],
                    key=lambda x: x[1],
                )
                excess = len(self._gallery) - config.PRUNE_MAX_GALLERY
                for eid, _ in candidates[:excess]:
                    orphan_tids = [
                        tid for tid, mapped_eid in self._track_to_entity.items()
                        if mapped_eid == eid
                    ]
                    for tid in orphan_tids:
                        del self._track_to_entity[tid]
                    del self._gallery[eid]
                    pruned += 1

        return pruned
    
    def get_stats(self) -> dict:
        """Get gallery statistics."""
        with self._lock:
            active = sum(1 for e in self._gallery.values() if e.state == "active")
            hibernating = sum(1 for e in self._gallery.values() if e.state == "hibernating")
            
            return {
                "total_entities": len(self._gallery),
                "active": active,
                "hibernating": hibernating,
                "total_created": self._total_created,
                "total_reacquired": self._total_reacquired,
            }


class ReIDHandler:
    """
    Main Re-ID handler that coordinates feature extraction and entity management.
    """
    
    def __init__(self):
        self._extractor = FeatureExtractor() if TORCH_AVAILABLE else None
        self._manager = EntityManager()
        self._frame_count = 0
        self._last_cleanup = time.time()
        self._last_prune = time.time()
        
        print("[ReIDHandler] Initialized (enabled={})".format(config.REID_ENABLED))
    
    def process_new_tracks(
        self, 
        frame: np.ndarray, 
        new_tracks: list,
        active_track_ids: set[int],
    ) -> dict[int, str]:
        """
        Process newly appearing tracks to assign entity IDs.
        Checks gallery for re-acquisition matches.
        """
        if not config.REID_ENABLED or self._extractor is None:
            return {}
        
        results = {}
        
        if not new_tracks:
            return results
        
        bboxes = [t.bbox for t in new_tracks]
        embeddings = self._extractor.extract(frame, bboxes)
        
        for track, embedding in zip(new_tracks, embeddings):
            position = track.position_3d if hasattr(track, 'position_3d') else (0, 0, 0)
            match_eid = self._manager.query_match(
                embedding, 
                track.class_name,
                exclude_track_ids=active_track_ids,
                detection_position=position,
            )
            
            if match_eid:
                self._manager.resurrect(match_eid, track.track_id)
                results[track.track_id] = match_eid
            else:
                eid = self._manager.register(
                    track.track_id,
                    track.class_name,
                    embedding,
                    position=position,
                )
                results[track.track_id] = eid
        
        return results
    
    def process_lost_tracks(
        self, 
        lost_tracks: list,
        smoothed_states: dict,
        all_tracked_objects: list = None,
    ):
        """Process tracks that were just lost — move to hibernation."""
        if not config.HIBERNATE_ENABLED:
            return
        
        for track in lost_tracks:
            # Use Kalman smoothed position if available, otherwise track position
            position = track.position_3d if hasattr(track, 'position_3d') else (0, 0, 0)
            velocity = (0, 0, 0)
            
            if track.track_id in smoothed_states:
                state = smoothed_states[track.track_id]
                # CRITICAL: Use smoothed position, not track.position_3d which may be stale
                position = (state.x, state.y, state.z)
                velocity = (state.vx, state.vy, state.vz)
            
            # Get dimensions from config based on class name
            dimensions = config.OBJECT_DIMENSIONS.get(track.class_name, (0.3, 0.3, 0.3))
            
            # Spatial Edge Gating: classify WHY the track was lost
            loss_reason = getattr(track, 'loss_reason', '')
            
            # OCCLUDED tracks: lock the Kalman velocity — the object didn't actually
            # move, it was hidden.  Zeroing velocity prevents the ghost from drifting
            # away from the occlusion point where re-acquisition should happen.
            if loss_reason == "occluded":
                velocity = (0, 0, 0)
            
            self._manager.hibernate(track.track_id, position, velocity, dimensions, loss_reason)
    
    def update_active_track(
        self, 
        frame: np.ndarray, 
        track,
        position: tuple,
        velocity: tuple,
    ):
        """Update embedding for an active track."""
        if not config.REID_ENABLED or self._extractor is None:
            return
        
        self._frame_count += 1
        if self._frame_count % config.REID_RUN_INTERVAL != 0:
            return
        
        eid = self._manager.get_entity_id(track.track_id)
        if eid is None:
            return
        
        embedding = self._extractor.extract_single(frame, track.bbox)
        self._manager.register(
            track.track_id,
            track.class_name,
            embedding,
            position,
            velocity,
        )
    
    def get_entity_id(self, track_id: int) -> Optional[str]:
        """Get the entity ID for a track."""
        return self._manager.get_entity_id(track_id)
    
    def get_ghost_targets(self) -> list[dict]:
        """Get hibernating entities as ghost targets for UI."""
        if not config.HIBERNATE_ENABLED:
            return []
        
        ghosts = []
        for entity in self._manager.get_hibernating():
            ghosts.append({
                "entity_id": entity.entity_id,
                "class_name": entity.class_name,
                "position": {
                    "x": entity.last_position[0],
                    "y": entity.last_position[1],
                    "z": entity.last_position[2],
                },
                "velocity": {
                    "vx": entity.last_velocity[0],
                    "vy": entity.last_velocity[1],
                    "vz": entity.last_velocity[2],
                },
                "dimensions": {
                    "w": entity.dimensions[0],
                    "h": entity.dimensions[1],
                    "d": entity.dimensions[2],
                },
                "time_since_seen": round(time.time() - entity.last_seen, 1),
                "loss_reason": entity.loss_reason,
            })
        return ghosts
    
    def cleanup(self):
        """Periodic cleanup of expired entities and saving to disk."""
        now = time.time()
        if now - self._last_cleanup > 30:  
            self._manager.cleanup()
            self._manager.save_gallery()
            self._last_cleanup = now
    
    def prune(self):
        """
        Periodic garbage collection of stale gallery entries.
        
        Called from the tracking thread every PRUNE_INTERVAL seconds.
        Evicts entities unseen for PRUNE_TTL_SECONDS and enforces
        PRUNE_MAX_GALLERY hard cap.  Persists the cleaned gallery to disk.
        """
        now = time.time()
        if now - self._last_prune < config.PRUNE_INTERVAL:
            return 0
        
        self._last_prune = now
        pruned = self._manager.prune_stale_entities()
        if pruned > 0:
            self._manager.save_gallery()
            print(f"[ReID GC] Pruned {pruned} stale entities "
                  f"(gallery: {len(self._manager._gallery)})")
        return pruned
    
    def get_stats(self) -> dict:
        """Get Re-ID statistics."""
        return self._manager.get_stats()


# ── Quick test ──────────────────────────────────────────
if __name__ == "__main__":
    print("Testing Re-ID Handler...")
    
    handler = ReIDHandler()
    
    dummy_frame = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
    
    class DummyTrack:
        def __init__(self, tid, cls, bbox):
            self.track_id = tid
            self.class_name = cls
            self.bbox = bbox
            self.position_3d = (0, 1, 2)
    
    tracks = [
        DummyTrack(1, "person", (100, 100, 200, 300)),
        DummyTrack(2, "person", (300, 150, 400, 350)),
    ]
    
    results = handler.process_new_tracks(dummy_frame, tracks, set())
    print(f"Assigned entity IDs: {results}")
    
    print(f"Stats: {handler.get_stats()}")
"""
Custom Object Trainer
──────────────────────────────────────────────────────────────
Handles transfer learning for custom object detection.

Features:
  - Captures training snapshots from live camera
  - Stores labeled images in training dataset
  - Fine-tunes YOLO model on custom classes
  - Real-time training progress tracking via Callbacks
  - Exports trained model for immediate use

Usage:
    trainer = CustomTrainer()
    trainer.capture_sample("my_mug", frame, bbox)  # Add training sample
    trainer.start_training("my_mug")               # Begin transfer learning
    trainer.get_progress()                         # Check status
"""

import os
import json
import time
import shutil
import threading
from pathlib import Path
from dataclasses import dataclass, field
from typing import Optional
import numpy as np
import cv2

import config


@dataclass
class TrainingJob:
    """Represents an active or completed training job."""
    job_id: str
    class_name: str
    status: str = "pending"  # pending, collecting, training, complete, failed
    samples_collected: int = 0
    samples_required: int = 50
    epochs_completed: int = 0
    epochs_total: int = 50
    loss: float = 0.0
    mAP: float = 0.0
    started_at: float = 0.0
    completed_at: float = 0.0
    error_message: str = ""
    model_path: str = ""
    

class CustomTrainer:
    """
    Manages custom object training with YOLO transfer learning.
    
    Workflow:
    1. User clicks "Train Custom Object" in dashboard
    2. User captures 20-50 snapshots of the object
    3. Background training starts automatically
    4. Model is exported and swapped in hot
    """
    
    def __init__(self, data_dir: str = "custom_training"):
        self._data_dir = Path(data_dir)
        self._data_dir.mkdir(exist_ok=True)
        
        self._jobs: dict[str, TrainingJob] = {}
        self._active_job: Optional[str] = None
        self._training_thread: Optional[threading.Thread] = None
        self._lock = threading.Lock()
        
        # Load any existing jobs
        self._load_jobs()
        
        print(f"[CustomTrainer] Initialized. Data dir: {self._data_dir}")
    
    def _load_jobs(self):
        """Load job history from disk."""
        jobs_file = self._data_dir / "jobs.json"
        if jobs_file.exists():
            try:
                with open(jobs_file) as f:
                    data = json.load(f)
                for job_id, job_data in data.items():
                    self._jobs[job_id] = TrainingJob(**job_data)
            except Exception as e:
                print(f"[CustomTrainer] Failed to load jobs: {e}")
    
    def _save_jobs(self):
        """Save job history to disk."""
        jobs_file = self._data_dir / "jobs.json"
        data = {}
        for job_id, job in self._jobs.items():
            data[job_id] = {
                "job_id": job.job_id,
                "class_name": job.class_name,
                "status": job.status,
                "samples_collected": job.samples_collected,
                "samples_required": job.samples_required,
                "epochs_completed": job.epochs_completed,
                "epochs_total": job.epochs_total,
                "loss": job.loss,
                "mAP": job.mAP,
                "started_at": job.started_at,
                "completed_at": job.completed_at,
                "error_message": job.error_message,
                "model_path": job.model_path,
            }
        try:
            with open(jobs_file, "w") as f:
                json.dump(data, f, indent=2)
        except Exception:
            pass
    
    def create_job(self, class_name: str, samples_required: int = 50) -> TrainingJob:
        """Create a new training job for a custom class."""
        job_id = f"{class_name}_{int(time.time())}"
        
        job = TrainingJob(
            job_id=job_id,
            class_name=class_name,
            status="collecting",
            samples_required=samples_required,
            started_at=time.time(),
        )
        
        # Create directories for this job
        job_dir = self._data_dir / job_id
        (job_dir / "images").mkdir(parents=True, exist_ok=True)
        (job_dir / "labels").mkdir(parents=True, exist_ok=True)
        
        with self._lock:
            self._jobs[job_id] = job
            self._active_job = job_id
            self._save_jobs()
        
        print(f"[CustomTrainer] Created job {job_id} for class '{class_name}'")
        return job
    
    def capture_sample(
        self, 
        frame: np.ndarray, 
        bbox: tuple[int, int, int, int],
        job_id: Optional[str] = None
    ) -> dict:
        """
        Capture a training sample from the current frame.
        """
        jid = job_id or self._active_job
        if not jid or jid not in self._jobs:
            return {"status": "error", "message": "No active training job"}
        
        job = self._jobs[jid]
        if job.status != "collecting":
            return {"status": "error", "message": f"Job status is {job.status}, not collecting"}
        
        # Save image
        job_dir = self._data_dir / jid
        img_path = job_dir / "images" / f"sample_{job.samples_collected:04d}.jpg"
        cv2.imwrite(str(img_path), frame)
        
        # Save YOLO format label (class_id, x_center, y_center, width, height) normalized
        x1, y1, x2, y2 = bbox
        h, w = frame.shape[:2]
        x_center = ((x1 + x2) / 2) / w
        y_center = ((y1 + y2) / 2) / h
        bbox_w = (x2 - x1) / w
        bbox_h = (y2 - y1) / h
        
        label_path = job_dir / "labels" / f"sample_{job.samples_collected:04d}.txt"
        with open(label_path, "w") as f:
            f.write(f"0 {x_center:.6f} {y_center:.6f} {bbox_w:.6f} {bbox_h:.6f}\n")
        
        job.samples_collected += 1
        self._save_jobs()
        
        # Auto-start training when we have enough samples
        if job.samples_collected >= job.samples_required:
            self.start_training(jid)
        
        return {
            "status": "ok",
            "samples": job.samples_collected,
            "required": job.samples_required,
            "progress": job.samples_collected / job.samples_required,
        }
    
    def start_training(self, job_id: Optional[str] = None) -> dict:
        """
        Start the transfer learning process in a background thread.
        """
        jid = job_id or self._active_job
        if not jid or jid not in self._jobs:
            return {"status": "error", "message": "No job found"}
        
        job = self._jobs[jid]
        
        if job.samples_collected < 10:
            return {"status": "error", "message": f"Need at least 10 samples, have {job.samples_collected}"}
        
        if self._training_thread and self._training_thread.is_alive():
            return {"status": "error", "message": "Training already in progress"}
        
        job.status = "training"
        self._save_jobs()
        
        self._training_thread = threading.Thread(
            target=self._run_training,
            args=(jid,),
            daemon=True
        )
        self._training_thread.start()
        
        return {"status": "training_started", "job_id": jid}
    
    def _run_training(self, job_id: str):
        """Background training worker."""
        job = self._jobs[job_id]
        job_dir = self._data_dir / job_id
        base_model = None
        results = None
        
        # Import pause event from main to free VRAM during training
        try:
            from main import yolo_pause_event
            has_pause = yolo_pause_event is not None
        except ImportError:
            yolo_pause_event = None
            has_pause = False
        
        try:
            print(f"[CustomTrainer] Starting transfer learning for {job.class_name}...")
            
            # Signal YOLO inference to pause and free VRAM
            if has_pause:
                print("[CustomTrainer] Pausing YOLO inference to free VRAM...")
                yolo_pause_event.set()
                time.sleep(2.0)  # Give adequate time for VRAM to be freed
            
            # Create YOLO dataset structure
            dataset_dir = job_dir / "dataset"
            train_images = dataset_dir / "images" / "train"
            train_labels = dataset_dir / "labels" / "train"
            val_images = dataset_dir / "images" / "val"
            val_labels = dataset_dir / "labels" / "val"
            
            for d in [train_images, train_labels, val_images, val_labels]:
                d.mkdir(parents=True, exist_ok=True)
            
            # Split samples 80/20 train/val
            all_samples = list((job_dir / "images").glob("*.jpg"))
            split_idx = int(len(all_samples) * 0.8)
            train_samples = all_samples[:split_idx]
            val_samples = all_samples[split_idx:]
            
            for img_path in train_samples:
                shutil.copy(img_path, train_images / img_path.name)
                label_path = job_dir / "labels" / img_path.with_suffix(".txt").name
                if label_path.exists():
                    shutil.copy(label_path, train_labels / label_path.name)
            
            for img_path in val_samples:
                shutil.copy(img_path, val_images / img_path.name)
                label_path = job_dir / "labels" / img_path.with_suffix(".txt").name
                if label_path.exists():
                    shutil.copy(label_path, val_labels / label_path.name)
            
            # CRITICAL FIX: Use .as_posix() so Windows backslashes don't break the YAML parser
            yaml_content = f"""
path: {dataset_dir.absolute().as_posix()}
train: images/train
val: images/val

names:
  0: {job.class_name}
"""
            yaml_path = dataset_dir / "dataset.yaml"
            with open(yaml_path, "w") as f:
                f.write(yaml_content)
            
            # Import YOLO and start training
            from ultralytics import YOLO
            
            # Load pretrained model
            base_model = YOLO(config.YOLO_MODEL)
            
            # CRITICAL FIX: PyTorch Callback to update progress in real-time
            def on_train_epoch_end(trainer_obj):
                job.epochs_completed = trainer_obj.epoch + 1
                if hasattr(trainer_obj, 'tloss') and trainer_obj.tloss is not None:
                    job.loss = float(trainer_obj.tloss[0])  # Box loss
                self._save_jobs()

            base_model.add_callback("on_train_epoch_end", on_train_epoch_end)
            
            # Fine-tune on custom data (Blocking call)
            results = base_model.train(
                data=str(yaml_path),
                epochs=job.epochs_total,
                imgsz=config.YOLO_IMG_SIZE,
                batch=8,
                patience=10,
                save=True,
                project=str(job_dir),
                name="trained",
                exist_ok=True,
                verbose=False,
            )
            
            # Update job status
            job.status = "complete"
            job.completed_at = time.time()
            job.model_path = str(job_dir / "trained" / "weights" / "best.pt")
            
            # Get final metrics if available
            if hasattr(results, "results_dict"):
                job.mAP = results.results_dict.get("metrics/mAP50(B)", 0.0)
            
            print(f"[CustomTrainer] Training complete! Model saved to {job.model_path}")
            
        except Exception as e:
            job.status = "failed"
            job.error_message = str(e)
            print(f"[CustomTrainer] Training failed: {e}")
        
        finally:
            # CRITICAL FIX: Manually purge the training model from VRAM 
            # BEFORE unpausing the inference worker, to prevent an OutOfMemory crash.
            if base_model is not None:
                del base_model
            if results is not None:
                del results
            
            try:
                import torch
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            except ImportError:
                pass
            
            # Resume YOLO inference
            if has_pause and yolo_pause_event is not None:
                print("[CustomTrainer] Resuming YOLO inference...")
                yolo_pause_event.clear()
            
            self._save_jobs()
    
    def get_progress(self, job_id: Optional[str] = None) -> dict:
        """Get the current status of a training job."""
        jid = job_id or self._active_job
        if not jid or jid not in self._jobs:
            return {"status": "error", "message": "No job found"}
        
        job = self._jobs[jid]
        
        progress = 0.0
        if job.status == "collecting":
            progress = job.samples_collected / max(job.samples_required, 1)
        elif job.status == "training":
            progress = 0.5 + (job.epochs_completed / max(job.epochs_total, 1)) * 0.5
        elif job.status == "complete":
            progress = 1.0
        
        eta_seconds = 0
        if job.status == "training" and job.epochs_completed > 0:
            elapsed = time.time() - job.started_at
            per_epoch = elapsed / job.epochs_completed
            remaining_epochs = job.epochs_total - job.epochs_completed
            eta_seconds = int(per_epoch * remaining_epochs)
        
        return {
            "job_id": job.job_id,
            "class_name": job.class_name,
            "status": job.status,
            "progress": round(progress, 3),
            "samples_collected": job.samples_collected,
            "samples_required": job.samples_required,
            "epochs_completed": job.epochs_completed,
            "epochs_total": job.epochs_total,
            "loss": round(job.loss, 4),
            "mAP": round(job.mAP, 4),
            "eta_seconds": eta_seconds,
            "model_path": job.model_path,
            "error_message": job.error_message,
        }
    
    def list_jobs(self) -> list[dict]:
        """List all training jobs."""
        return [self.get_progress(jid) for jid in self._jobs.keys()]
    
    def get_active_job_id(self) -> Optional[str]:
        """Get the currently active job ID."""
        return self._active_job


# Global trainer instance
_trainer: Optional[CustomTrainer] = None


def get_trainer() -> CustomTrainer:
    """Get or create the global trainer instance."""
    global _trainer
    if _trainer is None:
        _trainer = CustomTrainer()
    return _trainer
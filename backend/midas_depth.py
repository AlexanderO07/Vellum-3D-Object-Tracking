"""
MiDaS Depth Estimator
──────────────────────────────────────────────────────────────
Provides AI-based monocular depth estimation as a fallback when
iPhone LiDAR is not connected. Uses the MiDaS model from PyTorch Hub.

MiDaS outputs RELATIVE depth (not metric). This means:
  - Closer objects get higher values, farther objects get lower values
  - The scale is arbitrary and varies per frame
  - We apply a normalization + scale factor to approximate meters

This is less accurate than LiDAR (~±30cm vs ±1cm) but works with
ANY camera, making the tracker functional without an iPhone.

Models (auto-downloaded on first run):
  - MiDaS_small:  Fastest, ~15-25 FPS on CPU, good enough for tracking
  - DPT_Hybrid:   Medium, ~8-12 FPS on CPU, better accuracy
  - DPT_Large:    Slowest, ~3-6 FPS on CPU, best accuracy
"""

import numpy as np
import cv2
import torch
import time

import config


class MidasDepthEstimator:
    """
    Monocular depth estimation using MiDaS.
    Produces a depth map from a single RGB image.

    Usage:
        estimator = MidasDepthEstimator()
        depth_map = estimator.estimate(rgb_frame)
        # depth_map is (H, W) float32, values in approximate meters
    """

    def __init__(self, model_type: str | None = None):
        self._model_type = model_type or config.MIDAS_MODEL
        self._model: object = None  # type: ignore[assignment]
        self._transform: object = None  # type: ignore[assignment]
        self._fps: float = 0.0
        self._frame_count: int = 0
        self._last_fps_time: float = time.time()

        # Smart device selection
        if torch.cuda.is_available():
            self._device = torch.device("cuda")
        elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            self._device = torch.device("mps")
        else:
            self._device = torch.device("cpu")

        print(f"[MiDaS] Inference Device: {self._device}")
        self._load_model()

    def _load_model(self):
        """Download and load the MiDaS model from PyTorch Hub."""
        print(f"[MiDaS] Loading {self._model_type} model...")
        print(f"[MiDaS] Device: {self._device}")
        print(f"[MiDaS] (First run will download the model, ~30-100MB)")

        # Load model from PyTorch Hub (auto-downloads)
        self._model = torch.hub.load(
            "intel-isl/MiDaS",
            self._model_type,
            trust_repo=True,
        )
        self._model.to(self._device) # type: ignore
        self._model.eval() # pyright: ignore[reportAttributeAccessIssue]

        # Load the appropriate transform
        midas_transforms = torch.hub.load(
            "intel-isl/MiDaS",
            "transforms",
            trust_repo=True,
        )

        if self._model_type == "DPT_Large" or self._model_type == "DPT_Hybrid":
            self._transform = midas_transforms.dpt_transform # pyright: ignore[reportAttributeAccessIssue]
        else:
            self._transform = midas_transforms.small_transform # pyright: ignore[reportAttributeAccessIssue]

        # Warm up with a dummy frame
        dummy = np.zeros((480, 640, 3), dtype=np.uint8)
        self._run_inference(dummy)

        print(f"[MiDaS] Model loaded and warmed up!")

    def _run_inference(self, frame_bgr: np.ndarray) -> np.ndarray:
        """
        Run MiDaS on a single frame.

        Args:
            frame_bgr: BGR image (H, W, 3) uint8

        Returns:
            Raw MiDaS output (H, W) float32 — RELATIVE depth (not meters yet)
        """
        # MiDaS expects RGB
        frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)

        # Apply MiDaS transform (resize, normalize, to tensor)
        input_batch = self._transform(frame_rgb).to(self._device) # pyright: ignore[reportCallIssue]

        # Run inference
        with torch.no_grad():
            prediction = self._model(input_batch) # pyright: ignore[reportCallIssue]

            # Resize back to original resolution
            prediction = torch.nn.functional.interpolate(
                prediction.unsqueeze(1),
                size=frame_bgr.shape[:2],
                mode="bicubic",
                align_corners=False,
            ).squeeze()

        return prediction.cpu().numpy()

    def estimate(self, frame_bgr: np.ndarray) -> np.ndarray:
        """
        Estimate depth from a single BGR frame.

        Args:
            frame_bgr: BGR image (H, W, 3) uint8

        Returns:
            Depth map (H, W) float32, values in APPROXIMATE meters.
            Closer objects have SMALLER values (like LiDAR).
            Range is approximately 0.1 to DEPTH_MAX_RANGE meters.

        Note:
            MiDaS gives INVERSE relative depth (closer = higher value).
            We invert and normalize to approximate metric depth.
            This is NOT as accurate as LiDAR — treat as estimation.
        """
        # Get raw MiDaS output (inverse relative depth)
        raw_depth = self._run_inference(frame_bgr)

        # MiDaS outputs inverse depth: higher value = closer
        # We need to flip this so closer = smaller value (like LiDAR meters)

        # Normalize to 0-1 range
        d_min = raw_depth.min()
        d_max = raw_depth.max()
        if d_max - d_min > 1e-6:
            normalized = (raw_depth - d_min) / (d_max - d_min)
        else:
            normalized = np.zeros_like(raw_depth)

        # Invert: MiDaS high = close, we want high = far
        inverted = 1.0 - normalized

        # Scale to approximate meters
        # Map [0, 1] → [DEPTH_MIN_RANGE, DEPTH_MAX_RANGE]
        depth_meters = (
            inverted * (config.DEPTH_MAX_RANGE - config.DEPTH_MIN_RANGE)
            + config.DEPTH_MIN_RANGE
        )

        # Track FPS
        self._frame_count += 1
        now = time.time()
        elapsed = now - self._last_fps_time
        if elapsed >= 1.0:
            self._fps = self._frame_count / elapsed
            self._frame_count = 0
            self._last_fps_time = now

        return depth_meters.astype(np.float32)

    @property
    def fps(self) -> float:
        return self._fps

    @property
    def model_type(self) -> str:
        return self._model_type


# ── Quick test ──────────────────────────────────────────
if __name__ == "__main__":
    import sys

    estimator = MidasDepthEstimator()

    if len(sys.argv) > 1:
        # Test on an image
        img = cv2.imread(sys.argv[1])
        depth = estimator.estimate(img)
        print(f"Depth range: {depth.min():.2f}m - {depth.max():.2f}m")

        # Visualize
        depth_vis = np.clip(depth / config.DEPTH_MAX_RANGE, 0, 1)
        depth_vis = (depth_vis * 255).astype(np.uint8)
        depth_vis = cv2.applyColorMap(depth_vis, cv2.COLORMAP_TURBO)
        cv2.imshow("MiDaS Depth", depth_vis)
        cv2.imshow("Original", img)
        cv2.waitKey(0)
    else:
        # Test with webcam
        print("Testing MiDaS with webcam. Press 'q' to quit.")
        cap = cv2.VideoCapture(0)

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            depth = estimator.estimate(frame)

            # Visualize depth
            depth_vis = np.clip(depth / config.DEPTH_MAX_RANGE, 0, 1)
            depth_vis = (depth_vis * 255).astype(np.uint8)
            depth_vis = cv2.applyColorMap(depth_vis, cv2.COLORMAP_TURBO)

            # Show FPS
            cv2.putText(depth_vis, f"MiDaS FPS: {estimator.fps:.1f}",
                        (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

            cv2.imshow("RGB", frame)
            cv2.imshow("MiDaS Depth", depth_vis)

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

        cap.release()
        cv2.destroyAllWindows()
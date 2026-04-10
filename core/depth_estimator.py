"""
Depth Anything v2 — Async Depth Estimator
Runs the model in a background thread so it doesn't block the 30 FPS tracker.

The model gives relative per-pixel depth.
We fuse it with ArUco's absolute Z (tvec) to get proper cm values.

Usage:
    from depth_estimator import DepthEstimator
    de = DepthEstimator()
    de.start()
    ...
    depth_cm = de.sample_depth_cm(pixel_x, pixel_y, aruco_ref_pixel, aruco_ref_depth_cm)
    de.stop()
"""

import threading
import time
import numpy as np
from typing import Optional, Tuple


# Lazy import — only load torch/transformers when the class is first used
_pipeline = None
_pipe_lock = threading.Lock()


def _get_pipeline():
    global _pipeline
    if _pipeline is None:
        with _pipe_lock:
            if _pipeline is None:
                print("[Depth] Loading Depth Anything v2 model (first time may take 30–60s)...")
                try:
                    import torch
                    from transformers import pipeline as hf_pipeline

                    # NOTE: MPS (Apple Silicon GPU) cannot be initialized from a
                    # background thread on macOS Python 3.14 — causes fatal crash.
                    # CPU is stable and the Small model (~99MB) runs fine in background.
                    device = "cpu"
                    print(f"[Depth] Using device: {device}")
                    _pipeline = hf_pipeline(
                        task="depth-estimation",
                        model="depth-anything/Depth-Anything-V2-Small-hf",
                        device=device,
                    )
                    print("[Depth] ✓ Model loaded successfully.")
                except Exception as e:
                    print(f"[Depth] ✗ Failed to load model: {e}")
                    print("[Depth]   Falling back to ArUco-only distance.")
                    _pipeline = "UNAVAILABLE"
    return _pipeline


class DepthEstimator:
    """
    Runs Depth Anything v2 asynchronously.
    Call update_frame() every loop iteration.
    Call sample_depth_cm() to get depth-corrected distance.
    """

    def __init__(self, process_every_n_frames: int = 5):
        self._frame_counter = 0
        self._every_n = process_every_n_frames
        self._latest_depth_map: Optional[np.ndarray] = None   # H×W float32 relative
        self._latest_frame: Optional[np.ndarray] = None
        self._lock = threading.Lock()
        self._thread: Optional[threading.Thread] = None
        self._running = False
        self._ready = False          # True once first depth map computed

    def start(self):
        """Warm up the model and start the background thread."""
        self._running = True
        self._thread = threading.Thread(target=self._worker, daemon=True)
        self._thread.start()
        print("[Depth] Background estimator started.")

    def stop(self):
        self._running = False

    def update_frame(self, bgr_frame: np.ndarray):
        """Call this every tracker loop. Queues a frame for depth processing."""
        self._frame_counter += 1
        if self._frame_counter % self._every_n == 0:
            with self._lock:
                self._latest_frame = bgr_frame.copy()

    def get_depth_map(self) -> Optional[np.ndarray]:
        """Returns the latest relative depth map (H×W, float32) or None."""
        with self._lock:
            return self._latest_depth_map

    def sample_depth_cm(self,
                         query_px: Tuple[int, int],
                         ref_px: Tuple[int, int],
                         ref_depth_cm: float) -> Optional[float]:
        """
        Estimate absolute depth (cm) at `query_px` by scaling the relative
        depth map using a known reference point `ref_px` with known depth
        `ref_depth_cm` from ArUco tvec.

        Returns None if depth map not yet available.
        """
        depth_map = self.get_depth_map()
        if depth_map is None:
            return None

        h, w = depth_map.shape
        # Clamp pixel to valid range
        rx = max(0, min(ref_px[0], w - 1))
        ry = max(0, min(ref_px[1], h - 1))
        qx = max(0, min(query_px[0], w - 1))
        qy = max(0, min(query_px[1], h - 1))

        ref_rel = float(depth_map[ry, rx])
        if ref_rel < 1e-6:
            return None

        # Scale = known_cm / relative_value_at_reference
        scale = ref_depth_cm / ref_rel
        query_depth_cm = float(depth_map[qy, qx]) * scale
        return max(query_depth_cm, 0.0)

    def is_ready(self) -> bool:
        return self._ready

    # ── Internal ──────────────────────────────────────────────────────────────

    def _worker(self):
        """Background thread: keeps processing the latest queued frame."""
        pipe = _get_pipeline()
        if pipe == "UNAVAILABLE":
            self._running = False
            return

        import cv2
        from PIL import Image

        while self._running:
            with self._lock:
                frame = self._latest_frame
                self._latest_frame = None   # consume

            if frame is None:
                time.sleep(0.05)
                continue

            try:
                # Convert BGR → RGB PIL image
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                pil_img = Image.fromarray(rgb)

                # Run inference
                result = pipe(pil_img)
                depth_tensor = result["predicted_depth"]

                # Convert to numpy H×W float32
                import torch
                if isinstance(depth_tensor, torch.Tensor):
                    depth_np = depth_tensor.squeeze().cpu().numpy().astype(np.float32)
                else:
                    depth_np = np.array(depth_tensor, dtype=np.float32).squeeze()

                # Resize to match original frame size
                target_h, target_w = frame.shape[:2]
                if depth_np.shape != (target_h, target_w):
                    import cv2 as cv2_inner
                    depth_np = cv2_inner.resize(depth_np, (target_w, target_h),
                                                interpolation=cv2_inner.INTER_LINEAR)

                with self._lock:
                    self._latest_depth_map = depth_np
                self._ready = True

            except Exception as e:
                print(f"[Depth] Inference error: {e}")
                time.sleep(0.1)

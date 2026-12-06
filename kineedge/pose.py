"""MediaPipe Pose Landmarker adapter (CPU, VIDEO mode). One instance per stream."""
from __future__ import annotations

import os
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = Path(os.environ.get("KINEEDGE_POSE_MODEL", ROOT / "local_data" / "models" / "pose_landmarker_lite.task"))
MODEL_NAME = "MediaPipe Pose Landmarker Lite (float16)"
# Versioned download (not "latest") and its checksum; identical to the model used for benchmarks/results.json.
MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
             "pose_landmarker_lite/float16/1/pose_landmarker_lite.task")
MODEL_SHA256 = "59929e1d1ee95287735ddd833b19cf4ac46d29bc7afddbbf6753c459690d574a"


class PoseBackend:
    def __init__(self, model_path: Path = MODEL_PATH):
        import mediapipe as mp
        from mediapipe.tasks.python import BaseOptions, vision

        if not Path(model_path).is_file():
            raise FileNotFoundError(f"pose model missing: {model_path}")
        self._mp = mp
        self._model = vision.PoseLandmarker.create_from_options(vision.PoseLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(model_path)),
            running_mode=vision.RunningMode.VIDEO, num_poses=1))
        self._last_t = -1

    def infer(self, frame_bgr: np.ndarray, t_ms: int):
        """Return list of (x, y, visibility) in normalised image coordinates, or None."""
        if frame_bgr is None or frame_bgr.ndim != 3 or frame_bgr.shape[2] != 3:
            raise ValueError("expected a BGR image")
        t = int(t_ms)
        if t <= self._last_t:
            raise ValueError("timestamps must strictly increase")
        self._last_t = t
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        result = self._model.detect_for_video(self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=rgb), t)
        if not result.pose_landmarks:
            return None
        return [(float(p.x), float(p.y), float(p.visibility or 0.0)) for p in result.pose_landmarks[0]]

    def close(self):
        if self._model is not None:
            self._model.close()
            self._model = None

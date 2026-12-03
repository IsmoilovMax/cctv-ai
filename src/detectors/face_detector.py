"""YuNet yuz detektori (OpenCV)."""

import cv2
import numpy as np


class FaceDetector:

    def __init__(
        self,
        model_path,
        score_threshold=0.9,
        nms_threshold=0.3,
        top_k=5000,
    ):
        self.detector = cv2.FaceDetectorYN.create(
            str(model_path),
            "",
            (320, 320),
            score_threshold,
            nms_threshold,
            top_k,
        )

    def detect(self, frame):
        """Yuzlarni qaytaradi: (N, 15) massiv — [x, y, w, h, 5 ta landmark (x, y), score].

        Yuz topilmasa bo'sh massiv qaytadi.
        """
        height, width = frame.shape[:2]
        self.detector.setInputSize((width, height))

        _, faces = self.detector.detect(frame)
        return faces if faces is not None else np.empty((0, 15), dtype=np.float32)

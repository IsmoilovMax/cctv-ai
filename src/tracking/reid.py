"""ArcFace (MobileFaceNet) asosida yuz embedding'larini hisoblash."""

import cv2
import numpy as np
import openvino as ov

# 112x112 ArcFace kirishi uchun standart 5 nuqtali landmark shabloni
ARC_FACE_TEMPLATE = np.array(
    [
        [38.2946, 51.6963],
        [73.5318, 51.5014],
        [56.0252, 71.7366],
        [41.5493, 92.3655],
        [70.7299, 92.2041],
    ],
    dtype=np.float32,
)

INPUT_SIZE = 112


class ReID:

    def __init__(self, model_path, device="CPU"):
        core = ov.Core()
        self.compiled_model = core.compile_model(core.read_model(str(model_path)), device)
        self.input_layer = self.compiled_model.input(0)
        self.output_layer = self.compiled_model.output(0)

    def align(self, frame, face):
        """YuNet landmark'lari bo'yicha yuzni 112x112 shablonga tekislaydi."""
        landmarks = np.asarray(face[4:14], dtype=np.float32).reshape(5, 2)

        matrix, _ = cv2.estimateAffinePartial2D(landmarks, ARC_FACE_TEMPLATE, method=cv2.LMEDS)
        if matrix is None:
            return None

        return cv2.warpAffine(frame, matrix, (INPUT_SIZE, INPUT_SIZE), borderValue=0)

    def get_embedding(self, frame, face):
        """L2-normallashtirilgan 512 o'lchamli embedding yoki None."""
        aligned = self.align(frame, face)
        if aligned is None:
            return None

        blob = cv2.cvtColor(aligned, cv2.COLOR_BGR2RGB).astype(np.float32)
        blob = ((blob - 127.5) / 127.5).transpose(2, 0, 1)[None, ...]

        embedding = self.compiled_model({self.input_layer: blob})[self.output_layer][0]

        norm = np.linalg.norm(embedding)
        return embedding / norm if norm > 0 else None

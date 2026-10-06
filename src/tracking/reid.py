import cv2
import numpy as np
import openvino as ov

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


class ReID:

    def __init__(self, model_path):

        core = ov.Core()

        model = core.read_model(model_path)

        self.compiled_model = core.compile_model(
            model,
            "CPU",
        )

        self.input_layer = self.compiled_model.input(0)

        self.output_layer = self.compiled_model.output(0)

    def get_embedding(
        self,
        frame,
        face,
    ):

        landmarks = np.array(
            [
                face[4:6],
                face[6:8],
                face[8:10],
                face[10:12],
                face[12:14],
            ],
            dtype=np.float32,
        )

        matrix, _ = cv2.estimateAffinePartial2D(
            landmarks,
            ARC_FACE_TEMPLATE,
            method=cv2.LMEDS,
        )

        if matrix is None:
            return None

        aligned_face = cv2.warpAffine(
            frame,
            matrix,
            (112, 112),
            borderValue=0,
        )

        aligned_face = cv2.cvtColor(
            aligned_face,
            cv2.COLOR_BGR2RGB,
        )

        aligned_face = aligned_face.astype(np.float32)

        aligned_face = (aligned_face - 127.5) / 127.5

        aligned_face = aligned_face.transpose(
            2,
            0,
            1,
        )

        aligned_face = aligned_face[None, ...]

        result = self.compiled_model({self.input_layer: aligned_face})

        embedding = result[self.output_layer][0]

        norm = np.linalg.norm(embedding)

        if norm == 0:
            return None

        embedding = embedding / norm

        return embedding

    def similarity(
        self,
        embedding_a,
        embedding_b,
    ):

        return float(
            np.dot(
                embedding_a,
                embedding_b,
            )
        )

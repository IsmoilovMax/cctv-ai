import cv2
import numpy as np
import openvino as ov

FACE_MODEL = "models/face_detection_yunet_2026may.onnx"
REID_MODEL = "models/w600k_mbf.onnx"
VIDEO_PATH = "videos/face-demographics-walking.mp4"

SAMPLE_EVERY = 5

SAME_IOU_THRESHOLD = 0.1

MIN_FACE_SIZE = 40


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


# =========================================================
# Face detector
# =========================================================

detector = cv2.FaceDetectorYN.create(
    FACE_MODEL,
    "",
    (320, 320),
    0.9,
    0.3,
    5000,
)


# =========================================================
# ReID model
# =========================================================

core = ov.Core()

model = core.read_model(REID_MODEL)

compiled_model = core.compile_model(
    model,
    "CPU",
)

input_layer = compiled_model.input(0)
output_layer = compiled_model.output(0)


# =========================================================
# IoU
# =========================================================


def calculate_iou(box1, box2):

    x1, y1, w1, h1 = box1
    x2, y2, w2, h2 = box2

    xa = max(x1, x2)
    ya = max(y1, y2)

    xb = min(
        x1 + w1,
        x2 + w2,
    )

    yb = min(
        y1 + h1,
        y2 + h2,
    )

    intersection_w = max(
        0,
        xb - xa,
    )

    intersection_h = max(
        0,
        yb - ya,
    )

    intersection = intersection_w * intersection_h

    area1 = w1 * h1
    area2 = w2 * h2

    union = area1 + area2 - intersection

    if union <= 0:
        return 0.0

    return intersection / union


# =========================================================
# ReID embedding
# =========================================================


def get_embedding(frame, face):

    x, y, w, h = face[:4].astype(int)

    if w < MIN_FACE_SIZE or h < MIN_FACE_SIZE:
        return None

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

    result = compiled_model({input_layer: aligned_face})

    embedding = result[output_layer][0]

    norm = np.linalg.norm(embedding)

    if norm == 0:
        return None

    return embedding / norm


# =========================================================
# Cosine similarity
# =========================================================


def cosine_similarity(
    embedding_a,
    embedding_b,
):
    return float(
        np.dot(
            embedding_a,
            embedding_b,
        )
    )


# =========================================================
# Match current faces with previous frame
# =========================================================


def match_faces(
    previous_faces,
    current_faces,
):

    matches = []

    used_previous = set()

    candidates = []

    for current_index, current in enumerate(current_faces):

        for previous_index, previous in enumerate(previous_faces):

            iou = calculate_iou(
                current["bbox"],
                previous["bbox"],
            )

            if iou >= SAME_IOU_THRESHOLD:

                candidates.append(
                    (
                        iou,
                        previous_index,
                        current_index,
                    )
                )

    candidates.sort(reverse=True)

    for (
        iou,
        previous_index,
        current_index,
    ) in candidates:

        if previous_index in used_previous:
            continue

        matches.append(
            (
                previous_index,
                current_index,
                iou,
            )
        )

        used_previous.add(previous_index)

    return matches


# =========================================================
# Video
# =========================================================

cap = cv2.VideoCapture(VIDEO_PATH)

if not cap.isOpened():
    raise RuntimeError("Video could not be opened")


previous_faces = None

same_scores = []
different_scores = []

frame_number = 0


# =========================================================
# Main loop
# =========================================================

while True:

    ret, frame = cap.read()

    if not ret:
        break

    frame_number += 1

    if frame_number % SAMPLE_EVERY != 0:
        continue

    height, width = frame.shape[:2]

    detector.setInputSize((width, height))

    _, faces = detector.detect(frame)

    current_faces = []

    if faces is not None:

        for face in faces:

            embedding = get_embedding(
                frame,
                face,
            )

            if embedding is None:
                continue

            bbox = tuple(face[:4].astype(int))

            current_faces.append(
                {
                    "bbox": bbox,
                    "embedding": embedding,
                }
            )

    if not current_faces:
        previous_faces = None
        continue

    # =====================================================
    # SAME PERSON
    #
    # Only compare faces that are spatially connected
    # between consecutive sampled frames.
    # =====================================================

    if previous_faces is not None:

        matches = match_faces(
            previous_faces,
            current_faces,
        )

        for (
            previous_index,
            current_index,
            iou,
        ) in matches:

            old_embedding = previous_faces[previous_index]["embedding"]

            new_embedding = current_faces[current_index]["embedding"]

            score = cosine_similarity(
                old_embedding,
                new_embedding,
            )

            same_scores.append(score)

    # =====================================================
    # DIFFERENT PERSON
    #
    # Faces inside the same frame are definitely
    # different people.
    # =====================================================

    if len(current_faces) >= 2:

        for i in range(len(current_faces)):

            for j in range(i + 1, len(current_faces)):

                embedding_a = current_faces[i]["embedding"]

                embedding_b = current_faces[j]["embedding"]

                score = cosine_similarity(
                    embedding_a,
                    embedding_b,
                )

                different_scores.append(score)

    previous_faces = current_faces

    # =====================================================
    # Progress
    # =====================================================

    if frame_number % 100 == 0:

        print(
            f"Frame {frame_number} | "
            f"Faces: {len(current_faces)} | "
            f"Same: {len(same_scores)} | "
            f"Different: {len(different_scores)}"
        )


cap.release()


# =========================================================
# Statistics helper
# =========================================================


def print_statistics(
    title,
    values,
):

    if not values:

        print()
        print(title)
        print("No data")

        return

    values = np.array(
        values,
        dtype=np.float32,
    )

    print()
    print(title)

    print(f"Count  : {len(values)}")

    print(f"Min    : {values.min():.4f}")

    print(f"5%     : {np.percentile(values, 5):.4f}")

    print(f"10%    : {np.percentile(values, 10):.4f}")

    print(f"25%    : {np.percentile(values, 25):.4f}")

    print(f"Median : {np.median(values):.4f}")

    print(f"Mean   : {values.mean():.4f}")

    print(f"75%    : {np.percentile(values, 75):.4f}")

    print(f"90%    : {np.percentile(values, 90):.4f}")

    print(f"95%    : {np.percentile(values, 95):.4f}")

    print(f"Max    : {values.max():.4f}")


# =========================================================
# Results
# =========================================================

print()

print("=" * 60)
print("CONTROLLED REID TEST")
print("=" * 60)

print_statistics(
    "SAME PERSON",
    same_scores,
)

print_statistics(
    "DIFFERENT PERSON",
    different_scores,
)

print()
print("=" * 60)
print("REID TEST FINISHED")
print("=" * 60)

"""CCTV tahlil pipeline'i: yuz -> ReID -> tracking -> yosh/jins, pose -> yiqilish."""

import time
from dataclasses import dataclass

import numpy as np
from ultralytics import YOLO
from ultralytics.engine.results import Results

import config
from detectors.age_gender import AgeGender
from detectors.face_detector import FaceDetector
from detectors.fall_detector import FallDetector
from detectors.pose import run_pose
from tracking.reid import ReID
from tracking.tracker import Track, Tracker

STAGES = ["Face", "ReID", "Tracking", "Age/Gender", "Pose", "Fall"]


@dataclass
class Person:
    """Pose model aniqlagan odam va uning yiqilish holati."""

    id: int
    bbox: tuple
    is_fallen: bool


@dataclass
class FrameResult:
    faces: list[Track]
    persons: list[Person]
    pose_result: Results
    timings: dict[str, float]

    @property
    def any_fall(self):
        return any(person.is_fallen for person in self.persons)


class Pipeline:

    def __init__(self, device="cpu"):
        self.device = device

        self.face_detector = FaceDetector(config.FACE_MODEL)
        self.reid = ReID(config.REID_MODEL)
        self.age_gender = AgeGender(config.AGE_GENDER_MODEL, min_samples=config.MIN_AGE_SAMPLES)
        self.pose_model = YOLO(str(config.POSE_MODEL))

        self.face_tracker = Tracker(
            iou_threshold=config.IOU_THRESHOLD,
            track_timeout=config.TRACK_TIMEOUT,
            reid_timeout=config.REID_TIMEOUT,
            reid_threshold=config.REID_THRESHOLD,
            reid_near_threshold=config.REID_NEAR_THRESHOLD,
            near_distance=config.REID_NEAR_DISTANCE,
        )
        # Pose bbox'lari uchun alohida tracker: har bir odamga o'z FallDetector'i
        self.person_tracker = Tracker(
            iou_threshold=config.IOU_THRESHOLD,
            track_timeout=config.TRACK_TIMEOUT,
        )
        self.fall_detectors: dict[int, FallDetector] = {}

    def warmup(self, frame):
        """Birinchi chaqiruvdagi sekinlik o'lchovlarga ta'sir qilmasligi uchun."""
        run_pose(self.pose_model, frame, device=self.device)

    def process(self, frame, now):
        """Bitta kadrni qayta ishlaydi. `now` — kadr vaqti (sekund)."""
        timings = {}

        start = time.perf_counter()
        faces = self.face_detector.detect(frame)
        timings["Face"] = _elapsed_ms(start)

        start = time.perf_counter()
        detections = self._face_detections(frame, faces)
        timings["ReID"] = _elapsed_ms(start)

        start = time.perf_counter()
        visible_faces = self.face_tracker.update(detections, now)
        timings["Tracking"] = _elapsed_ms(start)

        start = time.perf_counter()
        self._analyze_age_gender(frame, visible_faces, detections, now)
        timings["Age/Gender"] = _elapsed_ms(start)

        start = time.perf_counter()
        pose_result = run_pose(self.pose_model, frame, device=self.device, conf=config.POSE_CONFIDENCE)
        timings["Pose"] = _elapsed_ms(start)

        start = time.perf_counter()
        persons = self._detect_falls(pose_result, now)
        timings["Fall"] = _elapsed_ms(start)

        return FrameResult(visible_faces, persons, pose_result, timings)

    def _face_detections(self, frame, faces):
        height, width = frame.shape[:2]
        detections = []

        for face in faces:
            x, y, w, h = face[:4]
            x1, y1 = max(0, int(x)), max(0, int(y))
            x2, y2 = min(width, int(x + w)), min(height, int(y + h))
            if x2 <= x1 or y2 <= y1:
                continue

            detections.append(
                {
                    "bbox": (x1, y1, x2 - x1, y2 - y1),
                    "embedding": self.reid.get_embedding(frame, face),
                    "quality": face_quality(face),
                }
            )

        return detections

    def _analyze_age_gender(self, frame, tracks, detections, now):
        for track, detection in zip(tracks, detections):
            if now - track.last_analysis < config.ANALYZE_INTERVAL:
                continue

            # Sifatsiz kadr (kichik, xira yoki yon tomondan) — keyingi kadrni kutamiz
            if detection["quality"] < config.MIN_FACE_QUALITY:
                continue

            track.age, track.gender = self.age_gender.predict(
                frame,
                track.bbox,
                track.id,
                weight=detection["quality"],
            )
            track.last_analysis = now

        self.age_gender.keep_only(self.face_tracker.known_ids)

    def _detect_falls(self, pose_result: Results, now):
        if pose_result.keypoints is None or pose_result.boxes is None or len(pose_result.boxes) == 0:
            self.person_tracker.update([], now)
            self._cleanup_fall_detectors()
            return []

        boxes = np.asarray(pose_result.boxes.cpu().numpy().xywh)
        pose_keypoints = pose_result.keypoints.cpu().numpy()
        keypoints = np.asarray(pose_keypoints.xy)
        confidences = pose_keypoints.conf
        confidences = np.asarray(confidences) if confidences is not None else [None] * len(keypoints)

        detections = []
        for (cx, cy, w, h), kpts, conf in zip(boxes, keypoints, confidences):
            bbox = (int(cx - w / 2), int(cy - h / 2), int(w), int(h))
            detections.append({"bbox": bbox, "keypoints": kpts, "confidences": conf})

        tracks = self.person_tracker.update(detections, now)

        persons = []
        for track, detection in zip(tracks, detections):
            detector = self.fall_detectors.get(track.id)
            if detector is None:
                detector = FallDetector(min_confidence=config.KEYPOINT_CONFIDENCE)
                self.fall_detectors[track.id] = detector

            is_fallen = detector.update(detection["keypoints"], detection["confidences"])
            persons.append(Person(track.id, track.bbox, is_fallen))

        self._cleanup_fall_detectors()
        return persons

    def _cleanup_fall_detectors(self):
        for track_id in self.fall_detectors.keys() - self.person_tracker.tracks.keys():
            del self.fall_detectors[track_id]

    def all_faces(self):
        """Hozirgacha ko'rilgan barcha yuz track'lari (faol va yo'qolgan)."""
        lost = {track_id: track for track_id, (track, _) in self.face_tracker.lost_tracks.items()}
        return {**lost, **self.face_tracker.tracks}


def face_quality(face):
    """Yuz sifati 0..1: detektor ishonchi x o'lcham x old tomondan ko'rinish.

    face: YuNet qatori [x, y, w, h, o'ng ko'z, chap ko'z, burun, og'iz (2 nuqta), score].
    """
    w, h = face[2], face[3]
    if min(w, h) < config.MIN_FACE_SIZE:
        return 0.0

    # Kichik yuzlarda model juda shovqinli, shuning uchun vazn kvadratik kamayadi
    size = min(1.0, min(w, h) / config.GOOD_FACE_SIZE) ** 2

    right_eye_x, left_eye_x, nose_x = face[4], face[6], face[8]
    eye_distance = abs(left_eye_x - right_eye_x)
    if eye_distance <= 0:
        return 0.0

    # Burun ko'zlar o'rtasidan qancha siljigan: 0 — to'g'ri, ~0.5 — profil
    yaw = abs(nose_x - (left_eye_x + right_eye_x) / 2) / eye_distance
    frontal = max(0.0, 1.0 - 2.0 * yaw)

    return float(face[14] * size * frontal)


def _elapsed_ms(start):
    return (time.perf_counter() - start) * 1000

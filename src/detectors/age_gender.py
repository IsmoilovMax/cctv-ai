"""InsightFace genderage modeli orqali yosh va jinsni aniqlash (OpenVINO)."""

from collections import deque
from dataclasses import dataclass

import cv2
import numpy as np
import openvino as ov

INPUT_SIZE = 96

# Yuz atrofidan qancha kengroq soha olinadi
CROP_MARGIN = 1.5


@dataclass
class _History:
    ages: deque
    genders: deque
    weights: deque
    shown_age: float | None = None


def weighted_median(values, weights):
    order = np.argsort(values)
    values = np.asarray(values, dtype=np.float64)[order]
    cumulative = np.cumsum(np.asarray(weights, dtype=np.float64)[order])
    return float(values[np.searchsorted(cumulative, cumulative[-1] / 2)])


class AgeGender:
    """Yosh/jins bashorati va har bir ID bo'yicha barqaror natija.

    - Har bir bashorat ko'zgu (flip) tasviri bilan o'rtachalanadi.
    - ID tarixidagi natijalar yuz sifati bo'yicha vaznli median bilan birlashtiriladi.
    - Ekrandagi yosh faqat baho `display_tolerance` yildan ko'proq siljiganda o'zgaradi.
    - `min_samples` ta o'lchov to'planmaguncha natija (None, None) bo'ladi.
    """

    def __init__(
        self,
        model_path,
        history_size=100,
        display_tolerance=1.5,
        min_samples=1,
        device="CPU",
    ):
        core = ov.Core()
        self.compiled_model = core.compile_model(core.read_model(str(model_path)), device)
        self.input_layer = self.compiled_model.input(0)
        self.output_layer = self.compiled_model.output("fc1")

        self.history_size = history_size
        self.display_tolerance = display_tolerance
        self.min_samples = min_samples
        self.histories: dict[int, _History] = {}

    def preprocess(self, frame, bbox):
        """Yuzni markazga olib, 96x96 o'lchamga keltiradi (HWC, RGB, float32)."""
        x, y, w, h = bbox
        cx, cy = x + w / 2, y + h / 2
        scale = INPUT_SIZE / (max(w, h) * CROP_MARGIN)

        matrix = np.array(
            [
                [scale, 0, INPUT_SIZE / 2 - cx * scale],
                [0, scale, INPUT_SIZE / 2 - cy * scale],
            ],
            dtype=np.float32,
        )

        face = cv2.warpAffine(frame, matrix, (INPUT_SIZE, INPUT_SIZE), borderValue=0.0)
        return cv2.cvtColor(face, cv2.COLOR_BGR2RGB).astype(np.float32)

    def _infer(self, face):
        blob = face.transpose(2, 0, 1)[None, ...]
        return self.compiled_model({self.input_layer: blob})[self.output_layer][0]

    def predict_raw(self, frame, bbox):
        """Bitta kadr uchun (age, gender). Asl va ko'zgu tasvir natijasi o'rtachalanadi."""
        face = self.preprocess(frame, bbox)
        output = (self._infer(face) + self._infer(np.ascontiguousarray(face[:, ::-1]))) / 2

        gender = "Female" if np.argmax(output[:2]) == 0 else "Male"
        age = float(output[2]) * 100
        return age, gender

    def predict(self, frame, bbox, track_id=None, weight=1.0):
        """(age, gender) qaytaradi.

        track_id berilsa, natija shu ID tarixi bilan birlashtirilib barqaror qiymat qaytadi.
        weight — shu kadrdagi yuz sifati (0..1).
        """
        age, gender = self.predict_raw(frame, bbox)

        if track_id is None:
            return age, gender

        return self._aggregate(track_id, age, gender, weight)

    def _aggregate(self, track_id, age, gender, weight):
        history = self.histories.get(track_id)
        if history is None:
            history = _History(
                ages=deque(maxlen=self.history_size),
                genders=deque(maxlen=self.history_size),
                weights=deque(maxlen=self.history_size),
            )
            self.histories[track_id] = history

        history.ages.append(age)
        history.genders.append(gender)
        history.weights.append(max(weight, 1e-3))

        if len(history.ages) < self.min_samples:
            return None, None

        estimate = weighted_median(history.ages, history.weights)

        # Histerezis: kichik o'zgarishlarda ekrandagi qiymat qimirlamaydi
        if history.shown_age is None or abs(estimate - history.shown_age) > self.display_tolerance:
            history.shown_age = estimate

        male_weight = sum(w for g, w in zip(history.genders, history.weights) if g == "Male")
        gender = "Male" if male_weight >= sum(history.weights) / 2 else "Female"

        return history.shown_age, gender

    def keep_only(self, track_ids):
        """Berilgan ID'lardan boshqa barcha tarixlarni o'chiradi."""
        for track_id in self.histories.keys() - set(track_ids):
            del self.histories[track_id]

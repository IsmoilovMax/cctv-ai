"""Pose keypoint'lari asosida qoidaga asoslangan yiqilish detektori (bitta odam uchun)."""

import math
from collections import deque

import numpy as np

# COCO keypoint indekslari
LEFT_SHOULDER, RIGHT_SHOULDER = 5, 6
LEFT_HIP, RIGHT_HIP = 11, 12


class FallDetector:
    """Bitta odamning yiqilish holatini kuzatadi.

    Yiqilish: tana gorizontalga yaqin (burchak >= fall_angle) VA
    (burchak tez o'zgargan YOKI tana kengligi balandligidan katta).

    Tiklanish: odam `recovery_frames` kadr davomida tik turgan bo'lsa (torso
    vertikal VA tana balandligi yiqilishdan oldingisining kamida
    `recovery_height` qismi), holat qaytadan NORMAL bo'ladi. Polda tik
    o'tirish tiklanish hisoblanmaydi.
    """

    def __init__(
        self,
        fall_angle=45.0,
        horizontal_ratio=1.2,
        rapid_change=20.0,
        recovery_frames=15,
        recovery_height=0.75,
        min_confidence=0.3,
        history_size=10,
    ):
        self.fall_angle = fall_angle
        self.horizontal_ratio = horizontal_ratio
        self.rapid_change = rapid_change
        self.recovery_frames = recovery_frames
        self.recovery_height = recovery_height
        self.min_confidence = min_confidence

        self.angle_history = deque(maxlen=history_size)
        self.height_history = deque(maxlen=history_size * 3)
        self.standing_height = 0.0
        self.upright_frames = 0
        self.is_fallen = False

        self.angle = 0.0
        self.ratio = 0.0

    def _valid_mask(self, keypoints, confidences):
        mask = (keypoints[:, 0] > 0) & (keypoints[:, 1] > 0)
        if confidences is not None:
            mask &= confidences >= self.min_confidence
        return mask

    @staticmethod
    def body_angle(keypoints, valid):
        """Yelka markazi -> son markazi chizig'ining vertikaldan og'ishi (gradus).

        Torso nuqtalari ko'rinmasa None qaytaradi.
        """
        torso = [LEFT_SHOULDER, RIGHT_SHOULDER, LEFT_HIP, RIGHT_HIP]
        if not all(valid[i] for i in torso):
            return None

        shoulder = (keypoints[LEFT_SHOULDER] + keypoints[RIGHT_SHOULDER]) / 2
        hip = (keypoints[LEFT_HIP] + keypoints[RIGHT_HIP]) / 2
        dx, dy = hip - shoulder

        return math.degrees(math.atan2(abs(dx), abs(dy)))

    @staticmethod
    def body_extent(keypoints, valid):
        """Ko'rinadigan keypoint'lar qamrab olgan sohaning (eni, bo'yi)."""
        points = keypoints[valid]
        if len(points) < 2:
            return 0.0, 0.0
        return float(np.ptp(points[:, 0])), float(np.ptp(points[:, 1]))

    def update(self, keypoints, confidences=None):
        """Yangi kadr keypoint'larini qayta ishlaydi va yiqilish holatini qaytaradi.

        keypoints: (17, 2) massiv, confidences: (17,) massiv yoki None.
        """
        keypoints = np.asarray(keypoints, dtype=np.float32)
        if confidences is not None:
            confidences = np.asarray(confidences, dtype=np.float32)

        valid = self._valid_mask(keypoints, confidences)
        angle = self.body_angle(keypoints, valid)

        # Torso ko'rinmasa — oldingi holatni saqlaymiz
        if angle is None:
            return self.is_fallen

        width, height = self.body_extent(keypoints, valid)
        self.angle = angle
        self.ratio = width / height if height > 0 else 0.0
        self.angle_history.append(angle)

        is_horizontal = angle >= self.fall_angle

        if self.is_fallen:
            is_standing = not is_horizontal and height >= self.standing_height * self.recovery_height
            self.upright_frames = self.upright_frames + 1 if is_standing else 0
            if self.upright_frames >= self.recovery_frames:
                self.reset()
            return self.is_fallen

        self.height_history.append(height)

        if len(self.angle_history) < 3:
            return False

        rapid_change = angle - self.angle_history[-3] >= self.rapid_change
        wide_body = self.ratio >= self.horizontal_ratio

        if is_horizontal and (rapid_change or wide_body):
            self.is_fallen = True
            self.upright_frames = 0
            self.standing_height = max(self.height_history)

        return self.is_fallen

    def reset(self):
        self.is_fallen = False
        self.upright_frames = 0
        self.standing_height = 0.0
        self.angle_history.clear()
        self.height_history.clear()

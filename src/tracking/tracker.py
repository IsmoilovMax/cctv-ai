"""IoU + ReID asosidagi oddiy multi-object tracker."""

from dataclasses import dataclass, field

import numpy as np


@dataclass
class Track:
    id: int
    bbox: tuple
    last_seen: float
    embedding: np.ndarray | None = None
    embedding_quality: float = -1.0
    age: float | None = None
    gender: str | None = None
    last_analysis: float = field(default=float("-inf"))


def iou(box_a, box_b):
    """(x, y, w, h) formatidagi ikki bbox uchun Intersection over Union."""
    xa, ya, wa, ha = box_a
    xb, yb, wb, hb = box_b

    inter_w = max(0, min(xa + wa, xb + wb) - max(xa, xb))
    inter_h = max(0, min(ya + ha, yb + hb) - max(ya, yb))
    intersection = inter_w * inter_h

    union = wa * ha + wb * hb - intersection
    return intersection / union if union > 0 else 0.0


def center_distance(box_a, box_b):
    """Ikki bbox markazlari orasidagi masofa, bbox o'lchamiga nisbatan."""
    xa, ya, wa, ha = box_a
    xb, yb, wb, hb = box_b

    distance = np.hypot((xa + wa / 2) - (xb + wb / 2), (ya + ha / 2) - (yb + hb / 2))
    size = max(wa, ha, wb, hb, 1)
    return distance / size


class Tracker:
    """Detection'larni track'larga bog'laydi.

    Tartib:
      1. Faol track'lar bilan IoU bo'yicha global greedy matching.
      2. Qolgan detection'lar embedding bo'yicha (ReID) shu kadrda bog'lanmagan
         faol track'lar va yo'qolgan track'lar bilan solishtiriladi. Yaqin joydagi
         faol track uchun pastroq chegara (`reid_near_threshold`) ishlatiladi.
      3. Hech narsaga mos kelmasa — yangi ID.

    Vaqt tashqaridan (`now`) beriladi, shuning uchun natija video tezligiga
    emas, kadr vaqtiga bog'liq.
    """

    def __init__(
        self,
        iou_threshold=0.25,
        track_timeout=3.0,
        reid_timeout=600.0,
        reid_threshold=0.55,
        reid_near_threshold=0.45,
        near_distance=3.0,
    ):
        self.iou_threshold = iou_threshold
        self.track_timeout = track_timeout
        self.reid_timeout = reid_timeout
        self.reid_threshold = reid_threshold
        self.reid_near_threshold = reid_near_threshold
        self.near_distance = near_distance

        self.tracks: dict[int, Track] = {}
        self.lost_tracks: dict[int, tuple[Track, float]] = {}
        self.next_track_id = 1

    @property
    def known_ids(self):
        """Hali tiklanishi mumkin bo'lgan barcha ID'lar (faol + yo'qolgan)."""
        return self.tracks.keys() | self.lost_tracks.keys()

    def update(self, detections, now):
        """Track'larni yangilaydi.

        detections: [{"bbox": (x, y, w, h), "embedding": np.ndarray | None, "quality": float}, ...]
        Qaytaradi: har bir detection'ga mos Track (detections bilan bir xil tartibda).
        """
        assigned = self._match_by_iou(detections, now)
        assigned.update(self._match_by_reid(detections, assigned, now))

        for det_index, detection in enumerate(detections):
            if det_index not in assigned:
                assigned[det_index] = self._create_track(detection, now)

        self._expire(now)
        return [assigned[i] for i in range(len(detections))]

    def _match_by_iou(self, detections, now):
        pairs = []
        for det_index, detection in enumerate(detections):
            for track_id, track in self.tracks.items():
                score = iou(detection["bbox"], track.bbox)
                if score >= self.iou_threshold:
                    pairs.append((score, det_index, track_id))

        assigned = {}
        used_tracks = set()

        for _, det_index, track_id in sorted(pairs, reverse=True):
            if det_index in assigned or track_id in used_tracks:
                continue

            track = self.tracks[track_id]
            self._apply(track, detections[det_index], now)
            assigned[det_index] = track
            used_tracks.add(track_id)

        return assigned

    def _match_by_reid(self, detections, already_assigned, now):
        matched_ids = {track.id for track in already_assigned.values()}
        free_active = [
            (t, t.embedding) for t in self.tracks.values() if t.id not in matched_ids and t.embedding is not None
        ]
        lost = [(t, t.embedding) for t, _ in self.lost_tracks.values() if t.embedding is not None]

        pairs = []
        for det_index, detection in enumerate(detections):
            embedding = detection.get("embedding")
            if det_index in already_assigned or embedding is None:
                continue

            for track, track_embedding in free_active:
                similarity = float(np.dot(embedding, track_embedding))
                is_near = center_distance(detection["bbox"], track.bbox) <= self.near_distance
                threshold = self.reid_near_threshold if is_near else self.reid_threshold
                if similarity >= threshold:
                    pairs.append((similarity, det_index, track.id))

            for track, track_embedding in lost:
                similarity = float(np.dot(embedding, track_embedding))
                if similarity >= self.reid_threshold:
                    pairs.append((similarity, det_index, track.id))

        assigned = {}
        used_tracks = set()

        for _, det_index, track_id in sorted(pairs, reverse=True):
            if det_index in assigned or track_id in used_tracks:
                continue

            if track_id in self.lost_tracks:
                track, _ = self.lost_tracks.pop(track_id)
                self.tracks[track_id] = track
            else:
                track = self.tracks[track_id]

            self._apply(track, detections[det_index], now)
            assigned[det_index] = track
            used_tracks.add(track_id)

        return assigned

    def _create_track(self, detection, now):
        track = Track(id=self.next_track_id, bbox=detection["bbox"], last_seen=now)
        self._apply(track, detection, now)
        self.tracks[track.id] = track
        self.next_track_id += 1
        return track

    @staticmethod
    def _apply(track, detection, now):
        track.bbox = detection["bbox"]
        track.last_seen = now

        # ReID uchun eng sifatli yuzning embedding'i saqlanadi
        embedding = detection.get("embedding")
        quality = detection.get("quality", 1.0)
        if embedding is not None and quality >= track.embedding_quality:
            track.embedding = embedding
            track.embedding_quality = quality

    def _expire(self, now):
        for track_id in [t for t, track in self.tracks.items() if now - track.last_seen > self.track_timeout]:
            track = self.tracks.pop(track_id)
            # Embedding'siz track'ni ReID bilan tiklab bo'lmaydi
            if track.embedding is not None:
                self.lost_tracks[track_id] = (track, now)

        for track_id in [t for t, (_, lost_at) in self.lost_tracks.items() if now - lost_at > self.reid_timeout]:
            del self.lost_tracks[track_id]

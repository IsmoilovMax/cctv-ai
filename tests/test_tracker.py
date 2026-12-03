import numpy as np
import pytest

from tracking.tracker import Tracker, iou


def unit(vector):
    vector = np.asarray(vector, dtype=np.float32)
    return vector / np.linalg.norm(vector)


def det(bbox, embedding=None):
    return {"bbox": bbox, "embedding": embedding}


def test_iou():
    assert iou((0, 0, 10, 10), (0, 0, 10, 10)) == 1.0
    assert iou((0, 0, 10, 10), (20, 20, 10, 10)) == 0.0
    assert iou((0, 0, 10, 10), (5, 0, 10, 10)) == pytest.approx(50 / 150)
    assert iou((0, 0, 0, 0), (0, 0, 0, 0)) == 0.0


def test_same_object_keeps_id():
    tracker = Tracker()
    first = tracker.update([det((0, 0, 50, 50))], now=0.0)
    second = tracker.update([det((5, 5, 50, 50))], now=0.1)

    assert first[0].id == second[0].id == 1


def test_returns_tracks_in_detection_order():
    tracker = Tracker()
    tracker.update([det((0, 0, 50, 50)), det((200, 0, 50, 50))], now=0.0)

    tracks = tracker.update([det((202, 0, 50, 50)), det((2, 0, 50, 50))], now=0.1)

    assert [t.id for t in tracks] == [2, 1]


def test_best_iou_wins_regardless_of_order():
    tracker = Tracker(iou_threshold=0.1)
    tracker.update([det((0, 0, 100, 100))], now=0.0)

    # Ikkinchi detection track bilan ko'proq mos keladi
    tracks = tracker.update([det((60, 0, 100, 100)), det((5, 0, 100, 100))], now=0.1)

    assert tracks[1].id == 1
    assert tracks[0].id == 2


def test_track_expires_and_is_restored_by_reid():
    tracker = Tracker(track_timeout=1.0, reid_threshold=0.5)
    embedding = unit([1, 0, 0])

    tracker.update([det((0, 0, 50, 50), embedding)], now=0.0)
    tracker.update([], now=2.0)

    assert 1 not in tracker.tracks
    assert 1 in tracker.lost_tracks

    tracks = tracker.update([det((300, 300, 50, 50), unit([0.95, 0.05, 0]))], now=3.0)

    assert tracks[0].id == 1
    assert 1 not in tracker.lost_tracks


def test_different_face_gets_new_id():
    tracker = Tracker(track_timeout=1.0, reid_threshold=0.5)

    tracker.update([det((0, 0, 50, 50), unit([1, 0, 0]))], now=0.0)
    tracker.update([], now=2.0)
    tracks = tracker.update([det((0, 0, 50, 50), unit([0, 1, 0]))], now=3.0)

    assert tracks[0].id == 2


def test_lost_track_expires_after_reid_timeout():
    tracker = Tracker(track_timeout=1.0, reid_timeout=5.0)

    tracker.update([det((0, 0, 50, 50), unit([1, 0, 0]))], now=0.0)
    tracker.update([], now=2.0)
    tracker.update([], now=10.0)

    assert tracker.known_ids == set()


def test_track_without_embedding_is_dropped():
    tracker = Tracker(track_timeout=1.0)

    tracker.update([det((0, 0, 50, 50))], now=0.0)
    tracker.update([], now=2.0)

    assert tracker.known_ids == set()


def test_active_track_recovered_by_reid_when_iou_fails():
    # Yuz bir lahza yo'qolib, boshqa joyda paydo bo'ldi (IoU = 0), track hali faol
    tracker = Tracker(track_timeout=3.0, reid_threshold=0.55)
    tracker.update([det((0, 0, 50, 50), unit([1, 0, 0]))], now=0.0)

    tracks = tracker.update([det((400, 0, 50, 50), unit([0.9, 0.3, 0]))], now=1.0)

    assert tracks[0].id == 1


def test_near_active_track_uses_lower_threshold():
    tracker = Tracker(reid_threshold=0.55, reid_near_threshold=0.45, near_distance=3.0)
    tracker.update([det((0, 0, 50, 50), unit([1, 0, 0]))], now=0.0)

    similar = unit([0.5, 0.866, 0])  # cosine 0.5
    near = tracker.update([det((100, 0, 50, 50), similar)], now=0.5)
    assert near[0].id == 1

    tracker = Tracker(reid_threshold=0.55, reid_near_threshold=0.45, near_distance=3.0)
    tracker.update([det((0, 0, 50, 50), unit([1, 0, 0]))], now=0.0)
    far = tracker.update([det((600, 0, 50, 50), similar)], now=0.5)
    assert far[0].id == 2


def test_two_people_are_not_merged_by_reid():
    tracker = Tracker()
    a, b = unit([1, 0, 0]), unit([0, 1, 0])
    tracker.update([det((0, 0, 50, 50), a), det((300, 0, 50, 50), b)], now=0.0)

    # Ikkalasi ham bir vaqtda joyini almashtirdi (IoU yo'q)
    tracks = tracker.update([det((300, 200, 50, 50), a), det((0, 200, 50, 50), b)], now=0.1)

    assert [t.id for t in tracks] == [1, 2]


def test_keeps_best_quality_embedding():
    tracker = Tracker()
    good, blurry = unit([1, 0, 0]), unit([0, 1, 0])

    tracker.update([{"bbox": (0, 0, 50, 50), "embedding": good, "quality": 0.9}], now=0.0)
    tracks = tracker.update([{"bbox": (2, 0, 50, 50), "embedding": blurry, "quality": 0.1}], now=0.1)

    assert np.allclose(tracks[0].embedding, good)

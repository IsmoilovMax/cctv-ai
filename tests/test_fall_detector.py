import numpy as np

from detectors.fall_detector import FallDetector


def pose(angle_deg, length=100.0, origin=(300.0, 100.0)):
    """Yelka->son chizig'i vertikaldan `angle_deg` ga og'gan 17 nuqtali skelet."""
    keypoints = np.zeros((17, 2), dtype=np.float32)
    ox, oy = origin
    rad = np.radians(angle_deg)
    dx, dy = np.sin(rad) * length, np.cos(rad) * length

    keypoints[0] = (ox, oy - 20)  # bosh
    keypoints[5] = (ox - 10, oy)
    keypoints[6] = (ox + 10, oy)
    keypoints[11] = (ox - 10 + dx, oy + dy)
    keypoints[12] = (ox + 10 + dx, oy + dy)
    keypoints[15] = (ox + 2 * dx, oy + 2 * dy)  # oyoq
    keypoints[16] = (ox + 2 * dx + 5, oy + 2 * dy)
    return keypoints


def feed(detector, angles):
    return [detector.update(pose(a)) for a in angles]


def test_standing_person_is_normal():
    detector = FallDetector()
    assert not any(feed(detector, [0] * 20))


def test_sudden_fall_is_detected():
    detector = FallDetector()
    states = feed(detector, [0, 0, 0, 30, 80])
    assert states[-1] is True


def test_slow_lean_without_wide_body_is_not_fall():
    detector = FallDetector(horizontal_ratio=10.0)
    assert not any(feed(detector, range(0, 60, 2)))


def test_recovers_after_standing_up():
    detector = FallDetector(recovery_frames=5)
    feed(detector, [0, 0, 0, 30, 80])
    assert detector.is_fallen

    states = feed(detector, [0] * 4)
    assert all(states)

    assert detector.update(pose(0)) is False


def test_low_confidence_torso_keeps_previous_state():
    detector = FallDetector()
    feed(detector, [0, 0, 0, 30, 80])

    confidences = np.ones(17, dtype=np.float32)
    confidences[[5, 6, 11, 12]] = 0.1

    for _ in range(50):
        assert detector.update(pose(0), confidences) is True


def test_missing_keypoints_are_ignored():
    detector = FallDetector()
    keypoints = pose(0)
    keypoints[11] = (0, 0)

    assert detector.update(keypoints) is False
    assert len(detector.angle_history) == 0


def test_sitting_upright_on_floor_is_not_recovery():
    detector = FallDetector(recovery_frames=5)
    feed(detector, [0, 0, 0, 30, 80])

    # Torso tik, lekin tana balandligi tik turgandagidan ancha past (polda o'tiribdi)
    for _ in range(30):
        assert detector.update(pose(0, length=40)) is True

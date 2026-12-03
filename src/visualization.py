"""Pipeline natijalarini kadrga chizish."""

import cv2

GREEN = (0, 255, 0)
RED = (0, 0, 255)
BLACK = (0, 0, 0)
FONT = cv2.FONT_HERSHEY_SIMPLEX


def draw(result):
    """Skelet, odam/yuz bbox'lari va umumiy holatni chizadi. Yangi kadr qaytaradi."""
    canvas = result.pose_result.plot(labels=False, boxes=False)

    for person in result.persons:
        if person.is_fallen:
            draw_box(canvas, person.bbox, f"Person {person.id} | FALL", RED)

    for track in result.faces:
        label = (
            f"ID: {track.id} | {track.gender} | Age: {track.age:.0f}"
            if track.age is not None
            else f"ID: {track.id} | Analyzing..."
        )
        draw_box(canvas, track.bbox, label, GREEN)

    status, color = ("FALL DETECTED", RED) if result.any_fall else ("NORMAL", GREEN)
    cv2.putText(canvas, status, (30, 60), FONT, 1.2, color, 3)

    return canvas


def draw_box(frame, bbox, label, color):
    x, y, w, h = bbox
    cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)

    (text_w, text_h), _ = cv2.getTextSize(label, FONT, 0.6, 2)
    top = max(0, y - text_h - 12)
    cv2.rectangle(frame, (x, top), (x + text_w + 8, top + text_h + 12), color, -1)
    cv2.putText(frame, label, (x + 4, top + text_h + 6), FONT, 0.6, BLACK, 2)

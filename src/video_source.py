"""Video fayl yoki jonli kamera oqimini o'qish."""

import logging
import time

import cv2

RECONNECT_ATTEMPTS = 5
RECONNECT_DELAY = 2.0

logger = logging.getLogger("cctv-ai")


class VideoSource:
    """Video fayl yoki jonli oqim. Jonli oqim uzilsa, qayta ulanadi."""

    def __init__(self, source):
        self.source = int(source) if source.isdigit() else source
        self.is_live = isinstance(self.source, int) or "://" in source
        self.capture = self._open()

        self.fps = self.capture.get(cv2.CAP_PROP_FPS) or 30.0
        self.frame_index = 0

    def _open(self):
        capture = cv2.VideoCapture(self.source)
        if not capture.isOpened():
            raise RuntimeError(f"Video manbasini ochib bo'lmadi: {self.source}")
        return capture

    def read(self):
        """(frame, timestamp) yoki oqim tugagan bo'lsa (None, None)."""
        ok, frame = self.capture.read()

        if not ok and self.is_live:
            ok, frame = self._reconnect()

        if not ok:
            return None, None

        self.frame_index += 1
        # Fayl uchun kadr vaqti: natija qayta ishlash tezligiga bog'liq bo'lmaydi
        timestamp = time.monotonic() if self.is_live else self.frame_index / self.fps
        return frame, timestamp

    def _reconnect(self):
        for attempt in range(1, RECONNECT_ATTEMPTS + 1):
            logger.warning("Oqim uzildi, qayta ulanish %d/%d", attempt, RECONNECT_ATTEMPTS)
            self.capture.release()
            time.sleep(RECONNECT_DELAY)

            self.capture = cv2.VideoCapture(self.source)
            ok, frame = self.capture.read()
            if ok:
                return ok, frame

        return False, None

    def release(self):
        self.capture.release()

"""CCTV AI: videoni yoki kamerani real vaqtda tahlil qiladi.

Ishlatish (repo ildizidan):
    python src/main.py                                  # standart demo video
    python src/main.py --source videos/standing-fall.mp4
    python src/main.py --source 0                       # web-kamera
    python src/main.py --source rtsp://user:pass@ip/stream
"""

import argparse
import logging

import cv2

import config
from pipeline import Pipeline
from video_source import VideoSource
from visualization import draw

WINDOW_NAME = "CCTV AI"

logger = logging.getLogger("cctv-ai")


def parse_args():
    parser = argparse.ArgumentParser(description="CCTV video tahlili")
    parser.add_argument(
        "--source",
        default=str(config.DEFAULT_SOURCE),
        help="Video fayl yo'li, kamera indeksi (0, 1, ...) yoki RTSP manzil",
    )
    parser.add_argument("--device", default="cpu", help="YOLO uchun qurilma: cpu yoki cuda")
    return parser.parse_args()


def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    args = parse_args()

    video = VideoSource(args.source)
    pipeline = Pipeline(device=args.device)
    was_fallen = False

    try:
        while True:
            frame, timestamp = video.read()
            if frame is None:
                logger.info("Video tugadi")
                break

            result = pipeline.process(frame, timestamp)

            if result.any_fall and not was_fallen:
                ids = [p.id for p in result.persons if p.is_fallen]
                logger.warning("Yiqilish aniqlandi: person %s", ids)
            was_fallen = result.any_fall

            cv2.imshow(WINDOW_NAME, draw(result))
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        video.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()

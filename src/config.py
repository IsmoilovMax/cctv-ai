"""Loyiha sozlamalari: model yo'llari va pipeline parametrlari."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODELS_DIR = ROOT / "models"
VIDEOS_DIR = ROOT / "videos"

FACE_MODEL = MODELS_DIR / "face_detection_yunet_2026may.onnx"
AGE_GENDER_MODEL = MODELS_DIR / "genderage.onnx"
REID_MODEL = MODELS_DIR / "w600k_mbf.onnx"
POSE_MODEL = MODELS_DIR / "yolo26n-pose.pt"

DEFAULT_SOURCE = VIDEOS_DIR / "face-demographics-walking.mp4"

# Age/Gender modelni har bir odam uchun necha sekundda bir ishlatish
ANALYZE_INTERVAL = 0.1

# Yosh/jins uchun yuz sifati: bundan kichik yuzlar tahlil qilinmaydi (piksel)
MIN_FACE_SIZE = 32
# Shu o'lchamdan katta yuzlar to'liq sifatli hisoblanadi (piksel)
GOOD_FACE_SIZE = 80
# Sifati bundan past kadrlar (xira, yon tomondan) tashlab yuboriladi (0..1)
MIN_FACE_QUALITY = 0.2
# Yosh ekranga chiqishi uchun kamida nechta sifatli o'lchov kerak
MIN_AGE_SAMPLES = 5

# Odam ko'rinmay qolsa, trackni necha sekund saqlash
TRACK_TIMEOUT = 3.0

# Yo'qolgan trackni ReID orqali qancha vaqtgacha tiklash mumkin
REID_TIMEOUT = 600.0

# Yuz embedding'lari o'xshashligi (cosine) chegarasi
REID_THRESHOLD = 0.55

# Yaqin joydagi faol track uchun pastroq chegara (yuz bir lahza yo'qolib qaytganda)
REID_NEAR_THRESHOLD = 0.45
# "Yaqin" — markazlar orasidagi masofa yuz o'lchamining shuncha baravaridan kam
REID_NEAR_DISTANCE = 3.0

# Bbox'larni bog'lash uchun minimal IoU
IOU_THRESHOLD = 0.25

# YOLO pose: odam aniqlash ishonchliligi
POSE_CONFIDENCE = 0.5

# Bundan past ishonchlilikdagi keypoint'lar e'tiborga olinmaydi
KEYPOINT_CONFIDENCE = 0.3

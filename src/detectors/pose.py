"""YOLO pose modelini bitta kadr uchun ishlatish."""

from ultralytics import YOLO
from ultralytics.engine.results import Results


def run_pose(model: YOLO, frame, device="cpu", conf=0.25) -> Results:
    """Bitta kadr uchun natija.

    `model(...)` ning qaytish tipi `Iterator | list` deb e'lon qilingan, shuning uchun
    `[0]` o'rniga birinchi elementni olib, tipini aniq tekshiramiz.
    """
    result = next(iter(model.predict(frame, device=device, conf=conf, verbose=False)))
    if not isinstance(result, Results):
        raise TypeError(f"YOLO kutilmagan natija qaytardi: {type(result).__name__}")
    return result

# CCTV AI

Video yoki kamera oqimini CPU'da real vaqtda tahlil qiladi:

- **Yuz aniqlash va kuzatish** (YuNet + IoU tracker)
- **Re-identifikatsiya**: kadrdan chiqib qaytgan odamga avvalgi ID beriladi (ArcFace MobileFaceNet)
- **Yosh va jinsni aniqlash** (InsightFace genderage, OpenVINO)
- **Yiqilishni aniqlash**: har bir odam uchun alohida, pose keypoint'lari asosida (YOLO pose)

## O'rnatish

Python 3.10+ kerak.

```bash
python -m venv .venv
.venv\Scripts\activate        # Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
```

## Ishga tushirish

Buyruqlar repo ildizidan ishga tushiriladi.

```bash
python src/main.py                                    # standart demo video
python src/main.py --source videos/standing-fall.mp4  # boshqa video
python src/main.py --source 0                         # web-kamera
python src/main.py --source rtsp://<host>/<stream>    # IP kamera
python src/main.py --device cuda                      # YOLO'ni GPU'da ishlatish
```

Chiqish uchun oynada `q` tugmasini bosing.

Jonli oqim uzilsa, dastur avtomatik qayta ulanishga harakat qiladi.

### Hisobot va tadqiqot skriptlari

```bash
python src/report.py --video videos/standing-fall.mp4   # vaqt statistikasi + rasmlar -> docs/images
python src/risk_assessment.py                           # 위험성평가 rasmlari va statistika -> docs/images/risk
```

### Testlar

```bash
python -m pytest tests
```

## Loyiha tuzilishi

```text
src/
  main.py               Kirish nuqtasi: video/kamera -> pipeline -> oyna
  config.py             Model yo'llari va barcha parametrlar
  pipeline.py           Yuz -> ReID -> tracking -> yosh/jins, pose -> yiqilish
  video_source.py       Video fayl / kamera / RTSP o'qish, qayta ulanish
  visualization.py      Natijalarni kadrga chizish
  report.py             Vaqt hisobotini yaratish (연구노트 uchun)
  risk_assessment.py    Rasmlar bo'yicha 위험성평가 va statistika
  detectors/
    face_detector.py    YuNet yuz detektori
    age_gender.py       Yosh/jins modeli + ID bo'yicha silliqlash
    fall_detector.py    Qoidaga asoslangan yiqilish detektori
  tracking/
    tracker.py          IoU + ReID tracker
    reid.py             Yuz embedding'lari
tests/                  pytest testlari
models/                 ONNX va YOLO modellari
videos/                 Sinov videolari
docs/                   Tadqiqot qaydlari va natija rasmlari
```

## Sozlash

Barcha chegaralar [src/config.py](src/config.py) faylida: tahlil oralig'i, track saqlanish vaqti, ReID o'xshashlik chegarasi, pose va keypoint ishonchliligi.

## Yosh va jinsni aniqlash mantiqi

- Har bir bashorat asl va ko'zgu (flip) tasvir bo'yicha o'rtachalanadi.
- Har bir kadrdagi yuzga sifat bahosi beriladi: detektor ishonchi × o'lcham × old tomondan ko'rinish. 32 px dan kichik yoki yon tomondan ko'ringan yuzlar tashlab yuboriladi.
- ID bo'yicha barcha o'lchovlar sifatga qarab vaznli median bilan birlashtiriladi.
- Yosh 5 ta sifatli o'lchov to'planmaguncha ko'rsatilmaydi ("Analyzing...").
- Ekrandagi yosh baho 1.5 yildan ko'proq siljigandagina o'zgaradi.

## Yiqilishni aniqlash mantiqi

Har bir odam (pose track) uchun alohida `FallDetector` ishlaydi:

- **Yiqilish**: torso vertikaldan ≥ 45° og'gan VA (burchak 2 kadrda ≥ 20° o'zgargan YOKI tana eni bo'yidan ≥ 1.2 marta katta).
- **Tiklanish**: odam 15 kadr davomida tik turgan bo'lishi kerak. Tik turish degani torso vertikal VA tana balandligi yiqilishdan oldingi balandlikning kamida 75% i. Polda o'tirgan odam tiklangan hisoblanmaydi.
- Past ishonchlilikdagi (`< 0.3`) yoki ko'rinmagan keypoint'lar hisobga olinmaydi.

Bu oddiy qoidalarga asoslangan usul. Masalan, keskin engashish ham yiqilish deb topilishi mumkin.

## Litsenziya bo'yicha eslatma

- InsightFace modellari (`w600k_mbf.onnx`, `genderage.onnx`) faqat notijorat tadqiqot uchun mo'ljallangan.
- Ultralytics YOLO **AGPL-3.0** litsenziyasida tarqatiladi.

Tijorat maqsadida ishlatishdan oldin ikkala litsenziyani tekshiring.

"""현장 사진에 위험요인 표시 + 작업자 성별·연령대 추정 + 통계 이미지 생성.

위험요인 위치·등급은 risk_hazards.json (생성형 AI 시각 분석 결과)에서 읽고,
작업자 검출·성별·연령은 YOLO Pose / YuNet / genderage 모델로 실제 추론한다.

    .venv\\Scripts\\python.exe src/risk_assessment.py
"""

import json
from collections import Counter
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image, ImageDraw, ImageFont
from ultralytics import YOLO

import config
from detectors.age_gender import AgeGender
from detectors.face_detector import FaceDetector
from detectors.pose import run_pose

INPUT_DIR = config.ROOT / "docs" / "images" / "risk" / "input"
OUTPUT_DIR = config.ROOT / "docs" / "images" / "risk"
HAZARDS_FILE = Path(__file__).with_name("risk_hazards.json")

PERSON_CONFIDENCE = 0.4

FONT = "C:/Windows/Fonts/malgun.ttf"
FONT_BOLD = "C:/Windows/Fonts/malgunbd.ttf"

LEVELS = {
    "높음": (220, 38, 38),
    "보통": (245, 140, 20),
    "낮음": (234, 200, 30),
}
WORKER_COLOR = (37, 99, 235)
PANEL_WIDTH = 520

DEMOGRAPHICS_FILE = config.ROOT / "docs" / "images" / "face-demographics-walking_tracks.json"

plt.rcParams["font.family"] = "Malgun Gothic"
plt.rcParams["axes.unicode_minus"] = False


def main():
    hazards_by_image = json.loads(HAZARDS_FILE.read_text(encoding="utf-8"))

    person_model = YOLO(str(config.POSE_MODEL))
    face_detector = FaceDetector(config.FACE_MODEL)
    age_gender = AgeGender(config.AGE_GENDER_MODEL)

    results = []
    for file_name, site in hazards_by_image.items():
        frame = cv2.imread(str(INPUT_DIR / file_name))
        workers = detect_workers(frame, person_model, face_detector, age_gender)
        hazards = [{**h, "score": h["L"] * h["S"], "level": risk_level(h["L"] * h["S"])} for h in site["hazards"]]

        image = render(frame, site["title"], hazards, workers)
        out_path = OUTPUT_DIR / f"{Path(file_name).stem}_risk.jpg"
        image.save(out_path, quality=92)

        results.append({"file": file_name, "title": site["title"], "hazards": hazards, "workers": workers})
        print(f"{out_path}: hazards={len(hazards)} workers={len(workers)}")

    save_statistics(results, OUTPUT_DIR / "risk_statistics.png")
    (OUTPUT_DIR / "risk_results.json").write_text(
        json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8"
    )


def risk_level(score):
    if score >= 6:
        return "높음"
    if score >= 3:
        return "보통"
    return "낮음"


def age_band(age):
    return f"{int(age // 10 * 10)}대"


def detect_workers(frame, person_model, face_detector, age_gender):
    persons = run_pose(person_model, frame, conf=PERSON_CONFIDENCE).boxes
    faces = face_detector.detect(frame)

    workers = []
    for box, conf in zip(persons.xyxy.cpu().numpy(), persons.conf.cpu().numpy()):
        x1, y1, x2, y2 = box.astype(int).tolist()
        worker = {"box": [x1, y1, x2, y2], "person_conf": round(float(conf), 3), "gender": None, "age": None}

        face = next((f for f in faces if x1 <= f[0] + f[2] / 2 <= x2 and y1 <= f[1] + f[3] / 2 <= y2), None)
        if face is not None:
            age, gender = age_gender.predict(frame, tuple(face[:4].astype(int)))
            worker.update(gender="남성" if gender == "Male" else "여성", age=round(age, 1), age_band=age_band(age))

        workers.append(worker)

    return workers


def render(frame, title, hazards, workers):
    base = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)).convert("RGBA")
    scale = max(base.size) / 1024
    font = ImageFont.truetype(FONT_BOLD, int(17 * scale))

    overlay = Image.new("RGBA", base.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)

    width = max(2, int(3 * scale))
    for h in hazards:
        color = LEVELS[h["level"]]
        draw.rectangle(h["box"], fill=(*color, 45), outline=(*color, 255), width=width)
    for w in workers:
        draw.rectangle(w["box"], outline=(*WORKER_COLOR, 255), width=width)

    for i, h in enumerate(hazards, 1):
        draw_tag(draw, h["box"], f"R{i} {h['level']}", LEVELS[h["level"]], font, base.size)
    for i, w in enumerate(workers, 1):
        label = f"작업자{i} {w['gender']}·{w['age_band']}" if w["gender"] else f"작업자{i} 얼굴 미검출"
        draw_tag(draw, w["box"], label, WORKER_COLOR, font, base.size, bottom=True)

    image = Image.alpha_composite(base, overlay).convert("RGB")
    return attach_panel(image, title, hazards, workers)


def draw_tag(draw, box, text, color, font, size, bottom=False):
    x1, y1, _, y2 = box
    left, top, right, bottom_edge = draw.textbbox((0, 0), text, font=font)
    tw, th = right - left, bottom_edge - top
    pad = 4

    ty = y2 - th - pad * 2 if bottom else y1
    tx = min(max(0, x1), size[0] - tw - pad * 2)
    ty = min(max(0, ty), size[1] - th - pad * 2)

    draw.rectangle([tx, ty, tx + tw + pad * 2, ty + th + pad * 2], fill=(*color, 235))
    draw.text((tx + pad - left, ty + pad - top), text, font=font, fill=(255, 255, 255, 255))


def attach_panel(image, title, hazards, workers):
    height = max(image.height, 1024)
    canvas = Image.new("RGB", (image.width + PANEL_WIDTH, height), (24, 26, 32))
    canvas.paste(image, (0, (height - image.height) // 2))
    draw = ImageDraw.Draw(canvas)

    f_title = ImageFont.truetype(FONT_BOLD, 22)
    f_head = ImageFont.truetype(FONT_BOLD, 17)
    f_body = ImageFont.truetype(FONT, 15)
    x, y = image.width + 20, 20

    draw.text((x, y), "생성형 AI 위험성평가 결과", font=f_title, fill=(255, 255, 255))
    y += 34
    draw.text((x, y), title, font=f_body, fill=(180, 186, 200))
    y += 34

    level_counts = Counter(h["level"] for h in hazards)
    summary = "  ".join(f"{lv} {level_counts.get(lv, 0)}건" for lv in LEVELS)
    draw.text((x, y), f"위험요인 {len(hazards)}건 | {summary}", font=f_head, fill=(255, 255, 255))
    y += 34

    for i, h in enumerate(hazards, 1):
        color = LEVELS[h["level"]]
        draw.rectangle([x, y + 3, x + 12, y + 15], fill=color)
        draw.text((x + 20, y), f"R{i}. {h['name']}", font=f_head, fill=(255, 255, 255))
        y += 24
        draw.text(
            (x + 20, y),
            f"{h['type']} | 가능성 {h['L']} × 중대성 {h['S']} = {h['score']} ({h['level']})",
            font=f_body,
            fill=color,
        )
        y += 21
        draw.text((x + 20, y), f"대책: {h['measure']}", font=f_body, fill=(180, 186, 200))
        y += 30

    y += 6
    draw.line([x, y, canvas.width - 20, y], fill=(70, 74, 86), width=1)
    y += 14
    draw.text((x, y), f"작업자 검출 {len(workers)}명", font=f_head, fill=(255, 255, 255))
    y += 28

    for i, w in enumerate(workers, 1):
        info = (
            f"작업자{i}: {w['gender']} · {w['age_band']} (추정 {w['age']:.0f}세)"
            if w["gender"]
            else f"작업자{i}: 얼굴 미검출 → 성별·연령 추정 불가"
        )
        draw.text((x + 20, y), info, font=f_body, fill=(147, 197, 253))
        y += 22

    if not workers:
        draw.text((x + 20, y), "검출된 작업자 없음", font=f_body, fill=(147, 197, 253))

    return canvas


def save_statistics(results, path):
    hazards = [h for r in results for h in r["hazards"]]
    workers = [w for r in results for w in r["workers"]]
    estimated = [w for w in workers if w["gender"]]

    fig, axes = plt.subplots(2, 2, figsize=(13, 9))

    sites = [Path(r["file"]).stem.split("_")[0] for r in results]
    bottoms = [0] * len(results)
    ax = axes[0][0]
    for level, color in LEVELS.items():
        counts = [sum(h["level"] == level for h in r["hazards"]) for r in results]
        ax.bar(sites, counts, bottom=bottoms, color=[c / 255 for c in color], label=level)
        bottoms = [b + c for b, c in zip(bottoms, counts)]
    ax.set_title("현장별 위험요인 수 (등급별)")
    ax.legend()

    ax = axes[0][1]
    type_counts = Counter(h["type"].split("·")[0] for h in hazards).most_common()
    ax.barh([t for t, _ in type_counts][::-1], [c for _, c in type_counts][::-1], color="tab:blue")
    ax.set_title("재해 유형별 위험요인 수")

    tracked = json.loads(DEMOGRAPHICS_FILE.read_text(encoding="utf-8")) if DEMOGRAPHICS_FILE.exists() else []
    people = [
        {"gender": "남성" if t["gender"] == "Male" else "여성", "age_band": age_band(t["age"])} for t in tracked
    ] + [{"gender": w["gender"], "age_band": w["age_band"]} for w in estimated]
    source = f"사진 작업자 {len(workers)}명(얼굴 미검출 {len(workers) - len(estimated)}명) + 영상 ID {len(tracked)}명"

    ax = axes[1][0]
    gender_counts = Counter(p["gender"] for p in people)
    gender_counts["미추정"] = len(workers) - len(estimated)
    labels = [k for k, v in gender_counts.items() if v]
    ax.pie([gender_counts[k] for k in labels], labels=labels, autopct="%1.0f%%", startangle=90)
    ax.set_title(f"작업자 성별 분포\n({source})")

    ax = axes[1][1]
    bands = [f"{d}대" for d in range(10, 80, 10)]
    band_counts = Counter(p["age_band"] for p in people)
    ax.bar(bands, [band_counts.get(b, 0) for b in bands], color="tab:green")
    ax.set_title(f"작업자 연령대 분포 (추정 {len(people)}명)")
    ax.yaxis.get_major_locator().set_params(integer=True)

    fig.suptitle("생성형 AI 기반 위험성평가 — 통계", fontsize=16)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


if __name__ == "__main__":
    main()

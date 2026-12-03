# 연구노트 — CCTV AI 영상 분석 시스템

| 항목 | 내용 |
| --- | --- |
| 과제명 | CCTV 영상 기반 인물 분석 시스템 (얼굴 검출 · 성별/연령 추정 · 인물 재식별 · 낙상 감지) |
| 저장소 | `F:/cctv-ai` |
| 연구 기간 | 2026-09-28 ~ 진행 중 (최종 기록: 2026-10-08) |
| 작성자 | (성명 기입) |
| 확인자 | (성명 기입) |

---

## 1. 연구 목적

CCTV 영상에서 실시간으로 다음 기능을 수행하는 경량 파이프라인을 CPU 환경에서 구현하고 검증한다.

1. 얼굴 검출 및 인물별 ID 추적 (Tracking)
2. 추적된 인물의 성별·연령 추정 (Age / Gender)
3. 화면 이탈 후 재등장한 인물에게 동일 ID 부여 (Face Re-Identification)
4. 자세 추정(Pose) 기반 낙상 감지 (Fall Detection)

---

## 2. 시스템 구성

### 2.1 처리 흐름 (`src/main.py`)

```text
영상 프레임
  ├─ FaceDetector (YuNet) ── 얼굴 bbox + 5 랜드마크
  │     └─ ReID (ArcFace MobileFaceNet) ── 512차원 정규화 임베딩
  │           └─ Tracker ── IoU 매칭 → (실패 시) Lost track ReID 복원 → 신규 ID
  │                 └─ AgeGender ── 1초 간격 추론 + ID별 이력 스무딩
  └─ YOLO Pose ── 17 키포인트
        └─ FallDetector ── 몸통 각도 / 신체 가로세로비 규칙 판정
→ 결과 시각화 (cv2.imshow)
```

### 2.2 사용 모델

| 역할 | 모델 파일 | 프레임워크 |
| --- | --- | --- |
| 얼굴 검출 | `models/face_detection_yunet_2026may.onnx` | OpenCV `FaceDetectorYN` |
| 성별/연령 | `models/genderage.onnx` (입력 96×96, 출력 `fc1`) | OpenVINO (CPU) |
| 얼굴 임베딩 | `models/w600k_mbf.onnx` (입력 112×112) | OpenVINO (CPU) |
| 자세 추정 | `yolo26n-pose.pt` | Ultralytics YOLO (CPU) |

### 2.3 주요 파라미터

| 파라미터 | 값 | 설명 |
| --- | --- | --- |
| `ANALYZE_INTERVAL` | 1.0 s | 성별/연령 재추론 주기 |
| `TRACK_TIMEOUT` | 3.0 s | 미검출 시 활성 track 유지 시간 |
| `IOU_THRESHOLD` | 0.25 | 프레임 간 bbox 매칭 기준 |
| `reid_timeout` | 600 s | Lost track 보관 시간 |
| `reid_threshold` | 0.55 | ReID 코사인 유사도 기준 |
| `FALL_CONFIDENCE` | 0.5 | YOLO Pose 검출 신뢰도 |
| `fall_angle` | 45° | 몸통 기울기 기준 |
| `horizontal_ratio` | 1.2 | 신체 가로/세로 비율 기준 |
| YuNet score / NMS | 0.9 / 0.3 | 얼굴 검출 임계값 |

---

## 3. 일자별 연구 기록

### 2026-09-28 — 초기 파이프라인 구축
- 커밋: `36f9006` first commit, `529ed7d` feat: add age gender fall detection and tracking
- 수행 내용
  - YuNet 얼굴 검출기, IoU 기반 단순 Tracker 구현
  - 성별/연령 모델 비교: OpenVINO `age-gender-recognition-retail-0013` 과 InsightFace 계열 `genderage.onnx` 를 함께 저장소에 추가, 최종적으로 `genderage.onnx` 채택
  - YOLO Pose 키포인트 기반 `FallDetector` 구현
  - 테스트 영상 확보: `face-demographics-walking.mp4`, `standing-fall.mp4`, `normal-activity.mp4`, `fall/fall_bwd_P01_T01~T04`, `walk_P01_T01`
- 커밋: `e32fbf8` test: compare face embeddings for person re-identification
  - `w600k_mbf.onnx` 도입, 테스트 스크립트를 `src/test_models/` 로 정리
  - `test_reid.py`: 동일 인물(IoU ≥ 0.1로 연속 프레임 매칭) / 타인 쌍의 코사인 유사도 분포를 수집하여 백분위 통계(5%~95%) 출력

### 2026-09-29 — 성별/연령 파이프라인 개선
- 커밋: `0fb248b` feat: update age-gender detection pipeline
- 수행 내용
  - 얼굴 중심 기준 1.5배 영역을 affine 변환으로 96×96 크롭 (`AgeGender.transform`)
  - Track ID별 최근 5회 결과를 이력으로 저장: 연령은 중앙값, 성별은 다수결 → 프레임 간 결과 흔들림 감소
  - 매 프레임 추론 대신 1초 주기 추론으로 CPU 부하 절감

### 2026-10-06 — ReID 기반 ID 복원
- 커밋: `5cb7ac2` fix: reid setting
- 수행 내용
  - `src/tracking/reid.py` 추가: YuNet 5점 랜드마크를 ArcFace 템플릿에 정렬(`estimateAffinePartial2D`) 후 112×112 임베딩 추출, L2 정규화
  - `Tracker` 확장: 활성 track 타임아웃 시 임베딩과 함께 `lost_tracks` 로 이동, 신규 검출이 IoU 매칭에 실패하면 lost track과 유사도 비교 후 기준 이상이면 기존 ID 복원
  - 활성 track 대상 ReID 매칭(2단계)은 시험 후 주석 처리 — 동시 등장 인물 간 ID 스위칭 위험 때문으로 판단됨 (사유 확인 필요)

### 2026-10-07 — 실행 설정 정리 (미커밋)
- `main.py` 입력 영상을 `standing-fall.mp4` → `face-demographics-walking.mp4` 로 변경 (ReID/성별·연령 검증용)

### 2026-10-08 — 처리 시간 측정 및 결과 이미지 확보
- `src/report.py` 작성: `main.py` 와 동일한 파이프라인을 화면 출력 없이 실행하며 단계별 처리 시간(ms)을 측정하고, 결과 프레임·시간 그래프·통계표를 `docs/images/` 에 저장
- YOLO Pose 첫 추론의 모델 초기화 시간(약 6.5 s)이 통계를 왜곡하여, 측정 전 1회 warm-up 추론을 수행하도록 함
- 측정 결과는 4.4절 참조

---

## 4. 실험 결과

> 아래 수치는 실험 후 직접 기입한다.

### 4.1 ReID 유사도 분포 (`test_reid.py`, `face-demographics-walking.mp4`)

| 구분 | Count | 5% | Median | 95% |
| --- | --- | --- | --- | --- |
| 동일 인물 | | | | |
| 타인 | | | | |

- 결론: 임계값 0.55 선정 근거 → (기입)

### 4.2 낙상 감지 (`test_fall.py`)

| 영상 | 실제 | 판정 | 비고 |
| --- | --- | --- | --- |
| `fall_bwd_P01_T01` | 낙상 | | |
| `fall_bwd_P01_T02` | 낙상 | | |
| `fall_bwd_P01_T03` | 낙상 | | |
| `fall_bwd_P01_T04` | 낙상 | | |
| `walk_P01_T01` | 정상 | | |
| `normal-activity` | 정상 | | |
| `standing-fall` | 낙상 | | |

- `standing-fall` 관찰: 2026-10-08 측정에서 4번째 프레임(앉은 상태에서 몸을 앞으로 숙이는 동작)에서 이미 `FALL DETECTED` 로 판정되었고, 이후 상태가 해제되지 않음 → 조기 오탐 가능성 (5절 2번 문제와 연관)

![standing-fall 낙상 최초 판정 프레임](images/standing-fall_fall.jpg)

![standing-fall 낙상 후 프레임](images/standing-fall_00075.jpg)

### 4.3 성별/연령 추정
- `face-demographics-walking` 영상에서 인물별 ID·성별·연령이 표시됨 (최종 추정: 여성 8명, 남성 2명 / 30대 7명, 40대 1명, 50대 2명 — `docs/images/face-demographics-walking_tracks.json`)
- 영상 전체에서 생성된 ID 수: 10

![face-demographics-walking 결과 1](images/face-demographics-walking_00146.jpg)

![face-demographics-walking 결과 2](images/face-demographics-walking_00292.jpg)

![face-demographics-walking 결과 3](images/face-demographics-walking_00438.jpg)

![face-demographics-walking 결과 4](images/face-demographics-walking_00584.jpg)

### 4.4 처리 시간 (2026-10-08 측정)

- 측정 환경: Intel Core i5-10400 (2.90 GHz, 6C/12T), GPU 미사용, Python 3.14.6, OpenCV 5.0.0, OpenVINO 2026.4, Ultralytics 8.4.164, PyTorch 2.14 (CPU)
- 측정 방법: `src/report.py` 로 영상 전체 프레임을 처리하며 단계별 `time.perf_counter()` 측정 (warm-up 1회 후, 영상별 순차 실행)
- 재현 명령: `.venv\Scripts\python.exe src/report.py --video <영상 경로>`

| 영상 | 해상도 | 프레임 수 | 총 소요 시간 | 평균 FPS | 생성 ID 수 |
| --- | --- | --- | --- | --- | --- |
| `face-demographics-walking.mp4` | 768×432 | 732 | 63.1 s | 11.60 | 10 |
| `standing-fall.mp4` | 1920×1080 | 95 | 27.3 s | 3.48 | 1 |

**단계별 평균 처리 시간 (ms/프레임)**

| 단계 | walking 평균 | walking P95 | walking 비중 | standing-fall 평균 | standing-fall P95 | standing-fall 비중 |
| --- | --- | --- | --- | --- | --- | --- |
| 얼굴 검출 (YuNet) | 37.00 | 43.71 | 43.2% | 229.96 | 268.64 | 81.8% |
| ReID 임베딩 | 3.47 | 16.73 | 4.0% | 1.59 | 5.69 | 0.6% |
| Tracking | 0.02 | 0.03 | 0.0% | 0.01 | 0.02 | 0.0% |
| 성별/연령 (1 s 주기) | 0.14 | 1.20 | 0.2% | 0.16 | 0.87 | 0.1% |
| Pose (YOLO) | 44.45 | 49.44 | 51.9% | 46.62 | 64.16 | 16.6% |
| 낙상 판정 | 0.06 | 0.11 | 0.1% | 0.12 | 0.16 | 0.0% |
| 시각화 | 0.52 | 1.11 | 0.6% | 2.55 | 2.91 | 0.9% |
| **합계** | **85.65** | **104.65** | 100% | **281.02** | **336.53** | 100% |

![face-demographics-walking 처리 시간 그래프](images/face-demographics-walking_timing.png)

![standing-fall 처리 시간 그래프](images/standing-fall_timing.png)

- 분석
  - 전체 처리 시간의 95% 이상이 얼굴 검출과 Pose 추정에서 발생하며, Tracking·낙상 판정은 무시할 수준이다.
  - YOLO Pose는 내부적으로 640 크기로 리사이즈하므로 해상도와 무관하게 약 45 ms로 일정하다.
  - YuNet은 원본 해상도 그대로 입력되어 1080p에서 230 ms로 증가 → 1080p 영상은 3.5 FPS로 실시간 처리 불가.
  - 성별/연령은 1초 주기 추론 덕분에 평균 0.2 ms 미만으로 부하가 거의 없다.

---

## 5. 발견된 문제점

1. **낙상 감지가 첫 번째 인물만 대상**: `keypoints[0]` 만 사용하므로 다인 환경에서 다른 사람의 낙상을 놓친다.
2. **낙상 상태 해제 불가**: `FallDetector.is_fallen` 이 한 번 `True` 가 되면 `reset()` 호출 전까지 유지되며, 현재 `main.py` 에서 `reset()` 을 호출하지 않는다.
3. **얼굴 track과 pose 결과 미연결**: 낙상 판정이 인물 ID와 연결되지 않아 "누가" 넘어졌는지 알 수 없다.
4. **성별/연령 이력 메모리 누수 가능성**: track 삭제 시 `AgeGender.remove_track()` 이 호출되지 않아 `histories` 가 계속 증가한다.
5. **ReID 복원 시 이력 불일치**: lost track 복원 후 이전 연령/성별 값이 유지되므로 오매칭 시 잘못된 속성이 그대로 표시된다.
6. **연산 부하**: YOLO Pose가 매 프레임 CPU에서 실행되며(약 45 ms), YuNet은 입력을 축소하지 않아 1080p에서 약 230 ms 소요 (4.4절).
7. **재현성**: `requirements.txt` 가 비어 있어 환경 재구성이 어렵다.

---

## 6. 향후 계획

- [ ] YOLO Pose 사람 bbox와 얼굴 track을 매칭하여 인물별 `FallDetector` 인스턴스 운용
- [ ] 낙상 상태 해제 조건(일정 시간 정상 자세 유지) 추가
- [ ] track 삭제/만료 시 `AgeGender.remove_track()` 호출
- [ ] ReID 임계값을 4.1 분포 결과로 재조정, 임베딩 이동평균(gallery) 적용 검토
- [ ] YuNet 입력을 축소(예: 장변 640)하여 검출 후 좌표 복원 → 1080p 처리 시간 단축
- [ ] Pose 추론 주기 조정 또는 OpenVINO 변환으로 FPS 개선
- [ ] (opencv-python, openvino, ultralytics, numpy)
- [ ] 정량 평가 지표(낙상 Precision/Recall, ID Switch 횟수) 정의 및 측정

---

## 7. 서명

| 구분 | 성명 | 서명 | 일자 |
| --- | --- | --- | --- |
| 작성자 | | | 2026-10-08 |
| 확인자 | | | |

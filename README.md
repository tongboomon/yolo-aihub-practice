# ⚾ Baseball Object Detection with YOLOv11

AI Hub 야구 데이터를 활용하여 야구 경기장 내 선수, 심판, 장비 등 15개 클래스를 탐지하는 **YOLOv11** 객체 탐지 프로젝트입니다.

로컬 GPU(GTX 1070) 학습 환경 구축부터 데이터 전처리, 모델 학습(`yolo11n` → `yolo11s`), 실제 KBO 직관 사진 추론 및 **도메인 차이(Domain Shift) 에러 분석**까지 진행했습니다.

---

## 🛠️ 개발 환경 (Environment)
- **OS:** Windows
- **GPU:** NVIDIA GeForce GTX 1070 (8GB VRAM)
- **RAM:** 16GB
- **Language & Framework:** Python 3.12, PyTorch (CUDA 12.1), Ultralytics YOLOv11

---

## 📊 데이터셋 (Dataset)
- **총 클래스 수:** 15개 (`Base`, `Baseball_ball`, `Bat`, `Batter`, `Catcher`, `Fielder1`, `Fielder2`, `Glove`, `Home_base`, `Pitcher`, `Runner`, `Umpire1`~`4`)
- **전처리:** JSON 라벨 → YOLO 포맷(`.txt`) 변환 스크립트 작성 (`convert_json_to_yolo.py`)
- **학습 데이터 주요 클래스 분포:**
  - `Umpire1`: 952개 / `Baseball_ball`: 790개 / `Batter`: 699개 / `Catcher`: 484개
  - `Fielder1`: 319개 / `Base`: 301개 / `Runner`: 298개 / `Glove`: 294개 / `Home_base`: 265개 / `Bat`: 223개 / `Pitcher`: 127개
  - *(불균형 클래스: `Umpire2` 61개, `Fielder2` 9개, `Umpire3` 1개, `Umpire4` 1개)*

---

## 🚀 학습 결과 (Training Results)

| 모델 | Epochs | mAP50 | mAP50-95 | Precision | Recall | 비고 |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| `yolo11n.pt` | 5 | 0.6524 | 0.4837 | 0.6976 | 0.6540 | GPU 파이프라인 검증 |
| **`yolo11s.pt`** | **30** | **0.8353** | **0.6820** | **0.8213** | **0.8095** | **본 학습 (batch=8, workers=2)** |

![Training Results](file:///C:/Users/82104/Desktop/asfd/yolo-aihub-practice/runs/detect/train-3/results.svg)

- 30 epoch 동안 Train/Val Loss 모두 꾸준히 감소하고, Metrics는 우상향하여 과적합 없이 안정적으로 학습되었습니다.

---

## 🔍 추론 테스트 및 에러 분석 (Inference & Error Analysis)

### 1. 동일 도메인 검증 데이터 (`val` set)
학습 데이터와 유사한 구장 환경·카메라 각도에서는 타자(`Batter`), 포수(`Catcher`), 투수(`Pitcher`), 심판(`Umpire1`), 공(`Baseball_ball`), 홈베이스(`Home_base`) 등 **대부분의 클래스를 0.6~0.9 이상의 높은 확신도로 정확하게 탐지**합니다.

![Validation Prediction](runs/detect/train-3/val_batch0_labels.jpg)

### 2. 실제 KBO 직관 사진 테스트 (Domain Shift 확인)
실제 KBO 경기장에서 그물망 너머로 촬영한 사진으로 추론한 결과, **심판(`Umpire1`)만 0.83~0.93의 높은 확신도로 탐지**되고 타자·포수·수비수는 미탐지되는 현상을 확인했습니다.

![KBO Real Test](runs/detect/predict-3/test2.jpg)

#### 원인 분석
- **시점 및 환경 차이:** 학습 데이터는 고정 각도/붉은 인조잔디 위주인 반면, 테스트 사진은 관중석 그물망 너머 + 천연잔디 환경입니다.
- **유니폼 색상에 대한 민감도:** 선수 유니폼은 팀·홈/원정에 따라 색상이 계속 바뀌는 반면, 심판은 파란 상의·검은 바지라는 일관된 복장을 유지하고 데이터 수도 가장 많아(`952개`) 도메인이 달라져도 강건하게 탐지되었습니다.
- **클래스 불균형:** `Umpire2~4`, `Fielder2` 등 일부 클래스의 데이터 수가 매우 적어 학습이 충분히 이루어지지 못했습니다.

---

## 💡 향후 개선 계획 (Next Steps)
1. **데이터 증강(Augmentation):** `hsv_h`, `hsv_s`, `hsv_v` 등 색상 증강 강도를 높여 유니폼 색상에 대한 의존도 완화
2. **클래스 병합:** 데이터가 부족한 세부 클래스 통합 (`Umpire1~4` → `Umpire`, `Fielder1~2` → `Fielder`)
3. **도메인 적응(Fine-tuning):** 실제 KBO 중계 및 직관 사진 50~100장을 추가 라벨링하여 재학습
### 3. 색상 증강(HSV Augmentation) 적용 후 비교 실험
유니폼 색상 의존도를 낮추기 위해 `hsv_h=0.05`, `hsv_s=0.7`, `hsv_v=0.4` 옵션을 추가하여 `yolo11s` 모델을 3 epoch 추가 실험(`train-5`)했습니다.

- **결과 변화:** 기존에 미탐지되던 타자(`Batter`)가 **확신도 `0.66`**으로 새롭게 탐지되었고, 주심(`Umpire1`)도 **`0.88`**로 안정적으로 유지되었습니다.
- **참고 사항:** 낮은 확신도 테스트(`conf=0.05`)로 인해 좌측 그물망 기둥이 `Umpire1`(`0.17`, `0.24`)로 오탐지되었으며, 실제 서비스/추론 시 `conf=0.25` 이상을 적용하면 해당 오탐을 제거할 수 있습니다.

![KBO Real Test with HSV Augmentation](datasets/images/kbo_test_hsv.jpg)
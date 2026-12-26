import json
import random
import shutil
from pathlib import Path

# ===== 경로 설정 =====
RAW_IMG_DIR = Path("raw_data/images")
RAW_JSON_DIR = Path("raw_data/labels")

OUT_DIR = Path("datasets")
TRAIN_RATIO = 0.8  # 학습용 80%, 검증용 20%
RANDOM_SEED = 42
# ====================

json_files = sorted(RAW_JSON_DIR.glob("*.json"))
if not json_files:
    raise FileNotFoundError(f"{RAW_JSON_DIR} 폴더에 JSON 파일이 없습니다.")

# 1. 전체 JSON을 훑어서 모든 클래스(label) 자동 수집
labels_set = set()
for jp in json_files:
    with open(jp, "r", encoding="utf-8") as f:
        data = json.load(f)
    for item in data.get("annotation", []):
        box = item.get("box")
        if box and "label" in box:
            labels_set.add(box["label"])

class_names = sorted(labels_set)
class_map = {name: idx for idx, name in enumerate(class_names)}
print("발견된 클래스:", class_map)

# 2. train / val 분할
random.seed(RANDOM_SEED)
random.shuffle(json_files)
split_idx = int(len(json_files) * TRAIN_RATIO)
splits = {
    "train": json_files[:split_idx],
    "val": json_files[split_idx:],
}

# 출력 폴더 생성
for split in ["train", "val"]:
    (OUT_DIR / "images" / split).mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "labels" / split).mkdir(parents=True, exist_ok=True)

# 3. YOLO txt 변환 및 이미지 복사
converted_count = 0
missing_img_count = 0

for split, files in splits.items():
    for jp in files:
        with open(jp, "r", encoding="utf-8") as f:
            data = json.load(f)

        meta = data["metaData"]
        # "1920x1080" -> width=1920, height=1080
        res = meta["File_resolution"].lower().split("x")
        img_w, img_h = int(res[0]), int(res[1])

        file_name = meta["File_name"]
        file_format = meta.get("File_format", "jpg")
        img_path = RAW_IMG_DIR / f"{file_name}.{file_format}"

        # 짝이 맞는 이미지가 없으면 건너뜀
        if not img_path.exists():
            missing_img_count += 1
            continue

        yolo_lines = []
        for item in data.get("annotation", []):
            box = item.get("box")
            if not box or "label" not in box or "location" not in box:
                continue

            class_id = class_map[box["label"]]
            loc = box["location"][0]  # {"x": ..., "y": ..., "width": ..., "height": ...}

            x, y, w, h = loc["x"], loc["y"], loc["width"], loc["height"]

            # YOLO 형식(중심좌표 + 너비/높이)으로 변환 및 0~1 정규화
            x_center = (x + w / 2) / img_w
            y_center = (y + h / 2) / img_h
            norm_w = w / img_w
            norm_h = h / img_h

            # 좌표가 0~1 범위를 벗어나지 않도록 클리핑
            x_center = max(0.0, min(1.0, x_center))
            y_center = max(0.0, min(1.0, y_center))
            norm_w = max(0.0, min(1.0, norm_w))
            norm_h = max(0.0, min(1.0, norm_h))

            yolo_lines.append(
                f"{class_id} {x_center:.6f} {y_center:.6f} {norm_w:.6f} {norm_h:.6f}"
            )

        # .txt 저장
        txt_path = OUT_DIR / "labels" / split / f"{file_name}.txt"
        with open(txt_path, "w", encoding="utf-8") as f:
            f.write("\n".join(yolo_lines))

        # 이미지 복사
        shutil.copy(img_path, OUT_DIR / "images" / split / img_path.name)
        converted_count += 1

print(f"변환 완료: {converted_count}장 (이미지 누락 건너뜀: {missing_img_count}장)")
print("\n[data.yaml에 넣을 내용]")
print(f"nc: {len(class_names)}")
print(f"names: {class_names}")
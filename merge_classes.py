import glob
import os
import shutil

# 기존 15개 클래스 번호 -> 새 11개 클래스 번호 매핑
# 0: Base -> 0: Base
# 1: Baseball_ball -> 1: Baseball_ball
# 2: Bat -> 2: Bat
# 3: Batter -> 3: Batter
# 4: Catcher -> 4: Catcher
# 5: Fielder1, 6: Fielder2 -> 5: Fielder (병합)
# 7: Glove -> 6: Glove
# 8: Home_base -> 7: Home_base
# 9: Pitcher -> 8: Pitcher
# 10: Runner -> 9: Runner
# 11~14: Umpire1~4 -> 10: Umpire (병합)
class_map = {
    0: 0,
    1: 1,
    2: 2,
    3: 3,
    4: 4,
    5: 5,
    6: 5,   # Fielder2 -> Fielder
    7: 6,
    8: 7,
    9: 8,
    10: 9,
    11: 10,
    12: 10, # Umpire2 -> Umpire
    13: 10, # Umpire3 -> Umpire
    14: 10, # Umpire4 -> Umpire
}

src_root = "datasets"
dst_root = "datasets_merged"

for split in ["train", "val"]:
    # 이미지 폴더 복사
    src_img_dir = os.path.join(src_root, "images", split)
    dst_img_dir = os.path.join(dst_root, "images", split)
    if os.path.exists(src_img_dir):
        shutil.copytree(src_img_dir, dst_img_dir, dirs_exist_ok=True)

    # 라벨 파일 변환 저장
    src_lbl_dir = os.path.join(src_root, "labels", split)
    dst_lbl_dir = os.path.join(dst_root, "labels", split)
    os.makedirs(dst_lbl_dir, exist_ok=True)

    for txt_path in glob.glob(os.path.join(src_lbl_dir, "*.txt")):
        new_lines = []
        with open(txt_path, "r") as f:
            for line in f:
                parts = line.strip().split()
                if not parts:
                    continue
                old_id = int(parts[0])
                if old_id in class_map:
                    parts[0] = str(class_map[old_id])
                    new_lines.append(" ".join(parts))

        out_path = os.path.join(dst_lbl_dir, os.path.basename(txt_path))
        with open(out_path, "w") as f:
            f.write("\n".join(new_lines) + ("\n" if new_lines else ""))

print("클래스 병합 완료! 저장 위치:", dst_root)
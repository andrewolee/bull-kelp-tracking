"""
Convert the VIAME ground-truth CSV into a YOLO-format dataset.

Train/val split is time-based (by frame index), not random, since adjacent
frames in a 2fps video are near-duplicates -- a random split would leak val
examples into train and give an inflated, meaningless score.
"""

import csv
import os
from collections import defaultdict

import cv2

REPO_ROOT = os.path.join(os.path.dirname(__file__), "..", "..")
DATA_DIR = os.path.join(REPO_ROOT, "data", "viame_annotated_transect")
CSV_PATH = os.path.join(DATA_DIR, "annotations.viame.csv")
OUT_DIR = os.path.join(os.path.dirname(__file__), "dataset")

CLASSES = ["KE_stipe", "KE_SST", "KE_LBST", "CR_kelp"]
CLASS_TO_ID = {c: i for i, c in enumerate(CLASSES)}

VAL_FRAME_IDX_START = 320  # time-based split: frames >= this index go to val


def frame_idx_from_filename(filename):
    # "2022_8_15_09-59-38.jpg" -> 0 ; "2022_8_15_09-59-38_74.jpg" -> 37
    stem = filename.rsplit(".", 1)[0]
    parts = stem.rsplit("_", 1)
    if parts[-1].isdigit() and stem != parts[0]:
        suffix = int(parts[-1])
    else:
        suffix = 0
    return suffix // 2


def load_boxes_by_filename():
    boxes = defaultdict(list)
    with open(CSV_PATH) as f:
        reader = csv.reader(f)
        next(reader)
        next(reader)
        for row in reader:
            filename = row[1]
            x1, y1, x2, y2 = (float(v) for v in row[3:7])
            cat = row[9]
            if cat not in CLASS_TO_ID:
                continue
            boxes[filename].append((CLASS_TO_ID[cat], min(x1, x2), min(y1, y2), max(x1, x2), max(y1, y2)))
    return boxes


def main():
    boxes_by_filename = load_boxes_by_filename()
    all_images = sorted(
        f for f in os.listdir(DATA_DIR) if f.endswith(".jpg")
    )

    for split in ["train", "val"]:
        os.makedirs(os.path.join(OUT_DIR, "images", split), exist_ok=True)
        os.makedirs(os.path.join(OUT_DIR, "labels", split), exist_ok=True)

    counts = {"train": [0, 0], "val": [0, 0]}  # [num_images, num_boxes]

    for filename in all_images:
        frame_idx = frame_idx_from_filename(filename)
        split = "val" if frame_idx >= VAL_FRAME_IDX_START else "train"

        src_path = os.path.join(DATA_DIR, filename)
        img = cv2.imread(src_path)
        if img is None:
            continue
        h, w = img.shape[:2]

        link_path = os.path.join(OUT_DIR, "images", split, filename)
        if not os.path.exists(link_path):
            os.symlink(os.path.abspath(src_path), link_path)

        label_path = os.path.join(OUT_DIR, "labels", split, filename.rsplit(".", 1)[0] + ".txt")
        lines = []
        for cls_id, x1, y1, x2, y2 in boxes_by_filename.get(filename, []):
            x1c, y1c = max(0.0, x1), max(0.0, y1)
            x2c, y2c = min(float(w), x2), min(float(h), y2)
            if x2c <= x1c or y2c <= y1c:
                continue
            xc = (x1c + x2c) / 2 / w
            yc = (y1c + y2c) / 2 / h
            bw = (x2c - x1c) / w
            bh = (y2c - y1c) / h
            lines.append(f"{cls_id} {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f}")
        with open(label_path, "w") as lf:
            lf.write("\n".join(lines))

        counts[split][0] += 1
        counts[split][1] += len(lines)

    for split in ["train", "val"]:
        n_img, n_box = counts[split]
        print(f"{split}: {n_img} images, {n_box} boxes")

    yaml_path = os.path.join(OUT_DIR, "dataset.yaml")
    with open(yaml_path, "w") as f:
        f.write(f"path: {os.path.abspath(OUT_DIR)}\n")
        f.write("train: images/train\n")
        f.write("val: images/val\n")
        f.write(f"names: {CLASSES}\n")
    print(f"\nWrote {yaml_path}")


if __name__ == "__main__":
    main()

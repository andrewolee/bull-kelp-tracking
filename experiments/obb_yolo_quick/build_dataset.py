"""
Build a single-class YOLO-OBB dataset from the in-progress OBB relabeling
(DIVE Track JSON + VIAME CSV export, same raw video). This is a quick smoke
test of whether OBB training/inference works at all on our data -- not the
real category-aware comparison, so every box (stipe, bundle, crab) collapses
to one class.

Usage:
  python build_dataset.py --json TRACKS.json --csv TRACKS.csv --video RAW.mp4 --out OUT_DIR
"""
import argparse
import math
import os
import sys
from collections import defaultdict

import cv2

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "obb_sanity_check"))
from check_obb_crops import load_json_keyframes, load_csv_rows, interpolate_rotation, extract_frame

# This is a quick visual smoke test, not a metrics run -- train on
# everything labeled so far, no held-out split. Generalization gets
# checked by eye on unlabeled frames elsewhere in the video instead.


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", required=True)
    ap.add_argument("--csv", required=True)
    ap.add_argument("--video", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    json_tracks = load_json_keyframes(args.json)
    csv_tracks = load_csv_rows(args.csv)

    # frame_idx -> list of (cx, cy, w, h, angle_deg)
    boxes_by_frame = defaultdict(list)
    frame_timecode = {}

    for tid, csv_rows in csv_tracks.items():
        if tid not in json_tracks:
            continue
        keyframes = json_tracks[tid]["keyframes"]
        for frame_idx, timecode, x1, y1, x2, y2 in csv_rows:
            rotation_rad, _ = interpolate_rotation(frame_idx, keyframes)
            angle_deg = math.degrees(rotation_rad)
            cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
            w, h = abs(x2 - x1), abs(y2 - y1)
            boxes_by_frame[frame_idx].append((cx, cy, w, h, angle_deg))
            frame_timecode[frame_idx] = timecode

    frame_ids = sorted(boxes_by_frame.keys())
    print(f"{len(frame_ids)} labeled frames -> all used as train (no held-out split)")

    frame_cache_dir = os.path.join(args.out, "_frame_cache")
    os.makedirs(frame_cache_dir, exist_ok=True)

    for split, split_frames in [("train", set(frame_ids))]:
        img_dir = os.path.join(args.out, "images", split)
        lbl_dir = os.path.join(args.out, "labels", split)
        os.makedirs(img_dir, exist_ok=True)
        os.makedirs(lbl_dir, exist_ok=True)

        for frame_idx in split_frames:
            timecode = frame_timecode[frame_idx]
            frame = extract_frame(args.video, timecode, frame_cache_dir, frame_idx)
            h_img, w_img = frame.shape[:2]
            stem = f"frame_{frame_idx:05d}"

            cv2.imwrite(os.path.join(img_dir, f"{stem}.jpg"), frame)

            lines = []
            for cx, cy, w, h, angle_deg in boxes_by_frame[frame_idx]:
                rect = ((cx, cy), (w, h), angle_deg)
                corners = cv2.boxPoints(rect)
                norm = []
                for x, y in corners:
                    norm.append(min(max(x / w_img, 0.0), 1.0))
                    norm.append(min(max(y / h_img, 0.0), 1.0))
                lines.append("0 " + " ".join(f"{v:.6f}" for v in norm))

            with open(os.path.join(lbl_dir, f"{stem}.txt"), "w") as f:
                f.write("\n".join(lines) + "\n")

        print(f"{split}: {len(split_frames)} images/labels written to {img_dir} / {lbl_dir}")

    data_yaml = os.path.join(args.out, "data.yaml")
    with open(data_yaml, "w") as f:
        f.write(f"""path: {os.path.abspath(args.out)}
train: images/train
val: images/train
nc: 1
names: ['kelp']
""")
    print(f"data.yaml written to {data_yaml}")


if __name__ == "__main__":
    main()

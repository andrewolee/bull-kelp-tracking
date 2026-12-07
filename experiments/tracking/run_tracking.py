"""
Run the fine-tuned RF-DETR detector across all 392 frames of the VIAME transect,
feed detections into SORT, and save every tracked detection to a CSV for later
analysis (so re-analysis doesn't require re-running the expensive inference pass).
"""
import csv
import os
import glob

from rfdetr import RFDETRNano
from trackers import SORTTracker

REPO_ROOT = os.path.join(os.path.dirname(__file__), "..", "..")
DATA_DIR = os.path.join(REPO_ROOT, "data", "viame_annotated_transect")
CHECKPOINT = os.path.join(REPO_ROOT, "experiments", "rfdetr", "results", "checkpoint_best_ema.pth")
OUT_CSV = os.path.join(os.path.dirname(__file__), "sort_tracks.csv")
CLASSES = ["KE_stipe", "KE_SST", "KE_LBST", "CR_kelp"]


def frame_idx_from_filename(filename):
    stem = filename.rsplit(".", 1)[0]
    parts = stem.rsplit("_", 1)
    if parts[-1].isdigit() and stem != parts[0]:
        suffix = int(parts[-1])
    else:
        suffix = 0
    return suffix // 2


def main():
    all_images = sorted(
        glob.glob(os.path.join(DATA_DIR, "*.jpg")),
        key=lambda p: frame_idx_from_filename(os.path.basename(p)),
    )
    print(f"Found {len(all_images)} frames")

    model = RFDETRNano(pretrain_weights=CHECKPOINT, num_classes=len(CLASSES), device="mps")
    tracker = SORTTracker()

    rows = []
    total_detections = 0
    for path in all_images:
        frame_idx = frame_idx_from_filename(os.path.basename(path))
        filename = os.path.basename(path)
        detections = model.predict(path, threshold=0.3)
        total_detections += len(detections)
        tracked = tracker.update(detections)
        if tracked.tracker_id is not None:
            for tid, cls_id, conf, box in zip(
                tracked.tracker_id, tracked.class_id, tracked.confidence, tracked.xyxy
            ):
                rows.append([
                    frame_idx, filename, int(tid), int(cls_id),
                    float(conf), *[float(v) for v in box],
                ])

    with open(OUT_CSV, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["frame_idx", "filename", "track_id", "class_id", "confidence", "x1", "y1", "x2", "y2"])
        writer.writerows(rows)

    print(f"total raw detections (pre-tracking, thr=0.3): {total_detections}")
    print(f"total tracked rows written: {len(rows)}")
    print(f"saved to {OUT_CSV}")


if __name__ == "__main__":
    main()

"""
Compare predicted SORT tracks (minimum_consecutive_frames=2) against the real
VIAME ground-truth tracks, matching box-to-box per frame by IoU, then
aggregating to track-level correspondence.
"""
import csv
import os
from collections import defaultdict, Counter

import numpy as np
import supervision as sv
from trackers import SORTTracker

REPO_ROOT = os.path.join(os.path.dirname(__file__), "..", "..")
GT_CSV = os.path.join(REPO_ROOT, "data", "viame_annotated_transect", "annotations.viame.csv")
PRED_CSV = os.path.join(os.path.dirname(__file__), "sort_tracks.csv")

IOU_MATCH_THRESHOLD = 0.3


def box_iou(a, b):
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0, ix2 - ix1), max(0, iy2 - iy1)
    inter = iw * ih
    area_a = max(0, ax2 - ax1) * max(0, ay2 - ay1)
    area_b = max(0, bx2 - bx1) * max(0, by2 - by1)
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def load_gt():
    gt_by_frame = defaultdict(list)  # frame_idx -> list of (gt_track_id, bbox)
    gt_track_ids = set()
    with open(GT_CSV) as f:
        reader = csv.reader(f)
        next(reader)
        next(reader)
        for row in reader:
            track_id = row[0]
            frame_idx = int(row[2])
            x1, y1, x2, y2 = (float(v) for v in row[3:7])
            bbox = (min(x1, x2), min(y1, y2), max(x1, x2), max(y1, y2))
            gt_by_frame[frame_idx].append((track_id, bbox))
            gt_track_ids.add(track_id)
    return gt_by_frame, gt_track_ids


def load_predicted_tracks():
    rows = list(csv.DictReader(open(PRED_CSV)))
    by_frame = defaultdict(list)
    for r in rows:
        by_frame[int(r["frame_idx"])].append(r)

    tracker = SORTTracker(frame_rate=2.0, minimum_consecutive_frames=2)
    pred_by_frame = defaultdict(list)  # frame_idx -> list of (pred_track_id, bbox)

    for frame_idx in sorted(by_frame.keys()):
        frame_rows = by_frame[frame_idx]
        xyxy = np.array([[float(r["x1"]), float(r["y1"]), float(r["x2"]), float(r["y2"])] for r in frame_rows])
        class_id = np.array([int(r["class_id"]) for r in frame_rows])
        confidence = np.array([float(r["confidence"]) for r in frame_rows])
        dets = sv.Detections(xyxy=xyxy, class_id=class_id, confidence=confidence)
        tracked = tracker.update(dets)
        if tracked.tracker_id is not None:
            for tid, box in zip(tracked.tracker_id, tracked.xyxy):
                if tid != -1:
                    pred_by_frame[frame_idx].append((int(tid), tuple(box)))
    return pred_by_frame


def main():
    gt_by_frame, gt_track_ids = load_gt()
    pred_by_frame = load_predicted_tracks()

    # frame-level matching: for each predicted box, best-IoU gt box in same frame
    pred_to_gt_votes = defaultdict(Counter)  # pred_track_id -> Counter(gt_track_id -> frame count)
    gt_to_pred_votes = defaultdict(Counter)  # gt_track_id -> Counter(pred_track_id -> frame count)

    all_frames = set(gt_by_frame) | set(pred_by_frame)
    for frame_idx in all_frames:
        gt_boxes = gt_by_frame.get(frame_idx, [])
        pred_boxes = pred_by_frame.get(frame_idx, [])
        for pred_tid, pbox in pred_boxes:
            best_iou, best_gt = 0.0, None
            for gt_tid, gbox in gt_boxes:
                iou = box_iou(pbox, gbox)
                if iou > best_iou:
                    best_iou, best_gt = iou, gt_tid
            if best_gt is not None and best_iou >= IOU_MATCH_THRESHOLD:
                pred_to_gt_votes[pred_tid][best_gt] += 1
                gt_to_pred_votes[best_gt][pred_tid] += 1

    num_pred_tracks = len(set(tid for boxes in pred_by_frame.values() for tid, _ in boxes))
    matched_pred_tracks = len(pred_to_gt_votes)
    matched_gt_tracks = len(gt_to_pred_votes)

    print(f"Predicted tracks: {num_pred_tracks}")
    print(f"Predicted tracks matching >=1 real GT track (any frame, IoU>={IOU_MATCH_THRESHOLD}): {matched_pred_tracks} ({100*matched_pred_tracks/num_pred_tracks:.1f}%)")
    print(f"Real GT tracks matched by >=1 predicted track: {matched_gt_tracks} / {len(gt_track_ids)} ({100*matched_gt_tracks/len(gt_track_ids):.1f}%)")

    # purity: for matched predicted tracks, what fraction of their matched frames went to the dominant gt track
    purities = []
    for pred_tid, votes in pred_to_gt_votes.items():
        total = sum(votes.values())
        dominant = votes.most_common(1)[0][1]
        purities.append(dominant / total)
    if purities:
        print(f"Predicted-track purity (fraction of matched frames going to single dominant GT track): mean={np.mean(purities):.2f} median={np.median(purities):.2f}")

    # fragmentation: how many distinct predicted tracks does each matched GT track get split across
    frag = [len(preds) for preds in gt_to_pred_votes.values()]
    print(f"GT tracks split across >1 predicted track id: {sum(1 for f in frag if f > 1)} / {matched_gt_tracks}")
    print(f"Mean predicted-track-ids per matched GT track: {np.mean(frag):.2f}")


if __name__ == "__main__":
    main()

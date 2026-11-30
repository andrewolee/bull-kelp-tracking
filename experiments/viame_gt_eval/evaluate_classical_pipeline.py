"""
Evaluate the classical CV pipeline (Hough-line detector + Farneback optical
flow linking) from experiments/track_then_vote against REAL ground truth
from the VIAME-annotated transect, instead of eyeballing.

Two separate questions, scored independently:

(1) Detector recall/precision: for each annotated frame, does our line
    detector find *something* inside each real ground-truth box (recall),
    and how much of what it detects falls inside vs. outside any real box
    (rough precision)?

(2) Flow-linking quality: for consecutive frames within a real track, does
    warping the ground-truth box from frame i with optical flow land inside
    the ground-truth box in frame i+1 (IoU)? This isolates "does flow-based
    linking work" from "does our detector find the right thing" -- two
    different pipeline components, scored separately.

Usage: python evaluate_classical_pipeline.py
"""

import csv
import os
import sys
from collections import defaultdict

import cv2
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "track_then_vote"))
from track_then_vote import detect_vertical_lines, segments_to_mask, warp_mask_with_flow, mask_iou  # noqa: E402

DATA_DIR = os.path.join(os.path.dirname(__file__), "..", "..", "data", "viame_annotated_transect")
CSV_PATH = os.path.join(DATA_DIR, "annotations.viame.csv")

BOX_HIT_MIN_PIXELS = 20  # min overlapping detector-mask pixels inside a box to call it a "hit"
PRECISION_BOX_PAD = 15   # dilate GT boxes by this much before computing precision (detector line thickness)


def load_ground_truth():
    """Returns:
    gt_by_frame: filename -> list of (track_id, category, bbox)
    tracks: track_id -> ordered list of (frame_idx:int, filename, bbox)
    """
    gt_by_frame = defaultdict(list)
    tracks = defaultdict(list)
    with open(CSV_PATH) as f:
        reader = csv.reader(f)
        next(reader)
        next(reader)
        for row in reader:
            track_id = row[0]
            filename = row[1]
            frame_idx = int(row[2])
            x1, y1, x2, y2 = (int(float(v)) for v in row[3:7])
            cat = row[9]
            bbox = (min(x1, x2), min(y1, y2), max(x1, x2), max(y1, y2))
            gt_by_frame[filename].append((track_id, cat, bbox))
            tracks[track_id].append((frame_idx, filename, bbox))
    for t in tracks:
        tracks[t].sort(key=lambda x: x[0])
    return gt_by_frame, tracks


def box_to_mask(shape_hw, bbox, pad=0):
    h, w = shape_hw
    x1, y1, x2, y2 = bbox
    x1, y1 = max(0, x1 - pad), max(0, y1 - pad)
    x2, y2 = min(w, x2 + pad), min(h, y2 + pad)
    mask = np.zeros(shape_hw, dtype=np.uint8)
    mask[y1:y2, x1:x2] = 255
    return mask


def evaluate_detector(gt_by_frame):
    hits_by_cat = defaultdict(int)
    total_by_cat = defaultdict(int)
    total_detected_px = 0
    total_detected_px_inside_gt = 0

    frame_cache = {}

    for filename, boxes in gt_by_frame.items():
        path = os.path.join(DATA_DIR, filename)
        if not os.path.exists(path):
            continue
        bgr = cv2.imread(path)
        if bgr is None:
            continue
        segs, _ = detect_vertical_lines(bgr)
        mask = segments_to_mask(bgr.shape[:2], segs, thickness=6)
        frame_cache[filename] = (bgr.shape[:2], mask)

        gt_union_mask = np.zeros(bgr.shape[:2], dtype=np.uint8)
        for track_id, cat, bbox in boxes:
            total_by_cat[cat] += 1
            box_mask = box_to_mask(bgr.shape[:2], bbox, pad=0)
            overlap = int(np.logical_and(mask > 0, box_mask > 0).sum())
            if overlap >= BOX_HIT_MIN_PIXELS:
                hits_by_cat[cat] += 1
            gt_union_mask = np.maximum(gt_union_mask, box_to_mask(bgr.shape[:2], bbox, pad=PRECISION_BOX_PAD))

        detected_px = int((mask > 0).sum())
        inside_px = int(np.logical_and(mask > 0, gt_union_mask > 0).sum())
        total_detected_px += detected_px
        total_detected_px_inside_gt += inside_px

    print("=== Detector recall by category (does detector find anything in the real box?) ===")
    for cat in sorted(total_by_cat):
        h, t = hits_by_cat[cat], total_by_cat[cat]
        print(f"  {cat:10s}  {h:4d}/{t:4d}  ({100*h/t:.1f}%)")

    overall_h = sum(hits_by_cat.values())
    overall_t = sum(total_by_cat.values())
    print(f"  {'ALL':10s}  {overall_h:4d}/{overall_t:4d}  ({100*overall_h/overall_t:.1f}%)")

    precision = total_detected_px_inside_gt / max(1, total_detected_px)
    print()
    print(f"=== Rough precision (detected line pixels falling inside any GT box, padded {PRECISION_BOX_PAD}px) ===")
    print(f"  {total_detected_px_inside_gt} / {total_detected_px} pixels = {100*precision:.1f}%")
    print("  (rough: background may contain real unlabeled kelp outside these boxes too)")


def evaluate_flow_linking(tracks):
    ious = []
    linked_count = 0
    LINK_IOU_THRESHOLD = 0.3

    img_cache = {}

    def get_gray(filename):
        if filename not in img_cache:
            path = os.path.join(DATA_DIR, filename)
            bgr = cv2.imread(path)
            img_cache[filename] = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY) if bgr is not None else None
        return img_cache[filename]

    pairs_tested = 0
    for track_id, feats in tracks.items():
        for (idx_a, fname_a, box_a), (idx_b, fname_b, box_b) in zip(feats, feats[1:]):
            if idx_b - idx_a != 1:
                continue  # only test truly consecutive stills, not interpolated gaps
            if fname_a == fname_b:
                continue
            g0 = get_gray(fname_a)
            g1 = get_gray(fname_b)
            if g0 is None or g1 is None or g0.shape != g1.shape:
                continue
            pairs_tested += 1

            flow = cv2.calcOpticalFlowFarneback(g0, g1, None, 0.5, 3, 25, 3, 5, 1.2, 0)
            mask_a = box_to_mask(g0.shape, box_a)
            warped = warp_mask_with_flow(mask_a, flow)
            mask_b = box_to_mask(g1.shape, box_b)
            iou = mask_iou(warped, mask_b)
            ious.append(iou)
            if iou >= LINK_IOU_THRESHOLD:
                linked_count += 1

    print()
    print(f"=== Flow-linking quality on {pairs_tested} real consecutive same-track frame pairs ===")
    if ious:
        print(f"  mean IoU: {np.mean(ious):.3f}   median IoU: {np.median(ious):.3f}")
        print(f"  fraction with IoU >= {LINK_IOU_THRESHOLD}: {linked_count}/{len(ious)} ({100*linked_count/len(ious):.1f}%)")
    else:
        print("  no qualifying consecutive-frame pairs found")


def main():
    gt_by_frame, tracks = load_ground_truth()
    print(f"Loaded {len(gt_by_frame)} annotated frames, {len(tracks)} tracks\n")
    evaluate_detector(gt_by_frame)
    evaluate_flow_linking(tracks)


if __name__ == "__main__":
    main()

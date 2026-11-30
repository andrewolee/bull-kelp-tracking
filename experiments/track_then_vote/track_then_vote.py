"""
Track-then-vote pilot: classical CV, no deep learning.

Per frame: detect near-vertical thin line candidates (CLAHE contrast boost +
Canny edges + probabilistic Hough transform, filtered to near-vertical angle).
Between consecutive frames: dense optical flow (Farneback) warps frame i's
detection mask into frame i+1's coordinate space; overlap with frame i+1's
actual detections gives a temporal-consistency score. A frame's track-level
verdict can be "confirmed" via a flow-consistent neighbor even if its own
per-frame detector found little.

Usage: python track_then_vote.py
"""

import glob
import os

import cv2
import numpy as np

FRAMES_DIR = os.path.join(os.path.dirname(__file__), "frames")
OUT_DIR = os.path.join(os.path.dirname(__file__), "out")
os.makedirs(OUT_DIR, exist_ok=True)

# near-vertical angle tolerance (degrees from vertical)
ANGLE_TOL_DEG = 22
MIN_LINE_LEN = 60
MAX_LINE_GAP = 12
HOUGH_THRESHOLD = 40
IOU_LINK_THRESHOLD = 0.08  # min overlap to call two frames' detections "same structure"


def load_frames():
    paths = sorted(glob.glob(os.path.join(FRAMES_DIR, "*.jpg")))
    frames = [cv2.imread(p) for p in paths]
    names = [os.path.basename(p) for p in paths]
    return names, frames


def detect_vertical_lines(bgr):
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
    gray_eq = clahe.apply(gray)
    gray_eq = cv2.GaussianBlur(gray_eq, (3, 3), 0)

    edges = cv2.Canny(gray_eq, 40, 120)

    lines = cv2.HoughLinesP(
        edges,
        rho=1,
        theta=np.pi / 180,
        threshold=HOUGH_THRESHOLD,
        minLineLength=MIN_LINE_LEN,
        maxLineGap=MAX_LINE_GAP,
    )

    vertical_segments = []
    if lines is not None:
        lines = lines.reshape(-1, 4)
        for line in lines:
            x1, y1, x2, y2 = line
            dx, dy = x2 - x1, y2 - y1
            length = float(np.hypot(dx, dy))
            if length < MIN_LINE_LEN:
                continue
            angle_from_vertical = abs(90 - np.degrees(np.arctan2(abs(dy), abs(dx) + 1e-6)))
            if angle_from_vertical <= ANGLE_TOL_DEG:
                vertical_segments.append((x1, y1, x2, y2, length))

    return vertical_segments, edges


def segments_to_mask(shape_hw, segments, thickness=6):
    mask = np.zeros(shape_hw, dtype=np.uint8)
    for x1, y1, x2, y2, _ in segments:
        cv2.line(mask, (x1, y1), (x2, y2), 255, thickness)
    return mask


def warp_mask_with_flow(mask, flow):
    h, w = mask.shape
    grid_x, grid_y = np.meshgrid(np.arange(w), np.arange(h))
    map_x = (grid_x + flow[..., 0]).astype(np.float32)
    map_y = (grid_y + flow[..., 1]).astype(np.float32)
    warped = cv2.remap(mask, map_x, map_y, interpolation=cv2.INTER_LINEAR)
    return warped


def mask_iou(mask_a, mask_b):
    a = mask_a > 0
    b = mask_b > 0
    union = np.logical_or(a, b).sum()
    if union == 0:
        return 0.0
    inter = np.logical_and(a, b).sum()
    return inter / union


def draw_overlay(bgr, segments, out_path, label=""):
    vis = bgr.copy()
    for x1, y1, x2, y2, length in segments:
        cv2.line(vis, (x1, y1), (x2, y2), (0, 0, 255), 3)
    cv2.putText(
        vis, label, (20, 60), cv2.FONT_HERSHEY_SIMPLEX, 1.4, (0, 255, 255), 3, cv2.LINE_AA
    )
    cv2.imwrite(out_path, vis)


def main():
    names, frames = load_frames()
    n = len(frames)
    print(f"Loaded {n} frames: {names}\n")

    all_segments = []
    all_masks = []
    for name, bgr in zip(names, frames):
        segs, _ = detect_vertical_lines(bgr)
        mask = segments_to_mask(bgr.shape[:2], segs)
        all_segments.append(segs)
        all_masks.append(mask)
        draw_overlay(
            bgr, segs, os.path.join(OUT_DIR, f"detect_{name}"),
            label=f"own candidates: {len(segs)}",
        )

    # per-frame own score = number of near-vertical candidate segments
    own_counts = [len(s) for s in all_segments]

    # consecutive-frame flow consistency (classical dense optical flow, no learning)
    consistency = [None] * n  # consistency[i] = (iou_with_prev, iou_with_next)
    prev_iou = [0.0] * n
    next_iou = [0.0] * n

    for i in range(n - 1):
        g0 = cv2.cvtColor(frames[i], cv2.COLOR_BGR2GRAY)
        g1 = cv2.cvtColor(frames[i + 1], cv2.COLOR_BGR2GRAY)
        flow = cv2.calcOpticalFlowFarneback(
            g0, g1, None, 0.5, 3, 25, 3, 5, 1.2, 0
        )
        warped_mask_i_into_ip1 = warp_mask_with_flow(all_masks[i], flow)
        iou = mask_iou(warped_mask_i_into_ip1, all_masks[i + 1])
        next_iou[i] = iou
        prev_iou[i + 1] = iou

    # track-aggregated verdict: a frame counts as "track-confirmed" if it has its
    # own candidates, OR a flow-consistent neighbor had candidates that project
    # into this frame with enough overlap (temporal evidence borrowed from neighbor).
    track_confirmed = []
    for i in range(n):
        own_hit = own_counts[i] >= 3  # own-frame threshold: at least 3 near-vertical segments
        neighbor_support = (prev_iou[i] >= IOU_LINK_THRESHOLD) or (next_iou[i] >= IOU_LINK_THRESHOLD)
        track_confirmed.append(own_hit or (neighbor_support and own_counts[i] >= 1))

    print(f"{'frame':30s} {'own_segs':>8s} {'own_hit':>8s} {'prev_iou':>9s} {'next_iou':>9s} {'track_confirmed':>16s}")
    for i, name in enumerate(names):
        own_hit = own_counts[i] >= 3
        print(
            f"{name:30s} {own_counts[i]:8d} {str(own_hit):>8s} "
            f"{prev_iou[i]:9.3f} {next_iou[i]:9.3f} {str(track_confirmed[i]):>16s}"
        )

    flips = [
        names[i] for i in range(n)
        if track_confirmed[i] and own_counts[i] < 3
    ]
    print(f"\nFrames flipped from 'own-frame: no/weak hit' to 'track-confirmed: yes': {flips}")
    print(f"Overlay images with detected candidate lines written to: {OUT_DIR}")


if __name__ == "__main__":
    main()

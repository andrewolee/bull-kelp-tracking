"""
Sanity-check OBB labels: extract the exact per-frame crop inside each oriented
box (including DIVE-interpolated frames, not just keyframes) and flag any
crop where no line-like structure is found at all. Thin OBB boxes have very
little margin for error -- a slightly-off angle or width can shift the box
clear of the actual stipe with no overlap-based warning sign.

Needs two exports of the same track(s) from DIVE:
  - Track JSON: authoritative source of which frames are real keyframes and
    their rotation (every listed feature is a keyframe; a keyframe with no
    rotation attribute means rotation 0, confirmed against real labels).
  - VIAME CSV: authoritative source of per-frame baked box position for
    every frame (keyframed or interpolated) -- DIVE already interpolates
    position correctly, confirmed against real exports.
Position comes straight from the CSV. Rotation is looked up from the JSON's
keyframes and, for frames that aren't keyframes, interpolated ourselves
(shortest signed path, modulo 180 degrees, since a rectangle rotated 180
degrees looks identical).

Flagged crops (and a handful of random non-flagged ones, for comparison) are
written out full-frame + cropped so you can eyeball whether the extraction
itself lined up before trusting any flags -- the rotation sign/direction
used here to undo DIVE's rotation hasn't been visually confirmed yet.

Usage:
  python check_obb_crops.py --json TRACKS.json --csv TRACKS.csv --video RAW.mp4 --out OUT_DIR
"""
import argparse
import bisect
import csv
import json
import math
import os
import subprocess

import cv2
import numpy as np

# crop-local line check (separate constants from track_then_vote.py's
# full-frame detector -- these are tuned for small, already-aligned crops)
HOUGH_THRESHOLD = 12
MAX_LINE_GAP = 8
ANGLE_TOL_DEG = 35  # tolerance from vertical, generous since derotation may be imperfect
PAD_FRAC_W = 0.6   # extra width padding, fraction of box width
PAD_FRAC_H = 0.15  # extra height padding, fraction of box height
MIN_PAD_PX = 12
NUM_RANDOM_SAMPLES = 6  # non-flagged crops to save anyway, for spot-checking alignment


def load_json_keyframes(json_path):
    """track_id -> sorted list of (frame_idx, rotation_radians, category)"""
    data = json.load(open(json_path))
    tracks = {}
    for tid, t in data["tracks"].items():
        cat = t["confidencePairs"][0][0] if t.get("confidencePairs") else "unknown"
        feats = []
        for f in t["features"]:
            rot = (f.get("attributes") or {}).get("rotation", 0.0) or 0.0
            feats.append((f["frame"], rot))
        feats.sort()
        tracks[int(tid)] = {"keyframes": feats, "category": cat}
    return tracks


def load_csv_rows(csv_path):
    """track_id -> sorted list of (frame_idx, timecode, x1, y1, x2, y2)"""
    tracks = {}
    with open(csv_path) as f:
        reader = csv.reader(f)
        next(reader)  # header comment
        next(reader)  # metadata comment
        for row in reader:
            tid = int(row[0])
            timecode = row[1]
            frame_idx = int(row[2])
            x1, y1, x2, y2 = (float(v) for v in row[3:7])
            tracks.setdefault(tid, []).append((frame_idx, timecode, x1, y1, x2, y2))
    for tid in tracks:
        tracks[tid].sort()
    return tracks


def interpolate_rotation(frame_idx, keyframes):
    """Shortest-path circular interpolation, modulo pi (180 degrees)."""
    frames = [f for f, _ in keyframes]
    rotations = [r for _, r in keyframes]

    i = bisect.bisect_left(frames, frame_idx)
    if i < len(frames) and frames[i] == frame_idx:
        return rotations[i], True  # exact keyframe, not interpolated

    if i == 0:
        return rotations[0], False
    if i == len(frames):
        return rotations[-1], False

    f0, f1 = frames[i - 1], frames[i]
    r0, r1 = rotations[i - 1], rotations[i]
    t = (frame_idx - f0) / (f1 - f0)

    diff = (r1 - r0 + math.pi / 2) % math.pi - math.pi / 2  # shortest signed diff, mod pi
    return r0 + diff * t, False


def extract_frame(video_path, timecode, frame_cache_dir, frame_idx):
    cache_path = os.path.join(frame_cache_dir, f"frame_{frame_idx:05d}.jpg")
    if os.path.exists(cache_path):
        return cv2.imread(cache_path)
    subprocess.run(
        ["ffmpeg", "-y", "-ss", timecode, "-i", video_path, "-frames:v", "1", "-q:v", "2", cache_path],
        check=True, capture_output=True,
    )
    return cv2.imread(cache_path)


def rotated_crop(frame, cx, cy, w, h, angle_deg):
    """De-rotate the frame around (cx, cy) by -angle_deg, then crop an
    axis-aligned padded window around the same center."""
    fh, fw = frame.shape[:2]
    M = cv2.getRotationMatrix2D((cx, cy), angle_deg, 1.0)
    rotated = cv2.warpAffine(frame, M, (fw, fh))

    half_w = w / 2 + max(PAD_FRAC_W * w, MIN_PAD_PX)
    half_h = h / 2 + max(PAD_FRAC_H * h, MIN_PAD_PX)
    x0, x1 = int(max(0, cx - half_w)), int(min(fw, cx + half_w))
    y0, y1 = int(max(0, cy - half_h)), int(min(fh, cy + half_h))
    return rotated[y0:y1, x0:x1]


def has_strip_contrast(crop_bgr, box_w, z_threshold=1.2):
    """Compare the central strip (the box's own width) against the left/right
    padding margins, which are background-only by construction. Catches
    faint stipes that Hough can't trace a clean line through."""
    gray = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    h, w = gray.shape
    pad = (w - box_w) / 2
    if pad < 4:
        return False, 0.0  # not enough margin to compare

    left = gray[:, : int(pad)]
    right = gray[:, int(w - pad) :]
    center = gray[:, int(pad) : int(pad + box_w)]
    bg = np.concatenate([left.ravel(), right.ravel()])
    bg_mean, bg_std = bg.mean(), bg.std()

    # per-row difference, so a stipe covering only part of the crop's height
    # still shows up rather than being diluted by rows with no kelp at all
    row_diff = np.abs(center.mean(axis=1) - bg_mean)
    z = row_diff.max() / (bg_std + 1e-3)
    return z >= z_threshold, float(z)


def has_line_evidence(crop_bgr, min_line_len):
    gray = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2GRAY)
    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
    gray_eq = clahe.apply(gray)
    edges = cv2.Canny(gray_eq, 40, 120)

    lines = cv2.HoughLinesP(
        edges, rho=1, theta=np.pi / 180, threshold=HOUGH_THRESHOLD,
        minLineLength=min_line_len, maxLineGap=MAX_LINE_GAP,
    )
    if lines is None:
        return False, 0
    count = 0
    for x1, y1, x2, y2 in lines.reshape(-1, 4):
        angle_from_vertical = abs(90 - math.degrees(math.atan2(abs(y2 - y1), abs(x2 - x1) + 1e-6)))
        if angle_from_vertical <= ANGLE_TOL_DEG:
            count += 1
    return count > 0, count


def draw_box_overlay(frame, cx, cy, w, h, angle_deg):
    rect = ((cx, cy), (w, h), angle_deg)
    box = cv2.boxPoints(rect).astype(int)
    vis = frame.copy()
    cv2.drawContours(vis, [box], 0, (0, 0, 255), 3)
    return vis


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", required=True, help="DIVE Track JSON export")
    ap.add_argument("--csv", required=True, help="DIVE VIAME CSV export (same tracks)")
    ap.add_argument("--video", required=True, help="raw source video")
    ap.add_argument("--out", required=True, help="output directory")
    args = ap.parse_args()

    json_tracks = load_json_keyframes(args.json)
    csv_tracks = load_csv_rows(args.csv)

    frame_cache_dir = os.path.join(args.out, "_frame_cache")
    os.makedirs(frame_cache_dir, exist_ok=True)

    summary_rows = []
    for tid, csv_rows in csv_tracks.items():
        if tid not in json_tracks:
            print(f"track {tid}: no matching JSON track, skipping")
            continue
        keyframes = json_tracks[tid]["keyframes"]
        category = json_tracks[tid]["category"]

        flagged_dir = os.path.join(args.out, f"track_{tid}", "flagged")
        sample_dir = os.path.join(args.out, f"track_{tid}", "random_sample")
        os.makedirs(flagged_dir, exist_ok=True)
        os.makedirs(sample_dir, exist_ok=True)

        results = []
        for frame_idx, timecode, x1, y1, x2, y2 in csv_rows:
            rotation_rad, is_keyframe = interpolate_rotation(frame_idx, keyframes)
            angle_deg = math.degrees(rotation_rad)

            cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
            w, h = abs(x2 - x1), abs(y2 - y1)

            frame = extract_frame(args.video, timecode, frame_cache_dir, frame_idx)
            # cv2.boxPoints' RotatedRect angle is clockwise-positive, but
            # cv2.getRotationMatrix2D is counter-clockwise-positive -- same
            # sign here undoes the tilt, confirmed against a synthetic
            # known-angle box (naively negating doubles the tilt instead)
            crop = rotated_crop(frame, cx, cy, w, h, angle_deg)
            min_line_len = max(15.0, 0.4 * h)
            line_found, line_count = has_line_evidence(crop, min_line_len)
            contrast_found, contrast_z = has_strip_contrast(crop, w)
            found = line_found or contrast_found

            results.append({
                "track_id": tid, "frame_idx": frame_idx, "category": category,
                "rotation_rad": rotation_rad, "is_keyframe": is_keyframe,
                "line_count": line_count, "contrast_z": contrast_z, "flagged": not found,
                "crop": crop, "frame": frame, "cx": cx, "cy": cy, "w": w, "h": h,
                "angle_deg": angle_deg,
            })

        flagged = [r for r in results if r["flagged"]]
        others = [r for r in results if not r["flagged"]]
        sample = others[:: max(1, len(others) // NUM_RANDOM_SAMPLES)][:NUM_RANDOM_SAMPLES]

        for r in flagged:
            tag = f"frame_{r['frame_idx']:05d}"
            cv2.imwrite(os.path.join(flagged_dir, f"{tag}_crop.jpg"), r["crop"])
            overlay = draw_box_overlay(r["frame"], r["cx"], r["cy"], r["w"], r["h"], r["angle_deg"])
            cv2.imwrite(os.path.join(flagged_dir, f"{tag}_full.jpg"), overlay)

        for r in sample:
            tag = f"frame_{r['frame_idx']:05d}"
            cv2.imwrite(os.path.join(sample_dir, f"{tag}_crop.jpg"), r["crop"])
            overlay = draw_box_overlay(r["frame"], r["cx"], r["cy"], r["w"], r["h"], r["angle_deg"])
            cv2.imwrite(os.path.join(sample_dir, f"{tag}_full.jpg"), overlay)

        summary_rows.extend(results)
        print(f"track {tid} ({category}): {len(results)} frames, {len(flagged)} flagged -> {flagged_dir}")

    summary_path = os.path.join(args.out, "summary.csv")
    with open(summary_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["track_id", "frame_idx", "category", "rotation_rad", "is_keyframe", "line_count", "contrast_z", "flagged"])
        for r in summary_rows:
            writer.writerow([r["track_id"], r["frame_idx"], r["category"], r["rotation_rad"], r["is_keyframe"], r["line_count"], round(r["contrast_z"], 2), r["flagged"]])
    print(f"\nFull summary: {summary_path}")
    print("Before trusting any flags: check a few 'random_sample' crops first to confirm the de-rotation lined up with the actual stipe.")


if __name__ == "__main__":
    main()

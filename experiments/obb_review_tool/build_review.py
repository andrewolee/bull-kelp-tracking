"""
Build a simple local HTML viewer to scrub through a single track's frames
at a time, zoomed in around that track's box -- full 3840x2160 frames with
a thin, small, rotated box are unreviewable without constant manual zoom,
so each frame gets pre-cropped server-side with padding proportional to
box size (small stipes get zoomed way in, bigger boxes don't over-crop).

Usage:
  python build_review.py --json TRACKS.json --csv TRACKS.csv --video RAW.mp4 --out OUT_DIR
  cd OUT_DIR && python3 -m http.server 8000
  open http://localhost:8000
"""
import argparse
import json
import math
import os
import sys

import cv2

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "obb_sanity_check"))
from check_obb_crops import load_json_keyframes, load_csv_rows, interpolate_rotation, extract_frame

PAD_FRAC_W = 3.0
PAD_FRAC_H = 0.6
MIN_PAD_PX = 150

INDEX_HTML = """<!doctype html>
<html>
<head>
<meta charset="utf-8">
<title>OBB label review</title>
<style>
  body { font-family: sans-serif; background: #111; color: #eee; margin: 0; padding: 12px; }
  #stage { position: relative; display: inline-block; max-width: 90vw; }
  #stage img { display: block; max-width: 100%; max-height: 75vh; }
  svg { position: absolute; top: 0; left: 0; width: 100%; height: 100%; }
  polygon { fill: none; stroke: #ff5555; stroke-width: 3; }
  #controls { margin-bottom: 10px; display: flex; gap: 10px; align-items: center; flex-wrap: wrap; }
  button { font-size: 16px; padding: 4px 12px; }
  select { font-size: 16px; }
  input[type=range] { width: 400px; }
  #info { font-size: 14px; color: #aaa; margin-top: 6px; }
</style>
</head>
<body>
  <div id="controls">
    <label>Track: <select id="trackSelect"></select></label>
    <button id="prev">&larr; prev frame</button>
    <input type="range" id="slider" min="0" value="0">
    <button id="next">next frame &rarr;</button>
  </div>
  <div id="stage">
    <img id="frameImg">
    <svg id="overlay" preserveAspectRatio="xMidYMid meet"></svg>
  </div>
  <div id="info"></div>

<script>
let manifest = null;
let trackIds = [];
let idx = 0;

async function load() {
  manifest = await (await fetch("manifest.json")).json();
  trackIds = Object.keys(manifest.tracks).sort((a,b) => a - b);
  const sel = document.getElementById("trackSelect");
  sel.innerHTML = trackIds.map(id =>
    `<option value="${id}">track ${id} (${manifest.tracks[id].category}, ${manifest.tracks[id].frames.length} frames)</option>`
  ).join("");
  sel.onchange = () => { idx = 0; renderSlider(); render(); };
  renderSlider();
  render();
}

function currentTrack() {
  return manifest.tracks[document.getElementById("trackSelect").value];
}

function renderSlider() {
  document.getElementById("slider").max = currentTrack().frames.length - 1;
  document.getElementById("slider").value = idx;
}

function render() {
  const track = currentTrack();
  const f = track.frames[idx];
  const img = document.getElementById("frameImg");
  img.src = f.image;
  document.getElementById("slider").value = idx;
  document.getElementById("info").textContent =
    `frame ${f.frame_idx}  (${idx + 1} / ${track.frames.length})  crop ${f.crop_w}x${f.crop_h}`;

  const svg = document.getElementById("overlay");
  svg.setAttribute("viewBox", `0 0 ${f.crop_w} ${f.crop_h}`);
  svg.innerHTML = "";
  const poly = document.createElementNS("http://www.w3.org/2000/svg", "polygon");
  poly.setAttribute("points", f.corners.map(p => p.join(",")).join(" "));
  svg.appendChild(poly);
}

document.getElementById("prev").onclick = () => { idx = Math.max(0, idx - 1); render(); };
document.getElementById("next").onclick = () => { idx = Math.min(currentTrack().frames.length - 1, idx + 1); render(); };
document.getElementById("slider").oninput = (e) => { idx = parseInt(e.target.value, 10); render(); };
document.addEventListener("keydown", (e) => {
  if (e.key === "ArrowLeft") { idx = Math.max(0, idx - 1); render(); }
  if (e.key === "ArrowRight") { idx = Math.min(currentTrack().frames.length - 1, idx + 1); render(); }
});

load();
</script>
</body>
</html>
"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", required=True)
    ap.add_argument("--csv", required=True)
    ap.add_argument("--video", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    json_tracks = load_json_keyframes(args.json)
    csv_tracks = load_csv_rows(args.csv)

    crops_dir = os.path.join(args.out, "crops")
    os.makedirs(crops_dir, exist_ok=True)
    frame_cache_dir = os.path.join(args.out, "_frame_cache")
    os.makedirs(frame_cache_dir, exist_ok=True)

    manifest_tracks = {}
    for tid, csv_rows in csv_tracks.items():
        if tid not in json_tracks:
            continue
        keyframes = json_tracks[tid]["keyframes"]
        category = json_tracks[tid]["category"]

        track_frames = []
        for frame_idx, timecode, x1, y1, x2, y2 in csv_rows:
            rotation_rad, _ = interpolate_rotation(frame_idx, keyframes)
            angle_deg = math.degrees(rotation_rad)
            cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
            w, h = abs(x2 - x1), abs(y2 - y1)

            frame = extract_frame(args.video, timecode, frame_cache_dir, frame_idx)
            fh, fw = frame.shape[:2]

            half_w = w / 2 + max(PAD_FRAC_W * w, MIN_PAD_PX)
            half_h = h / 2 + max(PAD_FRAC_H * h, MIN_PAD_PX)
            x0, x1c = int(max(0, cx - half_w)), int(min(fw, cx + half_w))
            y0, y1c = int(max(0, cy - half_h)), int(min(fh, cy + half_h))
            crop = frame[y0:y1c, x0:x1c]

            corners = cv2.boxPoints(((cx - x0, cy - y0), (w, h), angle_deg)).tolist()

            stem = f"{tid}_{frame_idx:05d}.jpg"
            cv2.imwrite(os.path.join(crops_dir, stem), crop)

            track_frames.append({
                "frame_idx": frame_idx,
                "image": f"crops/{stem}",
                "corners": corners,
                "crop_w": crop.shape[1],
                "crop_h": crop.shape[0],
            })

        manifest_tracks[str(tid)] = {"category": category, "frames": track_frames}

    with open(os.path.join(args.out, "manifest.json"), "w") as f:
        json.dump({"tracks": manifest_tracks}, f)

    with open(os.path.join(args.out, "index.html"), "w") as f:
        f.write(INDEX_HTML)

    print(f"{len(manifest_tracks)} tracks written to {args.out}")
    print(f"cd {args.out} && python3 -m http.server 8000")
    print("then open http://localhost:8000")


if __name__ == "__main__":
    main()

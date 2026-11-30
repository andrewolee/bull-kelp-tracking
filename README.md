# bull-kelp-tracking

Exploring computer-vision approaches for detecting and tracking individual bull kelp stipes (and tangled "bundles" of stipes) in Seattle Aquarium CCR's forward-facing ROV video, as a possible automated alternative to their current manual stipe-counting process.

## Background

Source: [Seattle Aquarium CCR 1-pager on bull kelp tracking](https://github.com/Seattle-Aquarium/CCR_development/blob/main/1-pagers/bull_kelp_tracking.md), posted ~2 years ago, explicitly unsolved:

> Proposed Solution: Unknown. As field biologists, our expertise in this domain is limited. We are open to ideas.

**The task:** estimate kelp abundance/density by counting stipes (the "tree trunk" analog of kelp) from forward-facing ROV video. Currently done entirely by manual video review + Excel. The CCR team defined three categories:

- `KE_stipe` — a single stipe
- `KE_SBST` — small bundle, 2-3 stipes
- `KE_LBST` — large bundle, 4+ stipes

It's unknown whether these categories are even resolvable by computer vision.

**What they tried:** [VIAME](https://github.com/VIAME/VIAME) (Kitware's open-source annotation/detection platform) — got as far as one fully manually-annotated transect, then paused to seek outside input rather than committing further.

**Why it's hard, per the CCR team:**
- Stipes are thin, low-texture vertical lines — a visually atypical detection target
- Needs frame-to-frame object tracking, not just per-frame detection, since the ROV passes through the scene
- Detection difficulty changes with distance — stipes resolve as the ROV approaches
- Variable contrast: the same stipe can sit against open water (high contrast) or seafloor (low contrast, similar color)
- Tangled bundles of 2-3 or 4+ stipes — unclear if CV can resolve bundle size or individual counts within a bundle
- Stipes can run horizontal in thick kelp, not just vertical
- Frame-extraction-interval tradeoff: sparse (10s) risks missing stipes; dense (1s) explodes manual annotation labor. Their tentative answer: ~2 second interval.

## Status (confirmed 2026-11-16)

The problem is still genuinely open and unclaimed:

- The 1-pager file itself hasn't been edited since Dec 2024, and is still listed as an active/unresolved item in `CCR_development`'s README.
- No GitHub issue in that repo mentions "stipe" or "VIAME".
- A separate, more active repo, [`CCR_kelp_feature_detection`](https://github.com/Seattle-Aquarium/CCR_kelp_feature_detection) (last commit July 2025), exists but tackles a *different* problem — photogrammetry/3D reconstruction and percent-cover classification via CoralNet-Toolbox, not stipe detection/tracking.

So: nobody else at CCR appears to be actively working this specific problem.

## Sample data

Links from the 1-pager, verified reachable:

- **Still images**: [Dropbox folder](https://www.dropbox.com/scl/fo/tb4zhxbxcydjcw2ulzn2x/AI6hLC_uTVSKmR7yAzxr_oA?rlkey=r5gdlz5lt1hvicb9o6ueq0ofh&dl=0) — the share link actually serves the whole folder as a zip. 96 real JPGs from Centennial Park, Sept–Oct 2022.
- **Raw video**: [Google Drive](https://drive.google.com/file/d/1RK28xmY8yo-FMqfbQtPPxmdujq9r2AEu/view?usp=drive_link), `2022_8_15_forward_Centennial_Park_1.mp4` — 4K/30fps, 4.1GB. Confirmed public/downloadable, not yet pulled down (large).
- **VIAME annotated transect**: [viame.kitware.com viewer](https://viame.kitware.com/#/viewer/6650f76027e66d3c73937562) — runs on Kitware's Girder+DIVE platform. Folder *metadata* is public via the REST API, but actual images/annotation tracks require a (free) account login. Downloaded via the browser UI's export; see **Ground truth dataset** below.

## Dataset quality findings

The Dropbox folder is **not a curated stipe dataset** — it's a general ROV photo dump spanning 5 separate dives (Sept 26, Sept 29, Oct 6, Oct 10, Oct 11, 2022).

### Baseline pass: manual (VLM) review of all 96 stills

As an informal baseline, each of the 96 images was visually reviewed (by Claude, a vision-capable LLM) and bucketed into one of three categories: a clear, unambiguous stipe or bundle; an ambiguous thin line that could be a stipe or could be fishing line/rope/mooring line (genuinely hard to call from a still); or no kelp stipe visible at all. Approximate results:

| Verdict | Count | % |
|---|---|---|
| Clear, unambiguous stipe/bundle | ~9 | ~9% |
| Ambiguous (stipe vs. rope/line, can't tell from a still) | ~41 | ~43% |
| None — not kelp at all, or no stipe visible | ~47 | ~49% |

(Counts are approximate — this was a per-frame judgment call, not a precise audit, and the Ambiguous/Clear boundary is fuzzy by nature.)

**Only about 1 in 10 frames in this "stipe sample" folder shows an unambiguous stipe.** One entire 11-image cluster (filenames timestamped `10-27-39`) turned out to be a rocky-wall/anemone habitat with zero stipes — plumose anemones, bare rock, small fish, no kelp in frame at all. The clearest positive examples shared a specific pattern: a kelp crab clinging to a multi-strand bundle, photographed against open water (high contrast) with a fish in frame for scale.

Practical implications for any CV approach:
1. **Plumose anemones are a visual confusable class** — a stalk with a frilly/bulbous top, easy to mistake for a stipe-with-blade at a glance.
2. **Class imbalance is severe** — roughly half of frames have no stipe at all, and these still need correct handling (true negatives), not just filtering out.
3. **Rope/line vs. stipe disambiguation is a real, dominant problem** — at ~43% of frames, "is this a stipe or a mooring line" was the single most common judgment call, not an edge case.
4. A VLM-based zero-shot classifier (used here as the baseline) is plausible for the coarse presence/absence call, but its reliability on the harder count-bucket distinction (single vs. small vs. large bundle) was not tested rigorously here and would need ground-truth comparison.

## Ground truth dataset (VIAME-annotated transect)

Downloaded (with a free viame.kitware.com account, via the browser export feature) the one transect CCR fully hand-annotated before pausing. Lives in `data/viame_annotated_transect/` (images gitignored — 480MB, re-downloadable; `config.json` / `annotations.dive.json` / `annotations.viame.csv` are committed).

- **392 frames, sampled at 2fps** (~0.5s apart, ~3.3 minutes of transect) — denser than the "~2 second interval" the 1-pager proposes for production, likely because this pilot prioritized tracking continuity.
- **127 distinct tracked objects, 630 bounding-box annotations, across 256/392 frames** (the other ~35% of frames have no kelp at all — real, substantial class imbalance, consistent with what the manual VLM review found on the separate Dropbox sample).
- **Category breakdown:**

  | Category | Count | Meaning |
  |---|---|---|
  | `KE_stipe` | 539 | single stipe |
  | `KE_SST` | 44 | small bundle (CCR's actual label — the 1-pager's prose calls it `KE_SBST`) |
  | `KE_LBST` | 41 | large bundle |
  | `CR_kelp` | 6 | crab-on-kelp — **a 4th category not mentioned in the 1-pager**, tagged separately from the stipe itself |

- **No exact stipe counts exist anywhere, even here** — checked the full per-track `attributes` field in the JSON export and it's empty on every track. CCR's own trained annotators only ever recorded the coarse 3-bucket category, never counted individual stipes within a bundle. This settles that question: exact counting was never attempted by anyone, not just us.
- Visually spot-checking one real `KE_LBST` example (crop in `experiments/track_then_vote/out/gt_examples/`) showed only ~4-6 distinguishable strands, not the dense 20-30-strand tangle "large bundle" might suggest — their real threshold is close to the literal "4 or more," not a looser visual-mass judgment call.

## Experiments

### 1. Track-then-vote pilot (classical CV, no deep learning)

Hypothesis: ambiguity in a single still (is this a stipe or a rope?) often resolves once you see the same object tracked across several frames. Code in `experiments/track_then_vote/`: a Hough-line detector (CLAHE contrast boost + Canny edges + probabilistic Hough transform, filtered to near-vertical angle) finds per-frame candidate stipe-like line segments; Farneback dense optical flow links candidate masks across consecutive frames via warp + IoU.

Informal pilot on a 7-frame sequence (eyeballed, pre-ground-truth): confirmed the line detector correctly concentrates on the real stipe bundle (not scattered background noise), but also surfaced a concrete false positive — it mistook a fish's mottled body pattern for near-vertical line segments in one frame.

### 2. Evaluating the classical pipeline against real ground truth

Once the VIAME ground truth was available, re-ran the same detector + flow-linking against real boxes and real track identities instead of eyeballing (`experiments/viame_gt_eval/evaluate_classical_pipeline.py`):

- **Detector recall — does it find *something* inside each real box?**

  | Category | Hit rate |
  |---|---|
  | `CR_kelp` | 6/6 (100%) |
  | `KE_LBST` | 39/41 (95.1%) |
  | `KE_SST` | 39/44 (88.6%) |
  | `KE_stipe` | 510/539 (94.6%) |
  | **All** | **594/630 (94.3%)** |

- **Precision (rough) — of all detected line-pixels, how many fall inside any real kelp box?** Only **26.3%** (5,594,653 / 21,262,499 pixels, boxes padded 15px). Roughly three-quarters of what the detector flags is background clutter mistaken for kelp — the fish-texture false positive from the informal pilot, at dataset scale.
- **Flow-linking quality — on 501 real consecutive same-track frame pairs:** mean IoU 0.29, median 0.26, only **46.3%** (232/501) reach even a modest IoU ≥ 0.3 threshold.

**Conclusion:** the classical pipeline is a strong *recall* tool (barely misses any real stipe/bundle/crab-kelp instance) but a weak *precision* tool (3 in 4 flagged lines are false alarms) and a middling *tracker* (flow-linking alone succeeds under half the time even on real consecutive frames at 2fps). Useful as a first-pass candidate generator, not as a standalone detector — would need a second-stage classifier to filter false positives, and a real tracker (e.g. Kalman filter + assignment, not raw flow-warp overlap) rather than optical flow alone.

### 3. Fine-tuning YOLOv8 (nano vs. small) on the real boxes

Code in `experiments/yolo_finetune/`. Converted the 630 VIAME boxes to YOLO format with a **time-based train/val split** (frames ≥ index 320 go to val, not a random shuffle) — a random split would leak near-duplicate adjacent frames between train and val and give a meaningless inflated score. Result: 320 train images (513 boxes) / 72 val images (116 boxes). Trained on a rented RunPod GPU (RTX A4000) after the local M1 kept stalling on laptop sleep.

| | Precision | Recall | mAP50 | mAP50-95 |
|---|---|---|---|---|
| **YOLOv8n (nano)** | 0.522 | 0.385 | **0.424** | **0.201** |
| **YOLOv8s (small)** | 0.473 | 0.383 | 0.420 | 0.178 |

**Nano matched or slightly beat small on every metric** — confirms the data-limited (not compute-limited) read from earlier: 320 images isn't enough for the extra capacity in `small` to pay off, so there's no reason to reach for medium/large/x on this dataset size.

Per-class breakdown only shows `KE_stipe` and `KE_LBST` — **`KE_SST` (44 total instances) and `CR_kelp` (6 total instances) had zero examples in the validation split**, a real consequence of how rare those categories are combined with a small, contiguous time-based val window, not a training bug.

**vs. the classical pipeline** (caveat: not quite the same metric — classical recall/precision is pixel-containment-based with no confidence threshold, the trained model's is confidence+IoU-matched):

| | Recall | Precision |
|---|---|---|
| Classical (Hough + optical flow) | 94.3% | 26.3% |
| YOLOv8n (trained) | 38.5% | 52.2% |

The trained model trades recall for precision relative to classical — pickier, misses more real stipes, but each detection is roughly twice as trustworthy. Recall is the metric most likely to improve with more training data; 320 images across 4 classes is thin.

Weights, metrics, and plots for both runs are committed under `experiments/yolo_finetune/runs/stipe_n/` and `stipe_s/` (the training `dataset/` directory itself is gitignored — regenerate with `build_dataset.py`).

## Next steps

1. **Recall is the open problem.** 38.5% means the trained model still misses most real stipes. Likely levers: more training data (only have one transect/392 frames), heavier augmentation, or combining the classical detector's high recall as a candidate proposer with the trained model as a precision filter (two-stage).
2. Two-stage pipeline: cheap presence/absence frame filter (given ~35% of frames are true negatives) before running anything heavier.
3. `KE_SST`/`CR_kelp` need a smarter train/val split (e.g. stratified by category, not pure time-based) so they're actually represented in validation.
4. If a baseline shows real signal, consider reaching out to the Seattle Aquarium CCR team with concrete findings rather than a cold ask (see project conventions on outreach style).

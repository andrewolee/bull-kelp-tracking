# bull-kelp-tracking

Computer vision for detecting and tracking bull kelp stipes (and tangled "bundles" of stipes) in Seattle Aquarium CCR's forward-facing ROV video, as an automated alternative to manual stipe counting.

## Background

Source: [Seattle Aquarium CCR 1-pager on bull kelp tracking](https://github.com/Seattle-Aquarium/CCR_development/blob/main/1-pagers/bull_kelp_tracking.md) — estimating kelp abundance by counting stipes from forward-facing ROV video, currently done entirely by manual review.

A few things make this a harder CV problem than it first looks, so an off-the-shelf detector isn't a great fit without some adaptation: stipes are thin, low-texture, near-vertical lines rather than a typical detection target; contrast varies a lot depending on whether the background is open water or seafloor; stipes often tangle into bundles of ambiguous size; and counting correctly requires tracking the same stipe across frames as the ROV moves, not just detecting it once. See the 1-pager for full detail.

## Data

- **Sample stills**: a [Dropbox folder](https://www.dropbox.com/scl/fo/tb4zhxbxcydjcw2ulzn2x/AI6hLC_uTVSKmR7yAzxr_oA?rlkey=r5gdlz5lt1hvicb9o6ueq0ofh&dl=0) linked from the 1-pager — 96 JPGs from Centennial Park, Sept-Oct 2022, spanning five separate dives.
- **Raw video**: [2022_8_15_forward_Centennial_Park_1.mp4](https://drive.google.com/file/d/1RK28xmY8yo-FMqfbQtPPxmdujq9r2AEu/view?usp=drive_link), 4K/30fps, 4.1GB.
- **VIAME-annotated transect**: the one transect CCR fully hand-labeled, pulled via a viame.kitware.com account. Lives in `data/viame_annotated_transect/` (images gitignored, ~480MB; annotation files committed).

### Ground truth

392 frames spanning roughly 45s-573s of the ~12-minute raw video (~8.8 minutes), at an irregular average interval of ~1.3s/frame rather than a fixed rate — denser than the ~2 second interval the 1-pager proposes for production, likely because this pilot prioritized tracking continuity. 127 distinct tracked objects, 630 bounding-box annotations, across 256 of the 392 frames (the rest have no kelp in view at all).

| Category | Count | Meaning |
|---|---|---|
| `KE_stipe` | 539 | single stipe |
| `KE_SST` | 44 | small bundle (CCR's actual label in the data — the 1-pager prose calls it `KE_SBST`) |
| `KE_LBST` | 41 | large bundle |
| `CR_kelp` | 6 | crab on kelp — a fourth category not mentioned in the 1-pager, tagged separately from the stipe itself |

No exact stipe counts exist anywhere in this data, even here — the per-track attributes field is empty on every annotation. CCR's own annotators only ever recorded the coarse category, never counted individual stipes within a bundle.

## Model experiments

Both models were fine-tuned on the 630 real boxes above, with a time-based train/val split (last ~18% of frames by index held out) rather than a random split, since a random split would leak near-duplicate adjacent frames between train and val and produce a meaningless inflated score. 320 train images (513 boxes), 72 val images (116 boxes). `KE_SST` and `CR_kelp` are rare enough that neither had any examples land in this particular val window — a consequence of how few total examples exist, not a training bug.

| | Precision | Recall | mAP50 | mAP50-95 |
|---|---|---|---|---|
| YOLOv8n | 0.522 | 0.385 | 0.424 | 0.201 |
| YOLOv8s | 0.473 | 0.383 | 0.420 | 0.178 |
| RF-DETR (nano) | 0.528 | **0.539** | **0.451** | **0.213** |

YOLOv8n and YOLOv8s came out essentially tied, which tracks: 320 images is a small dataset, and the extra capacity in the small variant doesn't have much to work with, so there's no reason to reach for a bigger model at this data size.

RF-DETR beat both YOLO variants on every metric, most notably recall (+15 points over YOLOv8n) without giving up precision. A likely explanation: the current annotations are axis-aligned bounding boxes, but stipes are thin and often diagonal, so boxes around two distinct but nearby stipes in a tangled bundle can overlap heavily even when the stipes themselves barely touch. Standard detection post-processing (NMS) uses box overlap to decide what's a duplicate, so this can cause two real, separate stipes to get collapsed into a single detection. RF-DETR's architecture is NMS-free, which plausibly sidesteps this failure mode better than YOLO's anchor+NMS design, on top of a stronger pretrained backbone (DINOv2) for small-dataset transfer learning.

Code: `experiments/yolo_finetune/` and `experiments/rfdetr/`. Trained on a rented GPU (RTX A4000); weights are gitignored, metrics/configs/logs are committed.

## Where this points next

The annotation format itself looks like a real lever: oriented bounding boxes (boxes that tilt to match each stipe's actual angle, rather than a fixed axis-aligned rectangle) would fit thin diagonal stipes much more tightly, which should reduce the spurious-overlap problem above. YOLO (via ultralytics' OBB task) supports this now; RF-DETR's OBB support exists only as an unmerged draft PR as of writing, not in any released version.

The other clear gap is data. The current train/val split, however carefully done, is still frames from a single dive — it controls for near-duplicate frames but not for the fact that the whole transect shares one day's lighting, visibility, and specific scenery. A model could be learning that day's conditions rather than generalizing. Testing on a genuinely different transect (different day, different dive) would be a much stronger check, and the rarest categories (`KE_SST`, `CR_kelp`) need more real examples to learn at all — 6 total instances of crab-on-kelp isn't enough to define the category, let alone train on it.

Current plan: re-annotate a broader set of frames with oriented boxes across multiple transects, then re-run this comparison.

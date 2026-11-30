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
- **VIAME annotated transect**: [viame.kitware.com viewer](https://viame.kitware.com/#/viewer/6650f76027e66d3c73937562) — a JS single-page app, inaccessible via curl/scraping. Viewing the actual manual annotations needs a real browser session (possibly a login).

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

## Next steps

1. Try a second baseline — classical edge/line detection (e.g. Hough transform for near-vertical lines) — and compare its hit rate against the VLM pass above on the same 96 images.
2. Get real ground truth: hand-label a subset ourselves (or get access to the VIAME-annotated transect, which needs a real browser session) to check the VLM judgment calls above against something more rigorous.
3. If a baseline shows any signal, consider reaching out to the Seattle Aquarium CCR team with concrete findings rather than a cold ask (see project conventions on outreach style).

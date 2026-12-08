# OBB annotation guide (DIVE)

Working notes for relabeling the pilot clip with oriented bounding boxes (OBB) at 5fps, for comparison against the existing axis-aligned 2fps dataset. Some of this is confirmed from hands-on use, some from DIVE's docs — noted where uncertain, since actual behavior didn't always match the docs.

Use the **desktop app**, not the web version — noticeably faster/less laggy for this kind of frame-by-frame work.

## Setup (one-time)

1. Confirm the dataset's annotation fps is set to 5.
2. Use the same 4 categories as the existing data: `KE_stipe`, `KE_SST`, `KE_LBST`, `CR_kelp`. Don't introduce new categories — we want box format to be the only thing that changed, for a clean comparison.
3. In track settings, turn on **auto-interpolate** and set the **default category to `KE_stipe`** (the most common case, saves a click per track) — remember to manually change the category when labeling a bundle (`KE_SST`/`KE_LBST`) or `CR_kelp`, since those won't be the default.

## Labeling convention (match the existing dataset)

- Single visible stipe → its own tight box, `KE_stipe`.
- Two or more stipes close together or running parallel, but you can still tell where one ends and the other begins → **separate `KE_stipe` boxes, one per stipe**, even if they touch or the boxes end up nearly overlapping. Zoom in first (scroll/+/-) if it's hard to place two tight boxes at normal zoom — don't default to one box just because it's fiddly. This matters more for OBB than it did for the old axis-aligned data: the whole point of a tightly-angled box is that two correctly-separated stipes shouldn't falsely overlap, and merging them into one box throws that advantage away before it's even tested.
- A tangled cluster, where you genuinely can't resolve individual stipes → **one box around the whole thing**. Label `KE_SST` (2-3 stipes) or `KE_LBST` (4+), based on a rough visual count.
- Confident it's a real stipe, even if faint? Label it — the model needs exposure to hard, low-contrast real examples, not just easy ones.
- Genuinely can't tell (rope vs. stipe, debris, etc.)? Skip it, don't guess. False positive labels actively teach the model wrong associations, which is worse than a missed real one. The original annotators did the same — at least one frame with a dense, ambiguous kelp mass has zero ground-truth boxes at all.

## Workflow: one object at a time, start to finish

Rather than going frame-by-frame and handling every visible object together, track one object through its *entire* visible span before moving to the next. Confirmed working loop:

1. `N` — create a new track.
2. `1` — enter box (bounding-box) edit mode.
3. Draw/adjust the box, rotate it to match the stipe's angle. (Category defaults to `KE_stipe` per the setup above — change it now if this is actually a bundle or crab.)
4. Arrow forward *n* frames at a time (5 seemed to work well) rather than one at a time — auto-interpolate fills the gap, so you don't need to check every single frame.
5. Adjust the box (position + rotation) to fit the current frame. No need to press `K` first — moving or resizing a box automatically promotes that frame to a real keyframe, confirmed from exported JSON (every touched frame comes out `keyframe: true`, with no explicit keyframing step in between).
6. Repeat steps 4-5 until the object exits the scene, then move to the next object.

Since auto-interpolate is on by default (setup step 3), there's no separate step to turn interpolation on each time.

**Stay in edit mode (don't hit `Esc`) for the whole loop** — editing a box keeps you in edit mode for the next frame, no need to press `E` again each time. Only use `E` to recover if you get deselected unexpectedly.

**Reading the timeline:** for a selected track, keyframes show as **cyan ticks**, interpolated spans as **yellow lines**, and gaps (no box at all) as empty regions — useful for checking your work without guessing.

**Selecting a track:** click its box directly on the canvas — the sidebar track list didn't reliably show the cyan "selected" highlight in practice, even though it might still work functionally.

Note: right-click-to-toggle-edit-mode (mentioned in DIVE's docs) didn't do anything in practice — possibly the browser's context menu intercepting the click, or just not matching this version's actual behavior. Use the on-canvas box click + `K` sequence above instead.

## Housekeeping

- Scrub through the whole segment systematically rather than only reacting to what's in the current frame — easy to miss something entering from the edge.
- Keep an eye out for a save indicator — don't assume autosave is happening until you've confirmed it.

## Keyboard shortcut reference

| Key | Action |
|---|---|
| `N` | Create new track/detection |
| `K` | Toggle keyframe at current frame for selected track (not needed in the main labeling loop above — editing a box keyframes it automatically) |
| `I` | Toggle interpolation for current range of selected track |
| Left click (on box) | Select track/detection |
| Ctrl + left click | Add/remove track from multi-selection |
| Right click | Toggle edit mode on existing track (unreliable in practice, see above) |
| `1` / `2` / `3` | Enter bounding-box / polygon / line edit mode on selected item |
| `E` | Edit box — useful to re-enter edit mode if you ever get deselected |
| `Esc` | Deselect, exit edit mode |
| Left / `D` | Previous frame |
| Right / `F` | Next frame |
| `Home` | Jump to first frame of selected track |
| `End` | Jump to last frame of selected track |

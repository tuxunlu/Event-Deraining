# Moving-camera mechanisms, round 2: EVIMO2 geometry census and review outcome (14 December 2026)

## Summary

- **The census completed.** It covers all 29 EVIMO2 `samsung_mono/imo` sequences (21 train, 8 eval), 529.0 M events over 195.0 s.
- **H1 (pixel memory under fast background) is testable on disk.** 48.6% of mover events sit where the background moves more than 7 px in 100 ms, against a 20% bar.
- **H2 (parallax confusion), as CRW-2 framed it, is killed on EVIMO2.** The stratum the ridge test needs holds 0.1-0.3% of mover events against a 10% kill line, and 1.5% of static events against a 5% kill line.
- **H4 (fast rotation) is testable at a 50 ms tick only.** 24.2% of frames are over the line at 50 ms and 0.0% at 5 ms.
- **H3 (sparse targets) has only a minority stand-in on EVIMO2.** No bar was set for it.
- **One of eleven mechanisms survives both reviewers: RLR, the freed CRW-2.** The census fires RLR's own cheapest kill gate on EVIMO2, so nothing is licensed to build there today.
- **The pool the census confirms (H1) has no mechanism that passed both reviewers.** RFM passed evidence and failed novelty. CBP passed novelty and failed evidence.
- **Next measurement: the H1 feature test.** It is on disk, CPU only, and decides whether any carried-memory mechanism has a pool.

Hypotheses used below:
- **H1:** the long-horizon value of a pixel or patch memory collapses once the background moves more than a memory cell within the horizon.
- **H2:** one state and one displacement per location cannot separate an independent mover from static structure at another depth.
- **H3:** a small sparse target leaves its pixels before a pixel memory integrates it above ego clutter.
- **H4:** fast rotation smears the window and misregisters the state.

---

# Part 1. EVIMO2 geometry census

## What was measured

- **Data.** EVIMO2 `samsung_mono/imo`, 640x480, handheld, with Vicon poses, depth and masks for tracked objects.
- **Run.** Slurm job 8928501 took 15 min on 8 CPUs with a 13.4 GB peak. It covered 11,288 depth frames, of which 3 had no usable pose pair.
- **Flow.** Ground-truth image flow in px/s comes from consecutive poses and depth by central difference. It is split into a rotation part (depth-free) and a translation part.
- **Mover flow and residual.** Mover flow comes from the object's pose change relative to the camera. Residual is mover flow minus the background flow of a static point at the same pixel and depth.
- **Mover events.** Events on pixels of an object moving faster than 5 cm/s at that frame.
- **Static.** Tracked objects that never move. The untracked room has no depth and is in no pool. Stopped movers are in neither pool.
- **Labelling.** Events take the mask of the nearest depth frame within 8.3 ms. All shares are event-count weighted.
- **Intervals.** Per-sequence bootstrap 95% intervals of the pooled share (2,000 resamples).
- **Review.** A read-only code review found no bug that changes a headline number or a bar verdict. Its one wrong-number item (sigma quantile bins) and the reporting gaps were fixed before the full run.

## Bars

| Bar | Overall | Eval | Train | Outcome |
|---|---|---|---|---|
| H1: mover events with background displacement > 7 px in 100 ms, at least 20% | 48.6% [28.8, 68.3] | 36.3% [17.9, 60.0] | 53.5% [25.6, 77.1] | **pass** |
| H4: frames with rotation > 8 px per 50 ms tick, at least 10% | 24.2% [17.2, 31.8] | 13.9% [4.6, 21.9] | 26.2% [18.6, 35.3] | **pass** |
| H4 at a 5 ms tick, at least 10% | 0.0% [0.0, 0.0] | 0.0% | 0.0% | **fail** |
| CRW-2 G0, mover share on full flow (pass 20%, kill under 10%) | 0.1% [0.1, 0.2] | 0.1% [0.0, 0.2] | 0.1% [0.1, 0.2] | **fail (kill)** |
| CRW-2 G0, mover share on normal-projected flow (pass 20%, kill under 10%) | 0.3% [0.2, 0.4] | 0.3% [0.1, 0.5] | 0.3% [0.2, 0.5] | **fail (kill)** |
| CRW-2 G0, parallax-offset static events (pass 10%, kill under 5%) | 1.5% [1.0, 2.1] | 1.0% [0.6, 1.6] | 1.6% [1.0, 2.4] | **fail (kill)** |
| XAM G-A1 proxy: mover 5x5 blocks with expected background count >= 3 per 50 ms (pass 25%, kill under 10%) | 80.2% [66.7, 93.0] | 88.7% [85.4, 92.2] | 77.3% [60.1, 95.2] | **pass** |
| POC / OCM conflict share against the 10% line | 9.1% [7.0, 11.8] | 7.8% [4.6, 11.3] | 10.3% [7.5, 13.8] | **between** |

## What it means for each hypothesis

### H1: pass, EVIMO2 can test it

- **Dwell share.** 48.6% of mover event mass and 82.4% of static events sit where the background moves more than 7 px in 100 ms.
- **Patch dwell (my arithmetic).** The median background speed at static events is 207 px/s, so a 7 px patch holds one scene point for about 34 ms.
- **Pool size.** 39.3 M mover events over 70.8 s with a moving object, of which 19.1 M are over the line. Eval alone has 11.3 M mover events over 13.0 s, 4.1 M over the line.
- **Spread suits a tercile test.** A quarter of mover events see background under 18 px/s and a quarter over 316 px/s.
- **Label timing does not move it.** Excluding the mask boundary band gives 47.8%.
- **Weak point: the eval split.** Its interval reaches down to 17.9%, and 2 of its 8 sequences are at 0.0% and 9.7%. 20 of 29 sequences are above the line.
- **What it does not show.** This is a geometry precondition. It does not show that a model loses accuracy there; the H1 feature test does that.

### H2: the CRW-2 form is killed on EVIMO2

- **Stratum size.** The ridge test needs movers whose velocity lies inside the static surround's 2-sigma spread but off its ridge. That stratum holds 0.1% of mover events on full flow and 0.3% on normal-projected flow.
- **Reason: scale.** The surround's isotropic spread at mover events is a median 0.89 px/s (95th percentile 11.49). Movers sit a median 365.9 px/s from the surround mean.
- **Isotropic test already separates them.** Only 0.2% of mover events are within 2 sigma of the surround at all, and 2.6% with a 20 px/s noise floor added.
- **False-positive side.** Parallax-offset static events are 1.5% of static events, under the 5% kill line.
- **Coverage.** Only 27.3% of mover events have a static surround at all. Given a surround, the mover shares are 0.5% (full) and 1.0% (normal-projected).
- **Conflict share (POC / OCM).** 9.1% [7.0, 11.8] of mover events, on the 10% line. It ranges from 2.4% (strict class) to 56.3% (any sign) with the definition, which the implementer chose. Both mechanisms stay rejected on novelty.
- **Limit 1: the room.** Depth exists only on tracked objects. The untracked room holds 30.5% of events, so parallax between room and table objects is invisible to the census and to any EVIMO2 ground-truth score.
- **Limit 2: annulus.** The surround is a 6-40 px annulus on noise-free ground-truth flow. Larger supports were not measured.

### H3: no bar; the on-disk stand-in is a minority

- **Movers are mostly event-rich.** 56.6% of mover 5x5 blocks fire 3 or more events per 50 ms themselves.
- **Few-event windows.** 15.0% of 50 ms windows have under 2,000 mover events (eval 4.8%). Per object the share is 36.9% (eval 10.4%).
- **Per-object counts.** The 5th percentile is 273 mover events per 50 ms.
- **Depth.** Moving objects sit at 0.23-1.88 m (median 0.86 m). This is near field, not the small far target H3 describes.
- **Testbed.** M2E-UAV, the H3 testbed, is not on disk.

### H4: testable at coarse ticks only

- **50 ms tick.** 2,734 of 11,288 frames rotate by more than one stride-8 cell, 1,332 of them with a mover.
- **Eval.** 252 such frames (201 with a mover), all in 4 of 8 sequences. The eval interval [4.6, 21.9] straddles the 10% line.
- **5 ms tick.** No frame in any sequence reaches one cell. The 95th-percentile frame rotates at 436 px/s, which is 2.2 px per 5 ms.
- **Consequence.** The "fixed tick misregisters the state" half cannot be tested against baselines that tick at 5 ms. The window-smear half can, at 50 ms.

## Review assumptions the census now measures

- **Rotation rate.** Per-frame camera rotation is 0.7 / 2.1 / 6.6 / 18.6 / 51.1 deg/s (quantiles 5 / 25 / 50 / 75 / 95). The evidence reviewer's roll arithmetic assumed 0.3-0.5 rad/s (17-29 deg/s), which is the top quarter of frames for total rotation rate.
- **First-order field inside 40 px.** The surround spread already includes any roll and looming gradient inside the 6-40 px annulus, and it is small there (median 0.89 px/s). It was not measured at 96 px or beyond.
- **Local parallax spread.** The evidence reviewer expected 10-45 px/s inside a 24-96 px annulus. The census finds a median of 0.89 px/s at 6-40 px on tracked objects.
- **Mover residual.** Event-weighted over movers that are moving now, the median is 195 px/s overall and 278 px/s on eval. The proposals used 61-72 px/s from the audit, which is a different statistic.
- **Slow tail.** A quarter of mover events have residual under 56 px/s overall (118 px/s on eval).
- **Still assumed.** Camera acceleration was not measured. The 300-1,250 px/s^2 figures in the reviews remain assumptions.

## Pool each mechanism could draw on

The mechanisms are described in Part 2.

| Mechanism | Hypothesis | Census effect | Why |
|---|---|---|---|
| RLR (freed CRW-2) | H2 | **Lowers** | Its G0 bar is the normal-projected number: 0.3% against a 10% kill line; static side 1.5% against 5% |
| RMF, RCD, ODO | H2 | **Lowers** | Each is conditional on CRW-2's census by its own text |
| PAL | H2, small-residual half | Not measured | P0 sub-floor share was not in the census |
| BDS | H2, epipolar-aligned movers | Not measured | The monocularly unflaggable share was not in the census |
| RRL | H2, mixed cells | Not measured | Needs the trained baseline |
| CBP (freed XAM + SES) | H1, H3 | **Raises the pool**, does not answer the review | H1 passes; its geometry gate G-B1 passes at 80.2% (63.6% strict); few-event movers are a minority |
| RFM | H1 | **Raises** | H1 passes with 19.1 M mover events over the line |
| OCL | H1 | Unchanged | Its fatal objections are about the design and the leaking test, not the pool |
| CLD | H3, H1 | **Lowers on EVIMO2** | Few-event stand-in is a minority; 20.1% of static events are rotation-dominant; its 96-192 px reference ring was not measured |
| SES (previous round) | H1 far field | Recorded | 20.1% [13.7, 27.6] of static events are rotation-dominant |

## What is missing

The census itself completed. These items were asked for by mechanisms or reviewers and are not in it:

- **RLR's own form of G0.** Not computed: z_perp after 16 px pooling, the per-cell touch-test share, and the ridge at 24 / 48 / 96 px supports with an affine mean.
- **RLR's noise-floor gate.** Three motion sources, sigma0 / sigma_s. It needs measured normal flow; not run.
- **BDS's monocularly unflaggable share** of mover edge-event mass.
- **RCD's R0 decidable share** and **PAL's P0 sub-floor share.**
- **CBP's complementary number.** The share of deficit blocks in which the mover itself fires fewer than one same-polarity event per deadline.
- **Camera acceleration.**
- **scene6_dyn_train_03.** It has no static pixels (all 13 objects are movers), so G0, G-A1 and conflict are undefined there.
- **The untracked room** (30.5% of events) and **stopped movers** (26.3%) are in no pool.

## Caveats

- **G0 uses ground-truth flow.** The only allowance for measurement noise is the 5 and 20 px/s noise-floor rows, which do not move the verdict.
- **G-A1 is a generous proxy.** It assumes the hidden background is as textured as the frame's static pixels of the same speed. Only 49.0% of real static blocks and 49.7% of room blocks reach the count themselves. All variants stay above 25%.
- **H1 is a speed proxy.** It uses speed at the nearest frame times 100 ms, not an integrated path.
- **Eval intervals are wide** (8 sequences, 30.7 s).
- **dataset_flow.npz has unknown provenance.** The depth-warp checks are independent of it.

## Files and housekeeping

- **Results:** `/fs/nexus-projects/DVS_Encodings/adaptive_perception/real/host_runs/measure/evimo2/census.json`
- **Log:** `/fs/nexus-projects/DVS_Actions/joblogs/ev2cen_8928501.out`
- **Script (uncommitted):** `/fs/nexus-scratch/tuxunlu/git/event-based-deraining/.claude/worktrees/event-extent-check/adaptive_perception/hosts/evimo2_census.py`
- **Process note.** The fixer applied a first batch of docstring and constant edits with a small text-replacement script on the login node. A pre-fix copy is at `/tmp/evimo2_census_before_fix_2931457.py`.
- **Run settings.** The full run used `--qos=medium` with 8 CPUs because the default QoS caps a job at 4.

## Reference tables

### Event classes

| | Overall | Eval | Train |
|---|---|---|---|
| Events, duration | 529.0 M, 195.0 s | 66.8 M, 30.7 s | 462.2 M, 164.4 s |
| On moving movers | 7.4% [4.7, 11.3] | 16.9% [10.8, 25.1] | 6.1% [3.5, 9.7] |
| On stopped movers (in neither pool) | 26.3% | 18.8% | 27.4% |
| On static tracked objects | 31.1% [21.2, 42.8] | 46.7% [32.0, 61.2] | 28.9% [18.0, 41.1] |
| No depth (untracked room) | 30.5% | 14.5% | 32.8% |
| No depth frame within 8.3 ms, or no flow | 4.6% | 3.1% | 4.9% |
| Mover without pose, unknown mask id, mask without depth | 0 | 0 | 0 |

### Flow magnitudes at events (px/s, quantiles 5 / 25 / 50 / 75 / 95)

| | Overall | Eval |
|---|---|---|
| Background flow, static events | 22 / 97 / 207 / 377 / 757 | 13 / 57 / 165 / 428 / 917 |
| Rotation part | 15 / 60 / 118 / 231 / 539 | 9 / 38 / 87 / 282 / 701 |
| Translation part | 5 / 32 / 89 / 189 / 397 | 3 / 20 / 77 / 161 / 353 |
| Background at mover events (own depth) | 5 / 18 / 65 / 316 / 808 | 3 / 9 / 40 / 135 / 599 |
| Mover flow | 50 / 156 / 332 / 626 / 1443 | 57 / 168 / 328 / 593 / 1366 |
| Mover residual | 4 / 56 / 195 / 530 / 1432 | 29 / 118 / 278 / 598 / 1366 |
| Camera rotation, deg/s (per frame) | 0.7 / 2.1 / 6.6 / 18.6 / 51.1 | 0.4 / 1.4 / 3.4 / 8.4 / 47.6 |
| Camera speed, m/s (per frame) | 0.004 / 0.013 / 0.051 / 0.202 / 0.560 | 0.003 / 0.008 / 0.021 / 0.106 / 0.313 |
| Frame-median rotation flow | 6 / 17 / 55 / 154 / 436 | 4 / 12 / 28 / 72 / 394 |

Static events that are rotation-dominant (translation under a quarter of rotation): 20.1% [13.7, 27.6] overall, 21.7% [10.2, 36.5] eval. Translation-dominant: 5.1% and 3.5%.

### H1 and H4 detail

| | Overall | Eval | Train |
|---|---|---|---|
| H1 mover events, own depth | 48.6% [28.8, 68.3] | 36.3% [17.9, 60.0] | 53.5% [25.6, 77.1] |
| H1 mover events, surround mean flow | 40.7% [25.7, 57.9] | 38.7% [16.3, 63.2] | 42.4% [22.7, 66.9] |
| H1 mover events, mask interior only | 47.8% [26.9, 69.0] | 35.9% [18.0, 59.4] | 53.0% [22.2, 78.7] |
| H1 static events | 82.4% [73.5, 87.9] | 70.6% [53.4, 79.7] | 85.1% [76.0, 90.5] |
| H4 frames over one cell per 50 ms (median pixel) | 24.2% [17.2, 31.8] | 13.9% [4.6, 21.9] | 26.2% [18.6, 35.3] |
| H4, 95th-percentile pixel | 30.2% [21.7, 39.4] | 16.4% [5.8, 25.2] | 32.9% [23.4, 44.4] |
| H4, frames with a mover only | 31.4% [20.6, 41.7] | 25.7% [7.5, 47.4] | 32.6% [19.8, 44.1] |
| H4 frames over the line / all frames | 2,734 / 11,288 | 252 / 1,813 | 2,482 / 9,475 |
| Of those, with a mover | 1,332 of 4,248 | 201 of 782 | 1,131 of 3,466 |
| H4 per 5 ms tick | 0.0% | 0.0% | 0.0% |

19 of 29 sequences have at least 10% of frames over the H4 line at 50 ms (4 of 8 eval; the other 4 eval sequences have none).

### CRW-2 G0 detail

| | Overall | Eval | Train |
|---|---|---|---|
| Mover events with a static surround (at least 50 px in the 6-40 px annulus) | 27.3% [19.1, 38.6] | 43.4% [31.5, 62.6] | 20.7% [12.9, 33.6] |
| Mover events with an edge normal | 93.0% | 94.8% | 92.3% |
| Mover share, full flow, of all mover events | 0.1% [0.1, 0.2] | 0.1% [0.0, 0.2] | 0.1% [0.1, 0.2] |
| Same, given a surround | 0.5% [0.2, 0.8] | 0.2% [0.1, 0.4] | 0.7% [0.3, 1.3] |
| Mover share, normal-projected, of mover events with a normal | 0.3% [0.2, 0.4] | 0.3% [0.1, 0.5] | 0.3% [0.2, 0.5] |
| Same, given a surround | 1.0% [0.6, 1.7] | 0.6% [0.3, 1.0] | 1.4% [0.7, 2.4] |
| Mover events within 2 sigma isotropically at all (full flow) | 0.2% [0.1, 0.4] | 0.2% [0.1, 0.4] | 0.3% [0.1, 0.4] |
| Same with a 20 px/s noise floor | 2.6% | 3.0% | 2.5% |
| Parallax-offset static events | 1.5% [1.0, 2.1] | 1.0% [0.6, 1.6] | 1.6% [1.0, 2.4] |
| Mask interior only: mover full / normal; static away from movers | 0.1% / 0.2%; 1.4% | 0.1% / 0.2%; 0.8% | 0.1% / 0.2%; 1.5% |

Surround spread at mover events (px/s, quantiles 5 / 25 / 50 / 75 / 95, overall):
- Isotropic sigma: 0.06 / 0.24 / 0.89 / 3.25 / 11.49
- Across-ridge sigma: 0.02 / 0.09 / 0.34 / 1.15 / 4.69
- Mover offset from the surround mean: 19.8 / 135.2 / 365.9 / 753.2 / 1458.4

### XAM G-A1 proxy detail

| | Overall | Eval | Train |
|---|---|---|---|
| Mover block-frames with a static rate | 4.29 M | 1.09 M | 3.20 M |
| Expected count >= 3 (same-speed static rate; the bar) | 80.2% [66.7, 93.0] | 88.7% [85.4, 92.2] | 77.3% [60.1, 95.2] |
| Expected count >= 3 (static rate in the block's own annulus) | 88.6% [84.0, 93.0] | 93.1% [90.6, 96.3] | 85.7% [79.9, 92.8] |
| Same bar, counting the 1.12 M blocks with no static rate as failing | 63.6% | 88.7% | 57.3% |
| Check: static blocks whose own count reaches 3 per 50 ms | 49.0% [43.7, 53.7] | 46.5% [41.5, 51.4] | 50.2% [42.6, 56.1] |
| Check: no-depth (room) blocks whose own count reaches 3 per 50 ms | 49.7% [42.7, 55.5] | 39.8% [31.9, 48.3] | 51.3% [43.5, 57.6] |
| Mover blocks whose own observed count reaches 3 per 50 ms | 56.6% [49.6, 65.2] | 68.5% [63.9, 78.3] | 52.5% [45.3, 63.2] |
| Expected count, quantiles 5 / 25 / 50 / 75 / 95 | 1.2 / 3.7 / 7.2 / 16.1 / 29.2 | 2.1 / 4.5 / 8.6 / 14.0 / 21.8 | 1.1 / 3.3 / 6.7 / 17.7 / 30.2 |

### Conflict share (POC / OCM)

Defined on the 25.5% of mover events that have a static surround with translation flow above 1 px/s (eval 39.6%, train 19.9%).

| Definition | Overall | Eval | Train |
|---|---|---|---|
| Depth order and motion order disagree, mover has positive apparent parallax (headline), events | 9.1% [7.0, 11.8] | 7.8% [4.6, 11.3] | 10.3% [7.5, 13.8] |
| Same, pixel-weighted | 15.7% [13.1, 18.7] | 13.7% [8.3, 18.2] | 17.0% [14.1, 20.3] |
| Same, with a 5 px/s margin | 4.6% [2.8, 7.1] | 3.7% [1.2, 6.7] | 5.4% [2.7, 9.1] |
| Strict: mover flow also within 15 degrees of the epipolar direction | 2.4% [1.6, 3.5] | 1.6% [0.8, 2.5] | 3.1% [1.9, 4.8] |
| Any sign of apparent parallax | 56.3% [48.4, 63.9] | 59.7% [48.9, 69.8] | 53.5% [41.8, 63.7] |
| 3 px boundary band of the mask (headline definition) | 9.4% [6.7, 12.4] | 8.0% [4.2, 13.0] | 10.3% [7.2, 13.9] |
| Mover nearer than its surround | 91.1% | 91.6% | 90.8% |

### Pool sizes

| | Overall | Eval | Train |
|---|---|---|---|
| Seconds with a moving object, of seconds with flow | 70.8 of 188.1 | 13.0 of 30.2 | 57.8 of 157.9 |
| Mover events | 39.3 M | 11.3 M | 28.0 M |
| Mover events over the H1 line | 19.1 M | 4.1 M | 15.0 M |
| Mover events per 50 ms window, quantiles 5 / 25 / 50 / 75 / 95 | 366 / 4,325 / 11,815 / 32,917 / 116,950 | 2,026 / 10,058 / 22,144 / 59,878 / 147,240 | 308 / 3,472 / 10,530 / 27,546 / 103,071 |
| 50 ms windows; share under 2,000 mover events | 1,503; 15.0% | 272; 4.8% | 1,231; 17.2% |
| Per object per 50 ms, quantiles | 273 / 1,223 / 3,403 / 10,035 / 65,461 | 1,235 / 4,381 / 9,960 / 28,184 / 99,397 | 252 / 1,068 / 2,708 / 8,319 / 56,579 |
| Per-object windows under 2,000 events | 36.9% | 10.4% | 41.1% |
| Moving-object depth, m: range (quantiles) | 0.23-1.88 (0.46 / 0.72 / 0.86 / 0.99 / 1.31) | 0.30-1.19 (0.40 / 0.56 / 0.68 / 0.82 / 1.02) | 0.23-1.88 (0.49 / 0.75 / 0.88 / 1.01 / 1.35) |
| Mover object-frames (objects that ever move, at least 25 px visible) | 35,246 | 5,081 | 30,165 |
| Of those, actually moving (median residual > 5 px/s) | 36.9% [27.7, 45.6] | 47.2% [40.3, 59.9] | 35.2% [25.0, 45.4] |
| Of those, world speed > 5 cm/s | 28.3% [19.9, 36.7] | 27.7% [18.4, 43.5] | 28.3% [18.9, 38.0] |
| Mover events with residual > 5 px/s | 94.3% [90.3, 98.3] | 99.7% [99.3, 99.9] | 92.1% [87.7, 97.6] |

### Per sequence

Shares in %. "bg" and "res" are the median background speed at static events and the median mover residual, px/s. "sur" is the share of mover events with a static surround. G0 f / n are the full-flow and normal-projected shares.

| Sequence | Split | s | M ev | Mover ev | Static ev | bg | res | H1 mover | H1 static | H4 50 ms | sur | G0 f | G0 n | Static offset | G-A1 | Conflict | s with mover | Mover ev / 50 ms (median) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| scene13_dyn_test_00 | eval | 1.9 | 3.5 | 22.4 | 34.8 | 41 | 349 | 9.7 | 1.8 | 0.0 | 52.0 | 0.0 | 0.0 | 0.9 | 92.0 | 1.0 | 1.3 | 24,895 |
| scene13_dyn_test_05 | eval | 2.4 | 8.6 | 12.1 | 62.4 | 216 | 1154 | 88.1 | 91.1 | 27.8 | 81.1 | 0.1 | 0.5 | 0.4 | 100.0 | 9.1 | 1.1 | 37,369 |
| scene14_dyn_test_03 | eval | 5.8 | 12.4 | 11.4 | 28.3 | 265 | 190 | 77.4 | 83.5 | 21.4 | 18.3 | 0.2 | 0.3 | 2.3 | 93.6 | 21.1 | 1.4 | 31,847 |
| scene14_dyn_test_04 | eval | 4.7 | 10.3 | 6.9 | 72.8 | 211 | 655 | 48.1 | 75.4 | 21.1 | 82.1 | 0.2 | 0.8 | 0.5 | 72.5 | 6.2 | 1.8 | 10,907 |
| scene14_dyn_test_05 | eval | 4.4 | 10.3 | 8.0 | 70.0 | 429 | 1089 | 41.5 | 75.8 | 30.6 | 79.0 | 0.2 | 0.4 | 0.6 | 90.4 | 2.8 | 1.6 | 8,595 |
| scene15_dyn_test_01 | eval | 3.5 | 7.7 | 37.2 | 15.9 | 62 | 182 | 33.3 | 44.2 | 0.0 | 26.5 | 0.1 | 0.2 | 2.2 | 89.2 | 10.0 | 2.1 | 52,450 |
| scene15_dyn_test_02 | eval | 2.9 | 6.1 | 23.1 | 43.0 | 87 | 96 | 26.4 | 58.4 | 0.0 | 24.8 | 0.2 | 0.5 | 1.6 | 84.9 | 18.2 | 2.1 | 19,389 |
| scene15_dyn_test_05 | eval | 5.0 | 7.8 | 29.0 | 31.8 | 46 | 367 | 0.0 | 37.5 | 0.0 | 46.8 | 0.0 | 0.0 | 1.7 | 85.7 | 2.9 | 1.5 | 59,720 |
| scene10_dyn_train_00 | train | 9.5 | 41.4 | 11.0 | 7.1 | 450 | 33 | 97.6 | 95.4 | 47.3 | 7.7 | 0.3 | 0.5 | 1.6 | 100.0 | 24.9 | 5.7 | 15,716 |
| scene10_dyn_train_01 | train | 6.5 | 27.0 | 4.1 | 11.4 | 236 | 246 | 98.0 | 96.6 | 34.1 | 4.7 | 0.4 | 0.8 | 1.5 | 100.0 | 25.4 | 4.0 | 8,476 |
| scene10_dyn_train_02 | train | 6.3 | 14.2 | 18.0 | 8.4 | 496 | 493 | 13.2 | 80.6 | 17.5 | 3.8 | 0.0 | 0.0 | 1.9 | 42.6 | 9.5 | 4.0 | 32,322 |
| scene10_dyn_train_03 | train | 7.0 | 29.7 | 15.1 | 0.5 | 114 | 41 | 95.4 | 88.8 | 61.9 | 0.6 | 0.0 | 0.0 | 4.9 | 99.9 | 43.9 | 4.3 | 26,453 |
| scene10_dyn_train_04 | train | 9.7 | 10.8 | 12.4 | 20.3 | 35 | 518 | 2.2 | 46.1 | 10.3 | 27.4 | 0.3 | 0.3 | 1.5 | 42.8 | 6.9 | 3.5 | 17,583 |
| scene12_dyn_test_00 | train | 25.4 | 56.6 | 1.8 | 11.7 | 129 | 491 | 77.8 | 75.0 | 13.7 | 34.0 | 0.3 | 0.3 | 5.6 | 81.9 | 14.8 | 6.7 | 3,652 |
| scene12_dyn_test_01 | train | 12.6 | 36.5 | 1.4 | 14.5 | 189 | 287 | 71.9 | 84.7 | 27.6 | 21.4 | 0.6 | 1.1 | 3.9 | 94.7 | 28.1 | 4.0 | 3,036 |
| scene13_dyn_test_01 | train | 6.7 | 27.8 | 1.4 | 65.6 | 256 | 229 | 95.0 | 98.0 | 45.2 | 35.8 | 0.0 | 0.6 | 0.5 | 100.0 | 15.9 | 3.8 | 995 |
| scene13_dyn_test_02 | train | 13.0 | 44.2 | 0.7 | 31.9 | 199 | 367 | 32.3 | 86.1 | 41.5 | 82.8 | 0.1 | 0.9 | 1.6 | 100.0 | 5.0 | 3.3 | 276 |
| scene13_dyn_test_03 | train | 12.8 | 38.4 | 1.1 | 60.4 | 159 | 470 | 83.2 | 90.6 | 19.9 | 85.8 | 0.3 | 0.8 | 0.5 | 89.1 | 6.6 | 2.0 | 9,036 |
| scene14_dyn_test_00 | train | 8.1 | 28.6 | 0.8 | 70.2 | 308 | 723 | 100.0 | 95.1 | 56.6 | 77.3 | 0.1 | 1.2 | 1.9 | 100.0 | 22.8 | 1.6 | 5,200 |
| scene14_dyn_test_01 | train | 6.7 | 15.5 | 3.3 | 82.7 | 236 | 711 | 97.8 | 82.1 | 23.2 | 85.3 | 0.1 | 1.2 | 0.9 | 99.9 | 7.9 | 1.6 | 13,800 |
| scene14_dyn_test_02 | train | 5.5 | 5.5 | 31.6 | 9.4 | 36 | 165 | 26.8 | 24.8 | 0.0 | 12.2 | 0.0 | 0.0 | 7.1 | 96.8 | 2.3 | 1.9 | 10,568 |
| scene15_dyn_test_00 | train | 6.5 | 10.2 | 38.6 | 15.4 | 29 | 122 | 3.6 | 2.3 | 0.0 | 23.9 | 0.0 | 0.0 | 3.0 | 94.7 | 8.3 | 2.9 | 72,936 |
| scene15_dyn_test_03 | train | 5.9 | 11.2 | 7.0 | 34.8 | 73 | 845 | 4.1 | 51.0 | 22.9 | 65.3 | 0.1 | 0.1 | 0.4 | 20.9 | 1.8 | 2.1 | 19,771 |
| scene15_dyn_test_04 | train | 9.3 | 17.9 | 5.4 | 24.5 | 56 | 79 | 13.6 | 38.7 | 0.0 | 23.9 | 0.3 | 0.4 | 0.9 | 86.7 | 14.1 | 2.8 | 11,896 |
| scene15_dyn_test_06 | train | 1.4 | 1.8 | 47.5 | 28.6 | 14 | 240 | 0.0 | 0.0 | 0.0 | 49.3 | 0.0 | 0.0 | 2.3 | 72.5 | 5.4 | 0.3 | 126,025 |
| scene6_dyn_train_03 | train | 1.7 | 1.6 | 36.7 | 0.0 | n/a | 225 | 0.0 | n/a | 0.0 | 0.0 | 0.0 | 0.0 | n/a | n/a | n/a | 0.6 | 31,607 |
| scene9_dyn_train_01 | train | 4.4 | 22.1 | 2.7 | 11.6 | 865 | 68 | 99.9 | 98.0 | 70.9 | 21.7 | 0.6 | 1.8 | 5.2 | 100.0 | 23.7 | 1.3 | 12,980 |
| scene9_dyn_train_02 | train | 0.8 | 2.7 | 22.5 | 18.2 | 71 | 340 | 47.8 | 51.1 | 0.0 | 49.5 | 0.0 | 0.0 | 1.9 | 98.7 | 5.1 | 0.5 | 66,019 |
| scene9_dyn_train_06 | train | 4.5 | 18.6 | 2.9 | 52.1 | 298 | 1326 | 92.5 | 93.9 | 24.9 | 69.2 | 0.0 | 0.7 | 1.5 | 100.0 | 8.7 | 0.7 | 27,570 |

### Sanity checks (full run)

| Check | Result |
|---|---|
| Camera pose convention: depth of static pixels warped 6 frames ahead | 0.5 mm median error (inverse convention 7.8 mm, no motion 4.0 mm) |
| Object pose convention: warped mover pixels landing on the same mask id, 6 frames ahead | 97.7% (inverse convention 0.0%, camera only 50.8%, no motion 39.9%) |
| Depth is z along the optical axis, not range (static pixels > 250 px from the principal point) | 0.44 mm, 97.7% under 2 mm, against 2.93 mm and 27.8% for the range reading |
| Against dataset_flow.npz (10 ms displacement) | static: 0.079 px error on 0.648 px; movers: 0.217 px on 2.622 px |
| Annulus statistics, FFT against a direct sum at 8,312 pixels | largest error 5e-11 px/s |
| Rotation / translation split against an independent translation-only step | median gap 0.015 px/s at a median total of 62 px/s |
| Vicon noise floor: pose-derived residual of never-moving objects, px/s | 0.1 / 0.3 / 0.6 / 1.3 / 5.4 |
| Edge normal direction agrees with the predicted flow | 84.3% of static events, 78.9% of mover events |

---

# Part 2. Mechanisms, freed from EvDerain's parts

## Outcome of the two reviews

Eleven mechanisms were proposed. Each has both verdicts, so none is unverified. Scores are 1-3 from each reviewer; "product" is novelty score times evidence score.

| Mechanism | Target | Novelty | Evidence | Product | Both? |
|---|---|---|---|---|---|
| **RLR** | H2 | survives, 3 | survives, 2 | 6 | **yes** |
| CBP | H1 / H3 | survives, 3 | rejected, 2 | 6 | no |
| RFM | H1 | rejected, 2 | survives, 2 | 4 | no |
| RMF | H2 | rejected, 2 | rejected, 2 | 4 | no |
| BDS | H2 (stereo) | rejected, 2 | rejected, 2 | 4 | no |
| CLD | H3 / H1 | survives, 3 | rejected, 1 | 3 | no |
| ODO | H2 | survives, 2 | rejected, 1 | 2 | no |
| RCD | H2 | rejected, 2 | rejected, 1 | 2 | no |
| OCL | H1 | rejected, 2 | rejected, 1 | 2 | no |
| RRL | H2 | rejected, 2 | rejected, 1 | 2 | no |
| PAL | H2 | rejected, 2 | rejected, 1 | 2 | no |

**One mechanism survives both reviewers: RLR.** The ranking has one entry. **The census lowers it**: its cheapest kill gate has fired on EVIMO2.

## Survivor 1 (and only): RLR, ridge likelihood-ratio read on a multi-delay correlation volume

### Idea

A static point at any depth moves at `mu + s*e`: the surround's mean velocity plus some amount along one parallax direction. RLR fits that ridge (mean, axis, spread) from the surround's normal-flow constraints with no ego-motion or depth, and reads how far the centre's velocity evidence lies across the ridge.

### Architecture

**Input and encoder**
- Events (x, y, t, p) at 640x480, 10 ms tick, head per event.
- `X_t` in R^[4,480,640]: per-polarity counts over 8 ms and per-polarity exponential time surfaces (tau 30 ms).
- Learned encoder (two 3x3 convs, about 0.9 K weights): `F_t = phi(X_t)` in R^[8,480,640].
- Stored state: a ring of 17 feature snapshots at 8 ms spacing (136 ms, about 84 MB at half precision). Nothing is transported.

**Motion source (structured, not claimed)**
- Delays `D_k` in {8, 16, 32, 64, 128} ms; integer displacements `d` in {-4..4}^2.

```
C_k(c, d) = mean over x in W_c of < F_t(x), F_{t-D_k}(x - d) >     W_c = 8x8 px, stride 4
C in R^[5, 81, 120, 160]
k* = longest delay whose peak displacement is <= 3.5 px
p = softmax(gamma * C_k*(c, .))
m_c = sum p d / D_k*
Cov_c = sum p d d^T / D_k*^2 - m_c m_c^T
(lambda_min, n_c) = minor eigenpair of Cov_c
c_c = n_c . m_c
w_c = N_events / (lambda_min + eps)
```

- Stated centroid resolution: about 0.2 px / D_k*, which is about 1.6 px/s at 25 px/s and 12.5 px/s at 220 px/s.

**Ridge fit (structured)**
- Three unrolled robust iterations.
- Gaussian annulus pools `G_R` at R in {24, 48, 96} px, inner radius 8 px.

```
A = G_R*(omega n n^T),  h = G_R*(omega c n),  mu = A^-1 h
r_c = c_c - n_c . mu
E[r_c^2] = n_c^T Sigma n_c + sigma0^2,   Sigma = sigma_s^2 e e^T
omega <- w_c * (1 - pi_prev(c)) * Cauchy'(r_c^2 / (n_c^T Sigma n_c + sigma0^2))
```

- `pi_prev` is the model's own mover probability from the previous tick.

**Read (structured), per cell and per scale**

```
q(a, b) = mean over valid k of C_k(c, (mu + a*sigma_s*e + b*sigma_perp*e_perp) * D_k),  a, b in {-3..3}
sigma_perp = max(sigma0, 0.25 px / D_k*)
Lambda = max over (a,b) of q  -  max over (|a| <= 2, b = 0) of q          (touch test)
u_IOC = (sum w n n^T)^-1 sum w c n   over cells within 8 and 16 px
delta = u_IOC - mu
z_par = delta . e / sigma_s
z_perp = delta . e_perp / sigma_perp
```

- Nine features per scale: Lambda, z_par, z_perp, chi2_IOC, sigma_s/sigma0, cond(A), log N, log G_R*N, mover share of the support.

**Memory**

```
Z(x, t) = alpha * Z(x - u_IOC*dt, t - dt) + [z_perp^2, Lambda, 1]      alpha set for about 0.3 s
```

- `Z` in R^[3,120,160] moves by whole-cell hops with a carried sub-cell phase, so there is no resampling.

**Head (learned)**
- Inputs: 27 scale features, Z (3), `q` at the middle scale through a learned 49-to-8 projection, per-pixel recency of both polarities (4), gyro flag.
- MLP 46-64-64-1, about 8 K weights.
- Optional ConvGRU decoder for masks, about 80 K.
- Total about 0.1 M weights. The Moving Border Ownership baseline is 16.8 M.

### Where sparse evidence adds up along motion

1. **Along an edge's space-time line.** The correlation lookup sums one edge's match with itself at two past instants along one candidate velocity.
2. **Along the ridge in velocity space.** The static background's evidence, across many edges at many depths, adds along the one-dimensional family `mu + s*e`. A mover's evidence does not land on it.
3. **Along the centre's path.** Z carries the across-ridge residual with the thing that produced it.

### Motion source and failure

- **Source.** The multi-delay local correlation volume. No ego-motion, depth, pose or IMU is used.
- **Twins as sources.** Plane-fit normal flow and a learned dense flow.
- **Flat correlation:** Lambda goes to 0 and the head falls back to recency features.
- **Support on a mover:** mu is biased. Countered by the robust weights, the previous-tick weight and three radii.
- **Flat scene or pure rotation:** sigma_s goes to 0 and the read equals its isotropic twin.
- **Mover along the ridge:** missed at that instant. Only Z can recover it, when the translation direction changes.
- **Single-orientation mover edge crossing the ridge:** Lambda = 0. Detection then rests on pooled z_perp, which needs two orientations within 16 px.

### Closest prior art and the exact difference

| Prior work | What it has | Difference |
|---|---|---|
| Lutwak, Rokers, Simoncelli (arXiv 2505.06686) | Static velocities lie on a segment; known self-motion | RLR estimates the segment from the surround's events |
| Rieger and Lawton 1985; Hildreth 1992 | Ego-free local axis | RLR also fits a spread, from normal constraints only, and tests constraint sets |
| Nelson 1991, constraint ray filtering (found by the novelty reviewer) | The touch test with a locus given by known observer motion | RLR's locus is estimated from the surround |
| Narayana 2013; Bideau and Learned-Miller 2016; MoA-Net | Flow angle after rotation compensation | RLR needs no rotation estimate or candidate translation |
| GMOS (arXiv 2605.30352) | Frozen geometry encoder on frames | RLR is structure on events |

- **Claimed after review:** (a) the surround-fitted spread from normal-constraint residuals with no ego-motion, depth or calibration; (b) reading a correlation volume in those whitened coordinates in a causal single-pass event model.
- **Not claimable:** the correlation front end, Z, the previous-tick weight, the term "likelihood ratio".

### Testbed and expected gain

- **Testbeds.** EVIMO2 `samsung_mono/imo` first. E-MOTION subset as replication. DSEC-MOTS as low-expectation control.
- **Headroom.** At most about 15 mIoU above the published 81.55-85.12 mIoU.
- **Proposer's expectation.** +1 to +2.5 mIoU over a matched time-surface ConvLSTM, and +0.03 to +0.05 per-event AUC over the isotropic twin inside the parallax-confusable stratum.
- **Proposer's chance** that both the isotropic and one-velocity twins lose: about 0.3.

### Establishing measurement and kill gate

- **Shortcoming.** One trained baseline (time surface into a small ConvLSTM, 3 seeds). The parallax-confusable stratum must hold at least 25% of false-positive events at 3x or more the rate elsewhere.
- **Shortcoming kill.** The stratum holds under 10% of errors, or the 27-point x 16 ms patch readout or a ConvLSTM with a 40 px field reaches AUC 0.95 inside it.
- **Cheapest kill gate, G0.** At least 20% of mover event mass in the ridge-test stratum on normal-projected flow and at least 10% of static events parallax-offset. Kill under 10% and 5%.
- **Noise floor.** Median sigma0 / sigma_s at most 0.5 on static cells; kill at 1 or above.
- **Aperture audit.** Fitted axis within 20 degrees of the true epipolar direction in at least 70% of cells.
- **G2.** Whitened minus isotropic at least +0.03 AUC; volume minus one-velocity twin at least +0.02.
- **Reduction check.** Gyro-derotated input reaching 80% of the gain closes it.

### Census adjustment: lowered

- **G0 has been measured and fails both bars on EVIMO2.** 0.3% of mover events on normal-projected flow (0.1% on full flow) against a 10% kill line. 1.5% of static events parallax-offset against a 5% kill line.
- **The kill is robust.** Given a surround the mover shares are 1.0% and 0.5%. With a 20 px/s noise floor only 2.6% of mover events are within 2 sigma of the surround at all.
- **Consequence for the isotropic twin (my reading).** Movers sit a median 365.9 px/s from the surround mean against a spread of 0.89 px/s, so an isotropic test already separates them.
- **Consequence for the noise floor (my reading; not run).** The measured spread (median 0.89 px/s) is below the motion source's stated resolution (1.6-12.5 px/s), so that gate is expected to fail on EVIMO2 as well.
- **What the census did not test.** RLR's 16 px pooled z_perp, its touch-test share, its 24 / 48 / 96 px supports, and parallax against the untracked room (30.5% of events, no depth).
- **Net.** On EVIMO2 as it can be scored, RLR's shortcoming is not there. RLR stays alive only for a testbed with larger local parallax spread; the proposal names the E-MOTION translation subset, which is not on disk.

### Twins

- **Isotropic** (Sigma = sigma^2 I): isolates the parallax discount.
- **Axis-only:** the Rieger-Lawton control.
- **Image-wide axis with gyro derotation:** the angle-field control.
- **Raw-moment:** isolates the aperture correction.
- **One-velocity** (plane-fit normal flow): isolates the volume.
- **Learned-flow:** the published residual pipeline.
- **Non-robust fit, and no previous-tick weight:** isolate the self-masking fixes.
- **No Z, and Z without transport:** isolate accumulation along the path.
- **Absolute read, and density centre-surround.**
- **Controls:** time-surface ConvLSTM with a 40 px field; 27-point patch readout; gyro-derotated input.

### Fixable objections with fixes

From the novelty reviewer:

1. **Missing ancestor for the touch test.** Cite Nelson 1991 and claim only "locus estimated from the surround".
2. **FORTH line.** Cite Argyros 1996 and Lourakis 1998, and add a per-patch robust linear-model twin.
3. **Mahalanobis flow tests exist** (Wedel 2009, Lenz 2011). State the delta as "covariance from the surround".
4. **Frames competitors now own the parallax problem** (GMOS, GeoMotion, "Moving Regions, Not Moving Objects"). Add one as a baseline on reconstructed frames.
5. **The image-wide axis prior drops novelty to 2.** Keep the local spread as the headline and the prior as a twin.

From the evidence reviewer:

6. **Unmodelled roll and looming.** Fit an affine mean (6 numbers) per annulus, or report across-ridge spread per radius and rotation tercile. Census: inside 40 px this spread is a median 0.89 px/s; larger radii are unmeasured.
7. **Mixed delays under acceleration.** Fit the ridge and read the centre at the same delay.
8. **Zero-lag bias from overlapping time surfaces.** Use non-overlapping count channels for the short delays.
9. **Few events per cell** (3.6-4.8 per 8 ms in an 8x8 window). The noise-floor gate is the test.
10. **No bar against the gyro image-wide-axis twin.** Add at least +0.02 AUC in the stratum, or state the claim as IMU-free parity.
11. **Report the confusable stratum's share of static events first.** Census: parallax-offset static events are 1.5%.
12. **Power.** Run the training-free gates leave-one-sequence-out over all 29 sequences.
13. **Z is comoving accumulation.** Gate it with RCD's R0 decidable share before it counts as a claim.

### Relation to the previous round (CRW-2, XAM, SES)

- **RLR frees CRW-2.** The 65-lane bank becomes a five-delay correlation volume. Explained lane mass becomes a touch test plus a pooled across-ridge coordinate. The fixed 6-40 px annulus becomes a robust three-scale fit.
- **Census on CRW-2.** Its G0 is killed, and RLR inherits that result.
- **XAM and SES** were merged this round into CBP, which failed the evidence review. The census passes XAM's geometry gate (80.2%) and puts SES's rotation-dominant regime at 20.1% of static events.

## Which survivors combine into one model

There is one survivor, so there is no survivor-with-survivor combination. The reviewers placed these rejected designs inside RLR as arms or twins, not as mechanisms:

- **RMF:** recursive static-weighted ridge against the one-shot fit; K = 3 against K = 1 hypotheses per cell.
- **RCD:** likelihood-ratio deposits against unit counts; tagged against untagged gather; censored against uncensored reference.
- **ODO:** the long-baseline displacement input.
- **PAL:** locked slots as a constraint source.
- **CBP:** designed to share RLR's front end and head. It is not a survivor.

All of these inherit RLR's census result on EVIMO2.

## Rejected mechanisms

| Mechanism (target) | Rejected by | Fatal objection | What kills it | Kept |
|---|---|---|---|---|
| **CBP**, carried-background prediction with missing events (H1 / H3) | Evidence | Every novel event founds its own tenant, so a mover edge is "confirmed" after its first crossing and the surplus channel carries no mover information. What is left is accretion and deletion, which cannot tell a mover from a static depth edge on EVIMO2 | BTN's objection (a chain looks stationary in its own frame); Moving Border Ownership already harvests the border cue | The deficit channel is the one unpublished element across XAM, SES and CBP; the G-B0a polarity test |
| **RFM**, rider-frame memory (H1) | Novelty | The substrate is published on events and not cited | SOFAS 2017 (comoving event accumulators born from unmatched events); EMSMC and Zhu-Elgammal 2017 for the census; Kim 2014 for the travel clock | Riders as a motion source or twin; gate G-R0; survived the evidence review |
| **CLD**, clutter-locked Doppler memory (H3 / H1) | Evidence | The lock assumes centre and reference translate together, but the reference is 96-192 px away. No regime is both valid and irreducible. The memory is per cell while the task is per event | Reduction to gyro derotation in the far field and to one-velocity compensation on flat scenes | The clutter-width gate on M2E-UAV with the gyro arm first, if that data is downloaded |
| **ODO**, odometer chains (H2) | Evidence | Bounded error holds only for a straight, non-rotating edge. Cross-edge hops compound (at 3% per hop, 47% of 256 ms records are clean). Normal components only | Reviewer's curvature and hop arithmetic; RLR's census result | The exact-long-displacement against instantaneous-velocity arm inside other gates |
| **RMF**, ray-classed motion posterior (H2) | Both | Its one new idea is RLR's ridge. Its first gate accumulates absolute velocity over 150 ms or more under a handheld camera | Jepson-Black 1993, TEGBP, dynamic occupancy grids; RLR already has Z and the mover weight | Arms of RLR |
| **RCD**, ridge-censored deposits (H2) | Both | No element of its own. The gather is ballistic over 80-400 ms. It reinstates a coarse fixed velocity set | Duplicate of RLR's Z; radar whitening plus track-before-detect; Bideau 2016 | The R0 decidable-share census number |
| **OCL**, owner-carried layers (H1) | Both | The claimed second cause (foreign writes into a mover's own-frame memory) is absent for opaque objects. The W-test's oracle arm leaks labels | Tao-Sawhney-Kumar 2002 dynamic layers; SOFAS | The rule that mover events may not confirm the background, moved into CBP; the W-test with a corrected leak control |
| **RRL**, rate-routed recurrent layers (H2) | Both | Every part is published. Its establishing measurement does not isolate the claim | MELSTM (arXiv 2610.28771, now verified: two slots transported by their own velocity); Neural EM; Competitive Collaboration | The learned twin; mixed-cell error share with a mask dilation control |
| **PAL**, predicted-arrival lock (H2) | Both | The carrier is published. The constant-slowness "free law" is wrong for a mover seen from an accelerating camera | Mueggler 2015 (timed neighbour prediction); Hua et al. 2025; the Irani-Anandan principle that closed PRL | The sub-floor error-share bar on object-pooled residual |
| **BDS**, two-aperture Doppler memory (H2, stereo) | Both | The test is published for the same purpose. It stands on CLD. The canceller cannot cancel in bins 6-48 px/s wide | Argyros and Orphanoudakis 1997 | The monocularly unflaggable share as a census number |

**Census effect on the rejected set**
- **Lowered with RLR:** RMF, RCD and ODO, because each is conditional on CRW-2's census.
- **Pool raised:** RFM and CBP, the two H1 designs. H1 passes, and CBP's geometry gate passes at 80.2% (63.6% under the strict count).
- **Counterweight for CBP:** 56.6% of mover blocks fire 3 or more events per 50 ms themselves. This is the "mover fills the deficit" case the evidence reviewer raised.

---

# Part 3. Next measurements

Ordered. All on-disk items run on Slurm.

| # | Measurement | Bars | Data on disk | Cost |
|---|---|---|---|---|
| 1 | **Census add-ons**, in the existing script | (a) Monocularly unflaggable share of mover edge-event mass: pass at least 30% with at least 60% of it recovered given disparity at 1 px noise; kill under 15%. (b) CBP's complementary number: share of deficit blocks where the mover fires fewer than one same-polarity event per deadline; no bar set | Yes | (a) half a day, CPU-minutes. (b) not stated. A full census run is 15 min on 8 CPUs |
| 2 | **H1 feature test.** Decayed per-event state at 4, 16, 64, 250, 1000, 4000 ms in lab, gyro-derotated and oracle-registered frames, with the 27-point x 16 ms patch as control | Shortcoming: best lab horizon in the top flow tercile at most 1/4 of the bottom tercile's. Pool: oracle minus (lab + patch) at least +0.05 AUC in the top tercile, lower bound above 0. Kill: horizon ratio under 2 or oracle gain under +0.02. Reduction: derotation reaching 80% of the oracle gain closes carried memory | Yes | CPU only; cost not stated in the inputs |
| 3 | **One trained baseline** (time surface into a small ConvLSTM, 3 seeds), errors read by stratum | Few-event movers: recall at 5% static false positives at least 15 points below the top quartile; no pool if stratum AUC is 0.95 or more. Parallax-confusable stratum: at least 25% of false-positive events at 3x the rate; kill under 10%. Mixed cells: at least 25% of errors at 3x the rate, with masks dilated and eroded by 2 px as control | Yes | 20-30 GPU-hours |
| 4 | **G-R0 rider survival**, only if step 2 shows a pool. Learned lock as default, structured lock as twin, ground-truth-flow riders as ceiling | Pass in the top flow tercile: at least 50% of riders alive and within 3 px at 250 ms and at least 25% at 1 s; median survivor error at most 1.5 px; a rider aged 250 ms or more covers at least 70% of events and 60% of mover events. Kill: under 25% at 250 ms, median accurate life under 140 ms, or coverage under 40% | Yes | 3-4 days of code, under 50 CPU-hours |
| 5 | **G-B0a physics**: predicted polarity of the next crossing on static background | At least 75% overall and 70% in the top speed tercile; kill under 65% | Yes | 1-2 days, CPU-minutes |
| 6 | **G-R1 and G-R2 value gates**, only after steps 2 and 4 pass | G-R1: census features + patch minus lab memory + patch at least +0.03 AUC in the top tercile, at least 50% of the oracle gain; kill if ground-truth-flow riders gain under +0.02. G-R2: census read minus nearest-rider read at least +0.02 AUC at boundaries; kill under +0.005 | Yes | About 2 days of code, 30 CPU-hours |
| 7 | **RLR G0 and noise floor on a second testbed** (E-MOTION translation subset) | G0: 20% and 10%, kill under 10% and 5%. Noise floor: sigma0 / sigma_s at most 0.5, kill at 1 | **No.** E-MOTION is a 2.1 TB set (subset only) | Download plus instrument code 5-6 days, 20-40 CPU-hours |
| 8 | **M2E-UAV** for H3 | CLD clutter-width gate: at least 80% of static energy within +-12 px/s, kill under 60% | **No.** 21.4 GB through an untested link | 2-3 days of code, under 20 CPU-hours after download |

**Notes on the order**
- **Step 1(a)** bounds what any monocular H2 mechanism can reach and tells you whether a stereo direction is worth opening. Both reviewers asked for it.
- **Step 2 comes before any H1 design work.** RFM, CBP, XAM and SES all stop if the oracle pool is under +0.02.
- **Run step 2 leave-one-sequence-out over all 29 sequences.** The eval H1 interval reaches 17.9% and the eval H4 interval straddles its line.
- **Two cheap arms to add to step 2:** a signed leaky-integral lab-frame control, and an exact long displacement against an instantaneous velocity through the same read.
- **Not recommended on EVIMO2:** RLR's noise-floor gate and R0, because G0 has already failed there.
- **Before the next run:** commit the census script.

---

# Verdict

**The one mechanism to build first if its gate passes is RLR**, because it is the only one that passed both reviewers. Its gate has not passed. G0 failed on EVIMO2 by a wide margin: 0.3% against a 10% kill line for movers, and 1.5% against 5% for static events. RLR can be built only if G0 and the noise floor pass on a testbed with real local parallax spread, and that data (E-MOTION) is not on disk.

**Risk that RLR's shortcoming is not there, updated by the census**
- **Before the census.** The framing prior that H2 can carry a method was 0.25-0.3. The proposer's chance that both twins lose was about 0.3.
- **After the census.** On EVIMO2 this is a measured kill, not a probability: movers sit hundreds of px/s off a surround whose spread is about 1 px/s, so there is nothing for a parallax discount to fix.
- **What remains.** The untested room parallax (30.5% of events, unscoreable) and a different dataset.
- **Recommendation.** Do not spend instrument time on RLR for EVIMO2.

**Where the evidence now points**
- **H1 has a pool on disk.** 48.6% of mover events and 82.4% of static events are over the dwell line, with 19.1 M mover events in the pool.
- **No H1 mechanism is licensed.** RFM failed novelty (SOFAS 2017). CBP failed evidence (its tenants confirm movers).
- **The reviewers left one stated route.** Host CBP's missing-event read per rider, restore a background class so mover events stay novel, and add twins that reproduce SOFAS and Zhu-Elgammal. That merged design has not been reviewed, so it is unverified.
- **Risk that H1's shortcoming is not there.** The census removes one failure mode (no dwell problem on disk). It does not show that any model loses accuracy in the fast-background tercile. A plain ConvLSTM at 5 ms ticks reportedly reaches 81.55-85.12 mIoU, and the framing prior that H1 is large was 0.3. The H1 feature test (Part 3, step 2) settles it and kills every carried-memory design at once if the oracle gain is under +0.02.

**In one line:** build nothing yet; run the H1 feature test, and send a merged rider-plus-deficit design to both reviewers only if that test shows a pool.
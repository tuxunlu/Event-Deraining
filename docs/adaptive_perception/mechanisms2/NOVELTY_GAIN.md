# Novelty x gain analysis and mechanism search (2026-12-13)

## Answer

- **Two of nine proposed mechanisms survive both reviewers:** ECPC (Event-Clocked Presence Carry, novelty 3 x gain 3 = 9) and CRS (Clutter-Referenced Score, 2 x 2 = 4). All 18 verdicts were returned, so none is unverified.
- **Neither is justified for a build today.** Each depends on a CPU measurement over stored detections that has not been run, and both reviewers put the expected gain under the +1.5 mAP bar.
- **Gain and novelty do not coincide strongly in any cell.** The largest pools (exact boxes, pretraining) are not mechanism pools. The cells that fit a velocity-selective memory best have almost no automotive headroom.
- **Three CPU measurements decide cells A, C and D.** They run on files that already exist. A fourth (three base seeds on eTraM, about 13 GPU-h) is needed before any effect under +1 mAP can be read.

---

# Part 1. Where the gain is and where the novelty is

## 1.1 Headroom ledger

Every eTraM and 1 Mpx number is one checkpoint per detector. The seed spread there has never been measured (it is 1.2 mAP on DSEC).

| Pool | Ceiling | Nature | Confidence |
|---|---|---|---|
| Exact GT box for every existing hit (snap oracle) | +33.9 / +34.6 mAP (eTraM RVT-B / TESPEC); +27.4 / +28.1 (1 Mpx) | Label | Full split. Near zero recoverable from events on eTraM: d = -0.006 [-0.016, +0.001] |
| Temporal averaging of a track's own boxes | +0.73 / +0.89 mAP (eTraM); +1.49 / +1.57 (1 Mpx), with GT motion | Temporal | Full split, oracle motion |
| Input resolution 2x (eTraM 320x180 -> 640x360) | Realised +1.05 mAP, +1.7 AP75; snap-oracle loss unchanged (+34.6 -> +34.9) | Spatial | Single seed, TESPEC on eTraM only |
| Event-visible box fault | d = +0.016 [+0.008, +0.024] / +0.021 [+0.012, +0.028] IoU (1 Mpx small pedestrians); +0.013 [+0.002, +0.023] (eTraM RVT-B small boxes); mAP worth not measured | Spatial | Full split; 1 Mpx instrument weak (sens +0.014), sign only |
| Never-detected boxes, GT box inserted | +5.02 mAP (eTraM, 6.9% of GT); +7.57 (1 Mpx RVT-B, 11.7%); +5.88 (1 Mpx TESPEC) | Mixed | Full split; exact boxes and zero false-positive cost |
| Earlier detection (first hit carried back) | +1.06 mAP (eTraM); +1.03 / +0.79 (1 Mpx), detector's own box, non-causal | Temporal | Full split. Causal: 0.5 s earlier is worth +0.2 to +0.4 |
| Rescoring (raise sub-threshold boxes on missed GT) | +0.46 (eTraM, floor 0.1); +0.64 / +0.54 (1 Mpx). GT-free tracker promotion: -0.01 to 0.00 | Temporal | Full split; pre-stated +1.5 gate failed |
| Perfect re-ranking of existing detections | +3.32 mAP (1 Mpx TESPEC, AP50 82.7 -> 90.4); +3.44 (1 Mpx RVT-B); +2.22 (eTraM, floor 0.1, lower bound) | Mixed | Full split; composition not decomposed; about +2.7 is false-positive demotion |
| Stopped-object hold (last box) | +1.46 mAP eTraM LSTM (+0.37 without test_day_005/007); +1.20 eTraM TESPEC (+0.21); +0.66 / +0.45 (1 Mpx) | Temporal | Full split, perfect release. Realised: box hold +0.43; event-gated hold -1.0 mAP; plain 10 s hold -6.8 |
| Perfect tracker (keep every object once detected) | +3.09 / +3.12 mAP, AP50 72.5 -> 86.3, recall 0.755 -> 0.931 (eTraM); +1.10 / +0.87 (1 Mpx) | Temporal | Full split, GT identity and motion. Realised +0.33 (untuned constant-velocity tracker) |
| Memory-attributable forgetting of silent objects | About 1,060 boxes = 0.5% of eTraM test GT | Temporal | Single seed, 1,420 episodes; CI at 3-10 s is [0.24, 0.88] |
| Perfect identity on existing detections (DSEC) | +6.04 HOTA against a max_age-3 tracker; byte10 takes +1.42 / +1.06 for free | Temporal | Single seed; oracle not rerun on byte10 (residual +1.8 to +4.6) |
| Coasting through detection gaps (DSEC) | +3.20 / +3.78 HOTA with GT box; low-evidence gaps only +0.15 to +0.51 | Temporal | Single seed |
| Track-before-detect | -2.50 HOTA (hand-set); -3.15 HOTA (learned cell) | Temporal | Single seed; shows no headroom, does not prove none |
| Silence on a moving camera (DSEC) | 0.05-0.45% of GT boxes silent | Temporal | Full split; no pool |
| Ending cue (hidden vs gone, eTraM) | AUC 0.566 [0.479, 0.636] against a 0.58 bar; static-occluder endings n = 1 | Temporal | Full split, pre-registered; zero |
| Memory vs no memory | DSEC +1.2 mAP (n.s.), +5.6 HOTA; eTraM +1.4 / +1.3 mAP | Temporal | Single seed; already realised by standard cells |
| Pretraining of memory weights / backbone | +4.6 to +5.9 mAP (DSEC), +2.0 (eTraM), retention beyond 10 s 0.46 vs 0.06; TESPEC +1.9 / +2.8 | Data | Single seed; already realised |
| Thin input windows (5 ms) | -18.9 to -35.9 mAP at 10x; a 50 ms sliding window every 5 ms loses 0.00 (stateless) at 10x compute | Compute | Full split, frozen checkpoints |
| Memory clock (same window, 10x steps) | Step-trained memories lose 3.0-11.4 mAP; lru@zoh loses -0.44 [-0.82, +0.16] | Temporal | Full split; lru@zoh sits 6-7 mAP under the pretrained LSTM at 1x |
| Compute at 5 ms output (ATCE / TTC) | 15.8 GMAC per step on 1 Mpx; design estimates 17-40% of that | Compute | Unmeasured, arithmetic only |
| Comoving vs fixed-box accumulation | +0.026 [0.015, 0.036] / +0.018 [0.007, 0.030] AUC at 800 ms (rule needed 0.03); reach 2.9% of eTraM boxes | Temporal | Full split, oracle velocity; four other nulls |
| Label timing | +0.08 mAP | Label | Full split; closed |
| Foreign events as cause of lost stopped objects | Silent recall +0.018 (bar 0.03); stationary recall +0.004 | Spatial | Full split; zero |
| Confidence threshold 0.1 instead of 0.3 | Faint recall 0.440 -> 0.546 (eTraM) | Free row | Full split |
| Input-representation changes | About +0.5 mAP | Temporal | Literature and arithmetic |
| Published stopped-object methods | Kugele 0.204 -> 0.214 mAP; TEDNet 62.8 vs 55.2 mAP@0.5 | Temporal | Literature, weaker bases |
| Expected-observation gate (simulator) | Identity after stops .61 -> .83 | Temporal | Smoke only; no real-data pool |
| EV-UAV gap | Brief's 0.656 IoU not found in any file | Unknown | Unmeasured |

Box quality holds 27-35 mAP and events cannot fix it. So a mechanism that keeps or adds detector-quality boxes shows 3-5 times larger in AP50 and recall than in mAP (hold +1.46 mAP vs +5.4 AP50; perfect tracker +3.09 vs +13.8). A method paper here must fix AP50, recall strata and HOTA as claim metrics in advance and still report mAP.

## 1.2 Corrections to earlier beliefs

1. **Re-ranking is +3.32 / +3.44 mAP on full 1 Mpx splits and +2.22 on eTraM.** The +2.63 figure was the 4-sequence smoke run.
2. **Never-detected is +5.0 to +7.6 mAP, but with exact GT boxes and no false-positive cost.** It overlaps the box-quality pool and cannot be compared with detector-box oracles.
3. **Hold range is +0.45 to +1.46 mAP (+1.66 on the fresh LSTM), not +0.66 to +1.2.** Without test_day_005/007 it is +0.21 to +0.60.
4. **The comoving +0.02 AUC is at 800 ms with oracle velocity.** At 50 ms the tube equals the fixed box by construction.
5. **+6.0 HOTA is the whole identity oracle against a max_age-3 tracker, and it is not small.** The small parts are cause-specific: overlap +0.49, camera +0.03, low-evidence gaps +0.15 to +0.51.
6. **The 2x resolution arm gave +1.05 mAP on one seed.** "About +1 mAP, within unknown noise" is the accurate statement, not "unchanged".
7. **1 Mpx pedestrians are not the only event-visible box fault.** eTraM RVT-B small boxes show d = +0.013 [+0.002, +0.023]. The +12.3 pedestrian snap oracle is not the size of the fault.
8. **"Sliding window loses 0" holds only for the stateless detector (0.00) and lru@zoh (-0.44).** Step-trained memories lose 3.0-11.4 mAP.
9. **TESPEC was scored on eTraM and 1 Mpx only.** All DSEC results are RVT-B. The rescoring, contrast and TESPEC ledgers exist only as JSON.
10. **Rescoring oracle is +0.46 / +0.54 / +0.64, and AP75 falls under it.** GT-free promotion recovers 0.00 to -0.01.
11. **The EV-UAV "33K bank at 0.656 IoU" has no source.** Notes on record give ConvLSTM 0.776 as the best online model.
12. **The brief omitted pretraining.** It is larger than every temporal oracle with realistic boxes.
13. **"ATCE and TTC survive" means on paper only.** Their gate (L* > 10 mAP) is unevaluated; B1 and B2 have not run.
14. **The "-45.7 at 10x" S5-style number is a normalisation artefact of the local LRU.** It says nothing about published S5.
15. **"0.5% of test boxes" and "6.9% recoverable by a perfect hold" are different quantities.** The first is memory-attributable silent retention, the second is all not-moved objects under an oracle.

## 1.3 Novelty x gain matrix (condensed)

G = gain (1-5), N = novelty (1-5), F = temporal-mechanism fit (1-5). G = 3 means an oracle over +1.5 with realistic boxes on at least one full split; N = 6 minus crowdedness, lowered where frame-video or classical work holds the mechanism.

| Cell | G | N | GxN | F | Basis in one line |
|---|---|---|---|---|---|
| Never-detected, 1 Mpx | 3 | 4 | 12 | 2 | +5.9 / +7.6 with GT boxes; only 11-16% evidence-limited |
| **False-positive ranking x temporal score** | **3** | **4** | **12** | **3** | +2.2 to +3.4 oracle; no event paper; composition unknown |
| Pretraining (recipe) | 5 | 2 | 10 | 1 | Realised; a confound, not a mechanism |
| **Lost-after-found x top-down memory** | **3** | **3** | **9** | **5** | +3.09 mAP on eTraM only; TEDNet, PVM, EAM are close |
| **EVIMO2 velocity contrast** | **3** | **3** | **9** | **4** | Literature only, nothing run locally |
| 1 Mpx small-pedestrian box fault | 2 | 4 | 8 | 2 | Sign only; mAP worth unmeasured |
| Moving-observer UAV | 2 | 4 | 8 | 5 | No data on disk; numbers conflict |
| Never-detected, eTraM | 2 | 3 | 6 | 2 | 57% evidence-limited; second window derived at +0.5 to +0.7 |
| Dropped-gap coasting (DSEC) | 2 | 3 | 6 | 4 | byte10 already takes a third to a half |
| Whole-recording memory (LRDet setting) | 2 | 3 | 6 | 5 | Single source, no code; local ceilings small |
| Tiny-target identity | 2 | 3 | 6 | 4 | No oracle-identity ceiling; label noise |
| PEOD low-light | 2 | 3 | 6 | 3 | Unverified; not on disk |
| Exact box x refinement | 1 | 5 | 5 | 1 | Empty because it is not an event-side problem |
| Silence / ending cue | 1 | 4 | 4 | 5 | AUC 0.566 against a 0.58 bar |
| Identity (DSEC) | 2 | 2 | 4 | 4 | Residual +1.8 to +4.6 HOTA unknown |
| 5 ms output (ATCE / TTC) | 2 | 2 | 4 | 4 | Compute pool; crowdedness 5 |
| EBSSA space objects | 2 | 2 | 4 | 5 | Shift-and-stack is classical |
| Latency-aware drone detection | 2 | 2 | 4 | 3 | ChronoFuse occupies it |
| Earlier detection | 1 | 3 | 3 | 4 | +0.2 to +0.4 causal |
| Sub-threshold raise | 1 | 3 | 3 | 4 | Oracle +0.5, GT-free 0.00 |
| Settings without a benchmark | 1 | 3 | 3 | 4 | Nothing to measure |
| Box averaging | 1 | 2 | 2 | 2 | Under the bar with GT motion |
| Stopped-object hold | 1 | 2 | 2 | 5 | Kugele's rule; 70% in two sequences |
| Forgetting of silent objects | 1 | 2 | 2 | 5 | 0.5% of boxes |
| Track-before-detect | 1 | 2 | 2 | 4 | -2.50 / -3.15 HOTA |
| Comoving bank, automotive | 1 | 2 | 2 | 5 | Five nulls |
| Clock-robust memory | 2 | 1 | 2 | 4 | S5, Mamba, CfC cover it |
| Input resolution 2x | 1 | 1 | 1 | 1 | Standard lever |
| Input representation | 1 | 1 | 1 | 2 | Dead list |
| Static EV-UAV | 1 | 1 | 1 | 3 | Crowdedness 5; LeDet 88.98 IoU |

One score is generous. EVIMO2 has G = 3 from other people's tables, while the scoring rule gives 2 for "no local measurement". The gain reviewer rejected both cell-B mechanisms on exactly that ground.

## 1.4 Where gain and novelty do NOT coincide

- **Large gain, no mechanism.** Exact boxes (+27 to +35 mAP) are label-bound. Pretraining (+2 to +5.9 mAP) is a recipe and has fit 1. Never-detected on 1 Mpx has the top product but fit 2, and its ceiling uses GT boxes.
- **High novelty, no gain.** Box tightness (N 5, G 1), the ending cue (N 4, G 1), the 1 Mpx pedestrian box fault (N 4, unmeasured in mAP), and moving-observer UAV (N 4, no data).
- **Best fit, no gain.** Stopped-object hold, silent-object retention, the comoving bank and the ending cue all have fit 5 and gain 1. This is where a velocity-selective memory would be most at home, and the ledger says the pool is empty on automotive data.
- **Crowded.** Low latency (5), static EV-UAV (5), rate generalisation (4), motion-aligned state (4).
- **Narrower than the map suggests.** Top-down steering reads as nearly empty on events (1-2), but TEDNet already does tracking-assisted detection on 1 Mpx and the PVM and EAM specs were judged anticipated here.

## 1.5 Opportunity cells

**A. False-positive ranking with temporal evidence in the score (1 Mpx, eTraM).**
- It has the best product with a realistic-box oracle: +3.32 / +3.44 / +2.22 mAP, of which about +2.7 is demoting false positives that outrank true positives.
- No event paper reports calibration or in-network rescoring. The idea is old in frame video (Seq-NMS, T-CNN tubelets, IoU-aware heads), so novelty must come from the evidence source and from being single-pass.
- The fit is unknown. If the high-scoring false positives are transient or motion-inconsistent, it is a memory problem. If they are duplicates or near misses, it is a head problem. If they are detections on filtered-out or unlabelled objects, it is label-bound.
- The only GT-free attempt (tracker promotion) realised 0.00.

**B. Velocity contrast under ego-motion (EVIMO2 now; M2E-UAV / AE-UAV when available).**
- This is the one setting where the physics argues for a velocity memory and against the local-support cue that wins on static EV-UAV.
- Nothing is measured locally. Published IoU is 64-85 on EVIMO2 depending on method and protocol.
- The automotive comoving nulls and LeDet's ablation both predict a lab-frame model may suffice.
- Both mechanisms proposed here failed the gain review for lack of a measured shortcoming.

**C. Objects lost after they were found (eTraM, static camera).**
- It matches the project goal and has the best fit. The oracle is +3.09 mAP, +13.8 AP50, recall 0.755 -> 0.931.
- It rests on one dataset. The hold half falls from +1.46 to +0.37 without two sequences. The moved half (+1.63) has no concentration check.
- Every hold tried so far loses on held false positives (event-gated -1.0 mAP, plain 10 s -6.8).

**D. First detection of small objects on 1 Mpx.**
- It is the largest recall pool and nobody targets it.
- The evidence points away from a temporal mechanism: events are mostly sufficient, tracks are about 4 boxes long, and following the object adds +0.02 AUC.
- It stays on the list only until the cause split is done. Labels come from an RGB detector, so part of the stratum may be label error.

A, C and D act on different boxes. Adding the oracles gives at most about +4.2 mAP on 1 Mpx TESPEC (3.32 + 0.87) and +5.3 on eTraM (2.22 + 3.09). No joint oracle has been run.

---

# Part 2. Mechanisms

Nine mechanisms were proposed. Both reviewers returned a verdict on all nine. Two survive both.

| Rank | Mechanism | Cell | Novelty (reviewer) | Gain (reviewer) | Product |
|---|---|---|---|---|---|
| 1 | ECPC: Event-Clocked Presence Carry | C | 3 | 3 | 9 |
| 2 | CRS: Clutter-Referenced Score | A | 2 | 2 | 4 |

## 2.1 ECPC: Event-Clocked Presence Carry (product 9)

**Idea.** A small presence field is written by the detector's own detections. It moves only as far as the events certify travel, stays unchanged in silence, and can be released only where events are present. The unchanged detection head reads it in the same pass.

**State.** Grid at stride 4 of the 320x180 eTraM input: 45x80 cells. Nine channels per cell (32,400 floats): presence P in [0,1], sub-cell offset o in [-0.5, 0.5]^2, carried velocity u (2), box size s = (log w, log h), class (2).

**Event transport measurement (no parameters).** From 10 ms count bins n_b, for 17 lanes v (zero plus 2 speeds x 8 directions):
```
S_v(x)  = sum_b n_b(x + v*tau_b)                                  comoving stack
C_v(x)  = sum_{x' in 3x3} S_v(x')^2 / (sum_{x'} S_v(x') + eps)    pile height
A(x)    = 1 - exp(-N(x)/N0),  N = events in the 3x3 neighbourhood  activity
d(x)    = sum_v softmax_v(beta*C_v) * v                           certified displacement
kappa(x)= A(x) * relu(max_{v!=0} C_v - C_0) / (max_v C_v + eps)   certainty in [0,1]
```

**Update per 50 ms step.**
```
1. Advance:  o <- o + kappa*[(1-rho)*d + rho*u];   u <- u + kappa*eta*(d - u)
             kappa = 0 leaves the object where it is.
2. Hop:      when |o_i| > 0.5 the cell's 9 channels move one cell, o_i reduced by 1;
             on collision the larger P wins. No interpolation.
3. Read:     G = [P, P*o, P*u, P*s, A, kappa];  F_l <- F_l + W_l*G,  W_l zero-initialised 1x1 conv.
             Boxes come only from the unchanged YOLOX head.
4. Write:    D(x) = highest score of this step's boxes centred in x.
             P <- P + lambda_b*relu(D - P)        (innovation only)
5. Release:  P <- P*(1 - A*r)*exp(-dt/tau_max),  r = sigmoid(MLP[P, D, A, kappa, C_0, max_v C_v, |u|, s])
             A = 0 gives no release.  tau_max = 60 s.
```
About 10k learned parameters (W_l about 8k, release MLP about 1.5k, five scalars), under 0.1% of RVT-B.

**Training.** Fine-tune from the pretrained checkpoint on clips of 41-81 windows, closed loop, with CenterTrack-style corruption of D. The loss is the unchanged detection loss.

**Required twins.** (a) time clock (kappa = 1, d replaced by u); (b) free release (r not multiplied by A); (c) centroid twin (d from the first moment of events, no lanes); (d) lifted field over the 17 lanes; (e) supervision only (long clips, no field).

**Why it addresses the shortcoming.**
- 72% of eTraM misses are objects found earlier (45% not moved, 27% moved).
- Constant-velocity coasting gains recall (faint 0.440 -> 0.547) but loses mAP, because the box keeps moving on a time clock. Here the box moves only by event-certified displacement.
- The Kugele hold releases on any event in the box, yet 23,155 of 37,319 stationary boxes contain the object's own events. Here events with no net travel do not release by rule.
- Innovation-only writes limit held duplicates and one-frame false detections.
- The velocity lanes serve only as the travel measurement. The lifted field is a twin, not the claim.

**Closest prior art and the difference.**
- **TEDNet / PermaTrack:** learned permanence in an unstructured ConvGRU, no memory transport, no stated release rule. ECPC makes hold the default by structure and bounds release by event activity.
- **Kugele CVPRW 2023:** box memory released at an event-count threshold. ECPC's release is learned, inside the network, and travel moves the box instead of deleting it.
- **Classical event-driven trackers** (Litzenberger 2006, Lagorce 2015, jAER, cited from the reviewer's memory): position updates only on events. The centroid twin is that tracker.
- **Memory Maps (arXiv 2303.03508):** detection-written heatmap moved by measured ego-motion and fed back, on frames.
- **Not found in print:** event-clocked transport of object state, and activity-bounded release, inside a detector memory. Twins (a) and (b) test exactly those. If both tie, nothing new is left.

**Expected gain, bounded by the ledger.**
- Ceiling: +3.09 mAP, AP50 72.5 -> 86.3 on eTraM. Hold half +1.46 (+0.37 without two sequences), moved half +1.63.
- Realised so far by cheap fixes: +0.33 and +0.43; event-gated hold -1.0.
- Proposer: +0.9 to +1.4 mAP, +4 to +6 AP50, stationary recall 0.326 -> about 0.50.
- Gain reviewer: +0.4 to +0.9 mAP, +2 to +4 AP50, and +0.2 to +0.4 mAP outside the two heavy sequences.
- Both are under +1.5 mAP. Claim metrics must be AP50, recall strata and HOTA, fixed in advance. No claim on 1 Mpx (ceiling +0.87 to +1.10).

**First kill gate (training-free, CPU on Slurm, stored detections plus cached 10 ms counts).**
- **Step 0:** split the +3.09 by part and by sequence; decompose the event-gated hold's -1.0 mAP into false-from-birth, stale and duplicate boxes.
- **Step 1:** take the existing constant-velocity re-emission tracker (`etram_hold.py --mode motion`) and change only the coast distance (kappa*d) and the release (only when A > 0 and no certified travel explains it).
- **Pass:** precision of re-emitted boxes at least +10 points over both the constant-velocity coast and the Kugele hold; mAP >= 37.46 (base +1.0); silent recall >= 0.41 with no mAP loss; >= +0.5 mAP without the two heavy sequences.
- **Kill:** mAP gain under +0.7, or precision lift under 5 points, or the centroid twin within 0.2 mAP of the lane version.
- **Cost:** 2-3 days of code, CPU-hours. Full programme if it passes: about 150-200 GPU-h.
- The in-network version must then beat this emulation by >= +0.5 mAP or +2 AP50.

**Fixable objections and fixes.**

| Objection | Fix |
|---|---|
| Moved half may be as concentrated as the hold half | Step 0 first; if it sits in two sequences the pool is gone |
| Gate compares only against an untuned coast | Add a tuned ByteTrack / OC-SORT with a fitted release classifier at matched re-emitted-box count |
| Clips of 41-81 windows (2-4 s) cannot teach release for the 54% of recoverable boxes that are 3-30 s past their last detection | Train on longer clips, or show how release generalises |
| Supervision alone may do it (retention beyond 10 s is 0.46 vs 0.06 from pretraining) | Supervision-only twin and TEDNet-style long-clip arm at three seeds |
| kappa = 0 with A > 0 is the common case (62% of stationary boxes contain events), so the decision falls on the learned release | Report release behaviour on that stratum; ending-cue AUC is only 0.566 |
| Lanes will probably tie the centroid twin (four comoving nulls; one cell is 16 sensor px) | Keep twin (c) in the paper; if it ties, credit the classical tracker and drop the lane claim |
| Novelty overstated | Cite classical event trackers and Memory Maps; claim only the two elements not found in print |
| One static-camera dataset | A second set is needed; EVHW was not found by search |
| No seed spread | Three base seeds (about 13 GPU-h) before any trained arm |

## 2.2 CRS: Clutter-Referenced Score (product 4)

**Idea.** Keep running quantiles of the detector's own dense objectness logits per recording and per image region. Use them to set a gain and bias on the logit, so the score means "how far above this context's clutter level".

**State (per recording, zero-order hold, eta = 1 - exp(-dt/tau)).** z_t[c,l,x] is the class-conditional objectness logit before NMS.
- G[c,l,2]: running q50 and q90 over all cells, tau = 20 s (18 numbers).
- M[c,2,12,20]: the same per region on the stride-32 grid, tau = 5 s moving camera, 60 s static (1,440 numbers).
- D[c,V,2,12,20] and P[V,12,20]: the same per motion lane, V = 9, plus a lane occupancy prior. This arm is an ablation.

**Write (after the tick's output, stop-gradient).**
```
for alpha in {0.5, 0.9}:
  q_alpha <- q_alpha + eta * s * (alpha - mean_x 1[z <= q_alpha]),   s = q90 - q50
```

**Read (same forward pass, inside the objectness branch).**
```
m  = (G[c,l], M[c,r(x)], D[c,v*,r], -log P[v*,r])
z' = a_theta(m) * z + b_theta(m),   a = softplus(.) initialised to 1, b to 0
```
One MLP 9 -> 32 -> 2 with a class embedding, under 2K parameters. The map is monotone in z for a fixed context, so it cannot reorder detections of the same class, level, region and lane in one window.

**Training.** YOLOX losses plus a Rank & Sort loss pooled over all anchors of all frames of all clips in the batch, with clips from different recordings. Stage 1 trains the readout on cached logits with the trunk frozen. Stage 2 fine-tunes head and last stage.

**Why it addresses the shortcoming.**
- The oracle is a dataset-level ranking. A per-window score has no access to how often this recording or this region produces a response of that size.
- Normalising against a remembered clutter level is the constant-false-alarm-rate fix for that. It demotes and moves no box.
- It does nothing for duplicates, near misses or detections on filtered-out objects, and uses no persistence of an individual detection.
- The velocity-selective memory is used only as a stratification key. The core arms (G, M) are lane-free.

**Closest prior art and the difference.**
- **BEM (arXiv 2604.11714, ICPR 2026):** background memory on a fixed camera penalises the logits of frozen detectors. The proposer's search missed it. It is post-hoc, not learned, and does not apply to a moving camera.
- **LogN (arXiv 2203.17020), NorCal, T-CNN:** test-time or per-video score normalisation.
- **Clutter-map CFAR, CFARnet, trainable CFAR filters for SAR:** the principle.
- **Defensible claim:** first on events, and first to use causal own-logit quantiles with a learned monotone read trained with a cross-recording ranking loss. Anchor it on the moving-camera case (1 Mpx). Do not claim "first memory-referenced score for a detector".

**Expected gain, bounded by the ledger.**
- The bound is the cross-context share of the +2.7 demotion pool. That share is unmeasured.
- Proposer: 30-50% of the share. If the share is 1.0 mAP, that is +0.3 to +0.5 mAP and about twice that in AP50.
- It stays under +1.5 mAP unless the cross-context share is 2 or more. No HOTA gain is expected on DSEC.

**First kill gate (CPU on Slurm, stored detections, no training).**
- **(a) Scope-nested rank oracles:** within frame, within sequence, global. Proposer's kill: global minus within-sequence under +0.8 mAP on 1 Mpx TESPEC and under +0.6 on eTraM. Gain reviewer's build bar: share >= +1.5 mAP, or AP50 pre-stated as the claim metric.
- **(b) Signal check:** per-sequence Spearman correlation between the low-score detection rate (0.001-0.1) and the false-positive rate at confidence >= 0.3. Kill if rho < 0.4 over the 120 test sequences.
- **(c) One-parameter GT-free re-ranker,** fitted leave-sequences-out. Pass needs >= +0.4 mAP on 1 Mpx TESPEC with a paired per-sequence CI excluding 0. Under +0.2 kills.
- **Cost:** three CPU jobs of 1-3 h, plus about 1 GPU-h to re-dump eTraM detections at a 0.001 floor. Full programme if it passes: about 60-90 GPU-h plus the 13 GPU-h seed base.

**Fixable objections and fixes.**

| Objection | Fix |
|---|---|
| The rank oracle counts every second box on a matched object as unmatched (one greedy match per GT), so the +2.7 contains within-frame duplicates a monotone map cannot reorder | Add the within-frame scope to gate (a) |
| "Global minus within-sequence" over-counts what a causal estimator can use on 60 s cuts | Also compute the exact ceiling: best causal additive bias per class x region x time block |
| Gate (b) is confounded by object density | Use a partial correlation given GT count |
| On eTraM a parked car raises its region's q90 and demotes itself (stationary recall is already 0.326) | Stationary recall as a guard metric; anchor the claim on 1 Mpx |
| The pooled ranking loss alone may take the whole gain | Control arm: pooled rank loss with no memory |
| A reviewer calls it test-time normalisation | Baselines that must lose: per-sequence z-scoring, BEM-style prototype re-scoring, IoU-aware head, event-rate FiLM, per-recording temperature |
| The lane arm repeats the comoving nulls | Drop D / P from the claim |
| House style is stretched (statistics of detector outputs, not physics) | State it plainly; no fix |

## 2.3 Rejected mechanisms

| Mechanism | Cell | Novelty | Gain | Fatal objection | Paper or measurement that kills it |
|---|---|---|---|---|---|
| BPM: birth-prior memory | A | Rejected (2) | Rejected (1) | Both halves are published; demoting new claims works against the never-detected pool | Unknown-clutter-rate filters (Mahler 2011, Vo 2013, Kim arXiv 1701.02273); Seq-NMS, CBMOT, IPDA. Tracker promotion -0.01 to 0.00 mAP; learned track-before-detect -3.15 HOTA |
| EFL: ego-field lanes | B | Survives (2) | Rejected (1) | No measured shortcoming; translation direction is a Vicon oracle | No ledger pool. M2E-UAV IMU conditioning +0.006; four bank-vs-single-stack nulls; comoving +0.02 AUC. Novelty thinned by Meng et al. arXiv 2412.19067 and Yang and Ramanan arXiv 2101.03694 |
| CRW: clutter-ridge whitening read | B | Survives (3) | Rejected (2) | No measured shortcoming; gain over a ConvLSTM or local patch model is a guess | No ledger pool. LeDet 88.98 IoU with no transport; hand-built OMS about 80 mIoU; in-house "patch carries the signal" |
| SESR: strong-evidence state restore | C | Rejected (2) | Rejected (1) | Reach equals a box hold; restore acts only where silent | MOTR / MeMOTR / SambaMOTR (arXiv 2410.01806). 23,155 of 37,319 stationary boxes contain events; event-gated hold already at silent recall 0.409 for -1.0 mAP; in-house C2 killed for the same reason |
| LATR: lane-addressed tube read | C | Rejected (2) | Rejected (1) | Repeats a measured null on a 2.9% pool | AEMOT (arXiv 2505.08126), MPPNet, Tracktor. Four comoving nulls; C5 on the dead list; the +0.05 to +0.06 AUC is post hoc and never converted to recall |
| Residual-velocity spectrum readout | D | Survives (2) | Rejected (1) | Proposer's own bound is +0.1 to +0.4 mAP, unresolvable on 1 Mpx | Dalal-Triggs-Schmid 2006 and Park et al. 2013 own the cue. Comoving +0.02 AUC; promotion 0.00; half the stratum may be label error |
| Lane-indexed detection head | D | Survives (2) | Rejected (1) | Crowding is a hypothesis; bound +0.1 to +0.2 mAP | RADDet (arXiv 2105.00363), CrowdDet, set-prediction heads. Overlap-caused switches worth +0.49 HOTA; crowd share unmeasured |

CRW is the least anticipated of the nine on novelty (score 3, no fatal objection). It failed only on the missing measured shortcoming. If cell B is kept alive, CRW is the arm to carry, after the gates in Part 3.

Four rejected mechanisms leave a useful measurement behind:
- **BPM:** the newborn-false-positive oracle and the tenure AUC at matched score belong in the false-positive decomposition.
- **SESR:** its training-free gate tests whether a frozen head decodes a re-inserted state. Run it as a diagnostic for ECPC's read path.
- **LATR:** its gate becomes one stratum line in ECPC's step 0.
- **Lane-indexed head:** steps 1-3 of its gate are part of the never-detected cause split.

---

# Part 3. What to run first

All jobs go to Slurm. Bars are fixed here, before any result is read.

1. **False-positive decomposition and scope-nested rank oracles (decides cell A and CRS).** CPU, 1-3 h per job, on stored detections with `rescore_gate.py`; about 1 GPU-h to re-dump eTraM at a 0.001 floor.
   - Classes: duplicate of a matched object, IoU 0.3-0.5 near miss, wrong class, detection on a filtered-out GT box, persistent background response, transient response of 1-2 windows.
   - Cell A is temporal only if transient plus motion-inconsistent classes hold at least half of the +2.7. Duplicates and near misses dominating makes it a head problem. Filtered-out GT dominating makes it label-bound.
   - Cross-context share (global minus within-sequence): under +0.8 mAP on 1 Mpx TESPEC and under +0.6 on eTraM kills CRS. Build only at >= +1.5 mAP, or with AP50 pre-stated.
   - Causal tenure AUC for false vs true positives at matched score: under 0.60 ends the temporal reading of cell A.
   - Newborn-false-positive oracle: BPM reopens only at >= +1.5 mAP and tenure AUC >= 0.7.
   - CRS gates (b) and (c): partial rho >= 0.4; one-parameter re-ranker >= +0.4 mAP with CI excluding 0, kill under +0.2.

2. **Perfect-tracker split (decides cell C and ECPC step 0).** CPU, stored detections, `hold_oracle.py`.
   - Split +3.09 into hold and moved parts per sequence, without test_day_005/007 and without the top two sequences. Rerun on TESPEC detections.
   - Kill cell C if the moved part outside the two heavy sequences is under +1.5 mAP. The whole moved part is +1.63, so this bar leaves little room.
   - Tuned ByteTrack / OC-SORT re-emission as the GT-free floor.
   - Decompose the event-gated hold's -1.0 mAP into false-from-birth, stale and duplicate boxes.
   - LATR stratum line: found-moved-lost boxes, tube vs fixed box with causal velocity. It becomes an ECPC arm only at >= +0.05 recall at matched false positives, on >= 3% of boxes, with causal velocity keeping half the oracle lift.

3. **Three base seeds on eTraM.** About 13 GPU-h. Submit alongside steps 1-2. Nothing under +1 mAP is readable without it, and it precedes every trained arm.

4. **ECPC step 1 emulation (only if step 2 passes).** 2-3 days of code, CPU-hours. Pass and kill bars as in section 2.1, with the tuned tracker plus fitted release as an added rival.

5. **Never-detected cause split on 1 Mpx (decides cell D).** Half a day of code, under 1 h CPU, labels and stored detections.
   - Split by occlusion or truncation, crowding, track length and label validity.
   - Crowd share >= 30% with odds ratio >= 2; >= 50% of pairs differ by >= 1 px per 50 ms; >= 50% of overlapped misses have a >= 0.1 detection on the other box; pool >= 2% of test boxes (about 6,600). Below that the lane head stays closed.
   - Ceiling with detector-quality boxes at a matched false-positive rate, compared with +1.5 mAP. Under the bar closes the cell.
   - The residual-spectrum gate runs only if >= 2% of test boxes are valid, event-sufficient small pedestrians.
   - Free rival in the same pass: Soft-NMS or NMS at IoU 0.65 (about 30 GPU-minutes).

6. **SESR restore diagnostic (only if step 4 passes).** 2 days of code, 1-2 GPU-h, four inference passes.
   - Pass: stationary recall >= 0.43 (base 0.326) with paired interval above 0; retention >= 0.85 at 3-10 s and >= 0.83 beyond 10 s; mAP >= 36.46; placebo A re-emits under 10% as often.
   - Kill: recall lift under 0.03, or mAP loss >= 0.5, or placebo A emits as often as the true restore.

7. **EVIMO2 geometry check G0 (only if cell B is kept).** CPU, Vicon poses, depth and masks; no events.
   - Share of mover pixel-frames inside the background's isotropic velocity spread but outside its across-line spread: >= 20% to continue; under 10% kills the anisotropic part.
   - Then a trained baseline's error rate inside vs outside that stratum (needs GPU). Without it there is a measured cue but no measured shortcoming.
   - Then CRW gate G2: whitened minus isotropic >= +0.03 AUC with lower bound above 0; whitened minus lab-frame count >= +0.05; full distribution minus one-velocity twin >= +0.02. Convert the AUC to mIoU at a matched false-positive rate before training.

---

# Overall verdict

**No mechanism is justified for a build yet.**

- **ECPC is the strongest candidate, and it is conditional.** It is the only mechanism on a pool that clears +1.5 mAP with realistic boxes, and that pool exists on one dataset with one checkpoint. Cheap fixes have realised +0.33 and +0.43 of +3.09. Both the proposer and the gain reviewer expect under +1.5 mAP. Its novelty reduces to two elements that twins (a) and (b) test, and the velocity lanes will probably tie the centroid twin.
- **CRS is a gate-first item.** Its pool share is unmeasured, its novelty is thin (BEM, LogN, CFAR), and its core does not use the velocity-selective memory.
- **The seven rejections share one pattern.** Wherever the velocity bank is the mechanism (LATR, EFL, the spectrum readout, the lane head), the ledger's comoving nulls or the absence of a measured shortcoming closed it.

Steps 1 and 2 may both fail. The honest reading then is that automotive event detection on the pretrained start has no temporal-mechanism pool of +1.5 mAP. Two routes would remain:
- **Change the claim metric.** Pre-state AP50, recall strata and HOTA, where continuity mechanisms show 3-5 times larger.
- **Change the setting.** Move to moving-observer data, where the shortcoming is unmeasured locally and only EVIMO2 is on disk.

**Items carried from the inputs without verification:**
- TEDNet's false-positive breakdown (263k of 288k wrong-box) comes from a summarised fetch.
- Moving Border Ownership's EVIMO2 numbers come from a notes page, not the PDF.
- The M2E-UAV numbers conflict between lab notes and the arXiv page; the dataset link was not tested.
- The rescoring JSONs were not re-read by the analyst or the gain reviewer; the +3.3 figures are taken from the ledger.
- EVHW was not found by search.
- The prior-art map marks the false-positive-ranking pool as not verified.

**Source files named in the inputs:**
- `/fs/nexus-scratch/tuxunlu/git/event-based-deraining/docs/adaptive_perception/measure/{ETRAM_GATE,ONEMPX,LOCALISATION,MEASUREMENT_GATE}.md`
- `/fs/nexus-scratch/tuxunlu/git/event-based-deraining/docs/adaptive_perception/repr/SHORTLIST.md`
- `/fs/nexus-scratch/tuxunlu/git/event-based-deraining/.claude/worktrees/event-extent-check/docs/adaptive_perception/measure/EVENT_EXTENT.md`
- `/fs/nexus-scratch/tuxunlu/git/event-based-deraining/.claude/worktrees/event-extent-check/docs/adaptive_perception/latency/DESIGN.md`
- `host_runs/measure/{rescore,d5,onempx}/` (JSON only, no write-up)
- Scripts: `adaptive_perception/hosts/rescore_gate.py`, `adaptive_perception/hosts/track_contrast.py`, `etram_hold.py`, `hold_oracle.py`, `first_detection_ledger.py`
# Moving-camera event memory: the problem, the surviving mechanisms, and what to run first

**Answer.** Three of the eleven proposed mechanisms survive both the novelty review and the evidence review: CRW-2, XAM and SES. None is licensed to build yet, because no moving-camera shortcoming has been measured on local data. Nothing was run for this report; every number comes from the framing, proposals, reviews, dataset survey, prior-art map and local ledger.

- **What survives:** CRW-2 targets parallax confusion (H2). XAM and SES share one predicted-background memory and target small sparse targets and the lost background reference (H3, H1).
- **How they combine:** SES and XAM merge into one substrate; CRW-2's read feeds the same per-event head.
- **What to run first:** a CPU-only geometry census on EVIMO2 (on disk), then four training-free feature tests with bars fixed in advance.
- **What I would build first if its gates pass:** CRW-2. The framing puts the chance that its shortcoming (H2) is large enough to carry a method at 0.25-0.3, so the risk that it is not there is 0.70-0.75.
- **Scope:** EV-UAV is dropped as a target. It appears below only as the static-camera reference for LeDet's long-memory number.

---

## Part 1. The moving-camera problem

### 1.1 The premise, stated so it can fail

A pixel-anchored memory fails under ego-motion only when the image moves more than one memory cell within the memory's horizon.

- **Dwell number:** D = image speed x horizon / cell size. Below 1 a pixel memory is effectively scene-anchored; far above 1 it averages unrelated content.
- **DSEC sits below 1.** Motion per 50 ms tick is 0.125 (median) to 0.63 (q95) cells at stride 8, so a cell holds one scene point for about 0.1-0.4 s.
- **The local nulls do not test the premise.** RVT's 1x1 LSTM winning, the camera-switch ceiling of +0.03 HOTA and the track-before-detect loss of -3.15 HOTA are all at D < 1.
- **The untested regime is full resolution with small objects.** A 7 px patch under 100 px/s background flow has a 70 ms dwell; LeDet's 8 s horizon is about 114 dwell times.
- **Under ego-motion the problem is surplus activity.** Only 0.05-0.45% of DSEC boxes are silent, so hold or presence-carry ideas have no target.
- **Strongest counter-evidence:** a plain ConvLSTM at 200 FPS reportedly reaches 81.55-85.12 mIoU on EVIMO2 (Moving Border Ownership, third-party numbers). A 3x3 recurrent kernel at 5 ms ticks can shift state one cell per tick, so fast ticking may already be an implicit transport.

### 1.2 Testbeds

Crowdedness is 1 (empty) to 5 (saturated field).

| Dataset | Task | Camera motion | Ground truth | Best published number | On disk | Crowd. |
|---|---|---|---|---|---|---|
| EVIMO2 | Motion segmentation of independently moving objects | Handheld, indoor, frequent 3D rotation plus translation, 640x480 | Vicon camera and object poses, depth, masks at 60 Hz, flow, two IMUs | 81.55 mIoU zero-shot, 85.12 fine-tuned (Moving Border Ownership, third-party page); no shared leaderboard | Yes: samsung_mono/imo, 21 train and 8 eval sequences | 3 |
| E-MOTION (ECCV 2026) | Scene flow, flow, depth; masks allow motion segmentation | Graded slow / normal / fast translation and rotation, static controls | 200 Hz poses, depth, flow, mover masks | No segmentation or detection result exists | No (2.1 TB; fetch a subset) | 1 |
| M2E-UAV (NeurIPS 2026) | Tiny-UAV detection from a moving UAV, event-level labels | UAV-mounted, 1280x720; flight speeds not stated | Synchronised IMU; boxes at 10 Hz lifted to events; no pose, depth or flow | RVT 0.382 mAP50:95, 0.819 mAP50 (arXiv v2); numbers differ by version | No (21.4 GB, Baidu link untested) | 2 |
| AE-UAV | Air-to-air UAV detection and tracking | UAV-mounted, 1280x720; pursuit, evasion, head-on | B-spline boxes per event; IMU status conflicting | SMamba 36.35 mAP; head-on under 24 | No (not released) | 1 |
| DSEC-MOTS | Motion segmentation plus mask tracking, driving | Car-mounted | Masks; DSEC flow on a subset | Out of the Room 52.86 moving-object IoU | Events yes, labels no (small download, untested) | 2 |
| DSEC-MOD / MOS | Moving-object boxes and masks, driving | Car-mounted | Boxes, masks | No event-only number found | Events yes, labels no | 2 |
| DSEC-Det | Driving detection with track IDs | Car-mounted, 640x480 | Boxes with track IDs; flow on a subset; no poses | LEOD 41.1, RVT 38.4 (two-class protocol) | Yes (events, flow, cache, stored detections) | 5 |
| DSEC-MOT | Driving multi-object tracking | Car-mounted | 502 tracks, 20 Hz | SpikeMOT 52.5 HOTA | Events yes; labels not confirmed | 2 |
| 1 Mpx | Automotive detection | Behind windshield | Automatic boxes at 60 Hz; no ego-motion ground truth | LRDet-B 52.9 mAP (lab notes) | Preprocessed archive only, no raw events; stored detections | 5 |
| EV-IMO (EVIMO1) | Motion segmentation | Handheld DAVIS346, five backgrounds | Vicon poses, depth, masks | Out of the Room 84.89 pIoU; "fast" split 60-68 for every method | No | 4 |
| EED | Moving-object detection | Handheld DAVIS240 | Boxes only | 99.20 detection rate (saturated) | No | 4 |
| Ev-Airborne | Small ground movers from an aircraft | Gimbal-stabilised, 1280x720 | None stated | 90.16 detection rate | No | 1 |
| FEMOT | RGB-event multi-object tracking | Irregular rotation, shaking | No ego-motion ground truth | Event-only 14.3-17.7 HOTA | No | 1 |
| ECD | No object labels; rotation sequences | DAVIS240 with IMU and mocap | IMU, mocap | Not a benchmark | Yes | 3 |
| M3ED | No task labels | Car, legged robot, UAV, 1280x720 | LiDAR depth, odometry poses, IMU | No benchmark | Partial (two car sequences) | 2 |

Recommended order:

1. **EVIMO2.** On disk with full geometry, so it can host every first measurement.
2. **E-MOTION subset.** Graded camera speed gives the cleanest dose-response replication.
3. **M2E-UAV.** The small-target showcase, once downloaded and the RVT baseline is re-established locally.
4. **DSEC family.** Negative control (D < 1) and low-expectation driving arm.

Not recommended: FRED and NeRDD (static or unstated camera), single-object-tracking sets (crowded, need a tracker head), 1 Mpx as a method testbed (no ego-motion ground truth, label-bound), FEMOT (likely label-bound).

EVIMO2 has three limits to keep in view:

- Only 3.75 min has moving objects.
- The eval split is 8 sequences, about 31 s per camera, so sequence-bootstrap intervals will be wide.
- The three cameras see the same scenes and are not independent.

### 1.3 Hard cases named in the literature and the local ledger

| Hard case | Where | Number |
|---|---|---|
| Fast rotation | EVIMO1 "fast" split; EVIMO2 for EMSGC | 60-68 for every method; EMSGC 64.38 |
| Parallax confused with independent motion | EVIMO2 (named by Moving Border Ownership) | Never quantified |
| Two objects moving in similar directions | Variational CMax | Stated failure, no number |
| Movers with few events | EVIMO1 / EVIMO2 | Below about 2,000 events per window, stated failure |
| Distant movers with small motion relative to ego-motion | DSEC-MOTS | Best IoU 52.86 |
| Tiny target in ego clutter | M2E-UAV | mAP50 0.819 against mAP50:95 0.382; boxes average 22.9x11.9 px |
| Head-on approach | AE-UAV | Under 24 mAP |
| Test rate differs from training rate | AE-UAV tracking | 60.05 falls to 41.16 SR |
| Small visible movers in driving | 1 Mpx, RVT-B | 26.8% of boxes, recall 0.732, 36.7% of misses |
| Movers that stop | EVIMO2 | Movers move 35-47% of the time; outside every mechanism below |

### 1.4 Shortcoming hypotheses, ranked

"Prior: real" is the framing's probability that the effect exists. "Prior: large" is the probability that it is large and not already closed by a published remedy.

| Rank | Hypothesis | Prior: real | Prior: large | Decisive measurement |
|---|---|---|---|---|
| 1 | **H1.** Long-horizon value of pixel or patch memory collapses once D exceeds 1 | 0.6 | 0.3 | EVIMO2, CPU: decayed per-event state at six horizons (4 ms to 4 s) in lab, derotated and fully registered frames, scored by background-flow tercile |
| 2 | **H2.** One state and one displacement per location cannot separate movers from parallax | 0.5 | 0.25-0.3 | EVIMO2, CPU: mover-vs-static AUC inside a parallax-confusable stratum, plus that stratum's share of a trained baseline's false positives |
| 3 | **H3.** A sparse small target leaves its pixels before a lab-frame memory integrates it above ego clutter | 0.55 | 0.2-0.25 | M2E-UAV: snap oracle first, then lab / gyro-derotated / comoving count test |
| 4 | **H4.** Under fast rotation the fixed window smears and the fixed tick misregisters the state | 0.5 | 0.15 | EVIMO2 by rotation tercile, trained baseline with warped-input and warped-state oracle arms |
| 5 | **H5.** Automotive false positives and small-object misses are ego-induced clutter | 0.35 | 0.15 | Stored 1 Mpx and DSEC detections: false-positive decomposition binned by an ego proxy |

- H1, H3 and H4 need non-automotive testbeds.
- H5 is the only automotive detection hypothesis.
- Automotive tracking gets no hypothesis: its identity ceilings are measured and small.
- For H3, the framing's prior that memory, not box localisation, limits M2E-UAV is 0.35.
- Every oracle test carries a reduction check: if gyro-derotating the input reaches 80% of the oracle gain, the shortcoming is real but its remedy is published IMU compensation.

### 1.5 What the local evidence says

**For a moving-camera shortcoming**

- **Lab-frame memory degrades with horizon on real rain.** Count-feature AUC is 0.948 / 0.907 / 0.762 at 1 / 5 / 20 ms, while a comoving count holds 0.971. This is rain against a static scene, not scene content under ego-motion.
- **Transport beat its no-transport control on moving-camera driving.** +0.030 [+0.011, +0.051] AUC on the pooled driving pilot, and a tie with the patch on the static rig. That pilot was later discarded from paper claims.
- **Background subtraction is weak under ego-motion.** The event-box instrument has sensitivity +0.014 on moving 1 Mpx against +0.052 to +0.059 on static eTraM, 4x weaker.
- **An open false-positive pool exists on 1 Mpx.** Perfect re-ranking is worth +3.44 (RVT-B) / +3.32 (TESPEC) mAP, about +2.7 of it false-positive demotion. Its composition is unknown.
- **All five velocity nulls tested one thing.** Each accumulated along the object. None tested a memory registered to the background.

**Against**

- **Pixel memory works at D < 1.** RVT's 1x1 per-pixel LSTM is the best from-scratch cell on DSEC (occlusion AP 36.1 against 33.1-33.7 for 3x3 cells).
- **A short patch absorbs motion compensation.** On the rain pilots every motion-compensated arm tied the scan-free control once the 27-point x 16 ms patch was an input (largest difference +0.015, CI includes 0).
- **A velocity bank lost inside a detector.** The 17-velocity track-before-detect cell scored -3.15 HOTA and 48.25 against 49.12 mAP on DSEC (one seed).
- **Comoving accumulation is worth little on automotive objects.** +0.018 to +0.026 AUC with oracle velocity.
- **Camera motion is not behind identity failures on DSEC.** It is the primary cause of 3 of 100 identity switches; the oracle ceiling is +0.03 HOTA.
- **Published gains from moving a memory are small.** +1.0 mAP (ALIVE), +2.0 mAP (SATE), +0.7 NDS (BEVFormer), +0.4 mAP for input alignment (MCFNet).
- **Pretraining dominates on DSEC.** It is worth +4.6 to +5.9 mAP, and seed spread is 1.2 mAP, so effects under about 1.2 mAP cannot be read there.

**Untested, and decisive**

- Nothing has been trained or scored on EVIMO2; only event and mover statistics exist.
- Background flow on EVIMO2 is unmeasured, so whether the set reaches D > 1 is open.
- No detector outcome has ever been binned by ego-motion magnitude, rotation rate or residual object motion.
- No memory-horizon sweep exists on any moving-camera set.

---

## Part 2. Mechanisms

### 2.1 Review outcome

Both reviewers returned a verdict on all eleven mechanisms, so nothing is unverified for lack of a verdict.

| Mechanism | Targets | Novelty score | Evidence score | Product | Outcome |
|---|---|---|---|---|---|
| CRW-2 | H2 | 3 | 2 | 6 | Survives both |
| XAM | H3 (and H1's background reference) | 3 | 2 | 6 | Survives both |
| SES | H1, rotation-dominant far field | 2 | 2 | 4 | Survives both |

The product uses the two reviewers' scores, not the proposers' self-assessments (SES self-assessed 3; the novelty reviewer gave 2). CRW-2 and XAM tie at 6. I rank CRW-2 first because its gates need no oracle registration and no IMU, and everything it needs is on disk; XAM's value gate depends on Vicon pose plus ground-truth depth.

Terms used below: a **lane** is one velocity channel of the EvDerain bank. A **twin** is a matched control that differs from the mechanism in one element. A **gate** is a training-free measurement with a pass bar and a kill bar fixed before the run.

### 2.2 Rank 1: CRW-2, the aperture-corrected clutter-ridge read

**Idea.** Keep the EvDerain lane bank and estimate, from the surround's events, the line segment in velocity space that static points at different depths fill (the parallax ridge). Give the head the share of each event's lane mass that this ridge does not explain, so a depth edge is discounted and motion across the ridge is kept.

**Coordinates and state.** Image plane, lab frame; statistics on 8 px cells; read per event. Nothing new is stored.

- Lane bank S, shape [65, H, W]: 16 directions x 4 log-spaced speeds plus zero, tau = 25 ms.
- Pixel memory M, shape [8, H, W]: 4 time constants x 2 polarities.
- 17 pooled maps at 60x80 for a 640x480 sensor.

**Update and read (single pass).**

```
Bank:      S_j(x, t+dt) = exp(-dt/tau) * S_j(x - v_j*dt, t) + new events
           (ring of 16 count slices, gathered once per lane; no compounding blur)

1 Cell:    p_j = S_j^gamma / sum_j S_j^gamma
           m1 = sum_j p_j v_j ;  C = sum_j p_j v_j v_j^T - m1 m1^T
           n_c = eigenvector of C's small eigenvalue ;  c_c = n_c . m1
           w_c = event count / (lambda_min + eps)

2 Surround mean, annulus G of 6-40 px (second ring to 80 px):
           A_s = G*(w n n^T) ;  h_s = G*(w c n) ;  mu_s = A_s^-1 h_s

3 Spread from normal residuals only:
           r_c = c_c - n_c . mu_s
           E[r_c^2] = n_c^T Sigma_par n_c + sigma0^2
           (weighted least squares, 3x3 solve per cell, projected to PSD)

4 Explained mass at the event's pixel:
           d_j^2 = (v_j - mu_s)^T (Sigma_par + sigma0^2 I)^-1 (v_j - mu_s)
           E = sum_j p_j exp(-d_j^2 / 2) ;  U = 1 - E
           E_max = same with max over the centre's own bar

5 Relative-lane histogram q in R^12 (along-ridge, across-ridge, whitened)

6 Head:    [q, E, E_max, anisotropy and trace of Sigma_par, log n, log G*n,
            conditioning of A_s, gyro flag, M] -> mover logit
```

About 30 inputs and 16 K weights, plus two learned scalars (sigma0, gamma). The bank, pooling, intersection of constraints and whitening are hand-structured.

**Ego-motion.** Not estimated. The surround mean absorbs locally uniform flow (rotation, fronto-parallel translation); the surround spread absorbs depth parallax. A gyro is optional, used only to steer lanes and for a negative-depth feature. Failure modes:

- **Surround on a large mover:** the mean is biased toward the mover.
- **Sparse or single-orientation surround:** the read reverts to absolute lanes.
- **Flat scene or pure rotation:** it equals its isotropic twin.
- **Mover along the epipolar direction:** explained by construction, so missed.

**Why it addresses H2.** A static point at any depth moves at mu + s*e for some s. A density contrast or isotropic speed contrast therefore fires on every depth edge. Measuring offset in units of the surround's own spread discounts displacement along the ridge and keeps displacement across it. The read uses the whole lane distribution, so pixels where mover and background coexist keep both.

**Closest prior art and the exact difference.**

- **Lutwak, Rokers, Simoncelli (arXiv 2505.06686):** the constraint segment for human perception with known self-motion. CRW-2 estimates the segment from the surround's events with no self-motion, depth range or calibration.
- **Rieger and Lawton 1985; Hildreth 1992:** the ego-motion-free local axis from differential motion. CRW-2 fits a covariance, not only an axis.
- **Royden and Holloway 2014; Layton and Fajen 2016; OMS:** compare the centre with the surround's mean or density. None normalises by the surround's covariance.
- **What remains claimed:** spread fitted from normal-flow residuals only (the aperture fix), and explained mass over a multi-hypothesis lane distribution in a causal event memory.
- **Search result:** no hit over two rounds and about 19 queries for surround-covariance whitening of a velocity distribution in vision, events or neuroscience models.

**Testbed and expected gain.** EVIMO2 samsung_mono/imo first; E-MOTION translation subset as replication.

- Expected +1 to +2.5 mIoU over a matched time-surface ConvLSTM, more inside the confusable stratum.
- The model is about 1,000 times smaller than the 16.8 M-parameter baseline.
- Proposer's chance that both the isotropic twin and the one-velocity twin lose: 0.25-0.3.

**First kill gates.** All CPU on Slurm. The instrument is 3-4 days of code and a few CPU-hours.

| Gate | Pass | Kill |
|---|---|---|
| G0 geometry census | At least 20% of mover event mass is inside 2 sigma of the surround's isotropic spread but outside 2 sigma across the ridge; parallax-offset static events are at least 10% of static events | Under 10% and 5% |
| Baseline error share (time surface into a small ConvLSTM, 3 seeds) | Confusable stratum holds at least 25% of false-positive events at 3x the rate elsewhere | The 27-point patch readout already reaches AUC 0.95 in the stratum |
| Aperture audit | Principal axis of Sigma_par within 20 degrees of the ground-truth epipolar direction in at least 70% of cells, and at least 20 percentage points better than the raw-moment estimator | A miss: the spread measures edge orientation |
| G2 event instrument | Whitened minus isotropic at least +0.03 AUC with lower bound above 0; minus lab-frame count at least +0.05; full lanes minus one-velocity twin at least +0.02 | Any bar missed |

Training follows only after the gates: 6 arms x 3 seeds, about 40-70 GPU-hours, plus baselines at 20-30 GPU-hours.

**Twins.**

- Isotropic twin (Sigma_par replaced by sigma^2 I): isolates the parallax discount.
- Raw-moment twin: isolates the aperture correction.
- One-velocity twin (per-event normal flow through the same read): isolates the bank.
- Absolute-lane read and density centre-surround.
- Gyro-derotated input into the absolute-lane read: the reduction check.
- Controls: time-surface ConvLSTM and the patch readout.

**Fixable objections and fixes.**

| Objection | Fix |
|---|---|
| G0 overstates the pool: it bins by full flow, but a single-orientation mover edge gives a constraint line that usually crosses the ridge | Recompute the G0 share with the mover's flow projected on its edge normal, and put the bar on that number |
| Lane resolution: the bank is tuned for px/ms rain; EVIMO2 is 0.025-0.22 px/ms, and at 25 ms the speed step is about 40 px/s, the size of the parallax spread | State the lane set and window for this range (expect 50-100 ms); add a noise-floor check to the aperture audit |
| Self-masking: 72-84% of events are on objects, so the annulus will often contain the mover | Report the audit and G2 by mover size; add an annulus-on-mover stratum |
| Sigma_par is a 3-number fit from at most about 75 cells | Report its sampling error in the audit |
| A ConvLSTM with a 40 px field may already compute this contrast | Add the AUC 0.95 kill bar for that baseline, not only for the patch |
| The bank may not be the mechanism | Run the one-velocity twin first |
| Missing ancestors | Cite Rieger-Lawton and Hildreth and add an axis-only twin; cite Narayana 2013 and Bideau 2016; present the whitening as a transfer from airborne-radar adaptive processing |
| EVIMO2 cannot resolve +1 mIoU on 8 eval sequences | Replicate on a second benchmark (E-MOTION subset) |

### 2.3 Rank 2: XAM, expected-arrival memory with anti-events

**Idea.** A background-registered edge memory, clocked by camera travel, predicts where and with which polarity static-scene events must arrive. Each real event is tagged confirmed or novel, and each predicted event that fails to arrive within about 1.5 px of travel is emitted as an anti-event, a new input where the sensor was silent.

**Coordinates.** A registered canvas of about 1.25x the field of view, re-anchored by integer shifts so content is never resampled:

```
xi = phi_t(x) = proj(R_ref^T R(t) unproj(x)) + s(xi_c)
```

**State.**

- G(xi), shape [2, H', W']: signed edge strength in events per px of travel.
- kappa(xi), shape [H', W']: running confirm rate of that cell's predictions.
- s, shape [2, H'/32, W'/32]: slip velocity for translation, used only when no depth is given.
- E0_p, E1_p, each [2, H, W]: expectation charge from the current and previous px of travel.
- Traces of confirmed, novel and anti-event mass at two decay constants, [3, 2, H, W].

**Update per 2 ms tick.**

```
1 Travel:   d_t(x) = phi_t(x) - phi_{t-dt}(x)
2 Predict:  lambda = G(phi_t(x)) . d_t(x)
            E0_+(x) += kappa*max(lambda, 0) ;  E0_-(x) += kappa*max(-lambda, 0)
3 Match, per event (x, t, p):
            m = min(1, max over 3x3 of E0_p(y) + E1_p(y)) ; subtract m at the argmax
            confirmed c = m ;  novel n = 1 - m
4 Anti-events: when a pixel's travel crosses 1 px, charge left in E1_p(x) is emitted
            as an anti-event (x, t, p, weight) ; then E1 <- E0, E0 <- 0
5 Write:    G(xi) += eta*(observed - predicted)*d / (|d|^2 + eps)
            (confirmed events and anti-events only; novel events at a small rate eta0)
            kappa <- kappa + eta_k*(match rate - kappa)
6 Slip:     delta_s = (sum G G^T)^-1 sum G*r   (one Lucas-Kanade step per coarse cell)
7 Read:     [c, n, 27-point patch sums of the three traces at 2 timescales, kappa, |d|,
             existing EvDerain pixel-memory and lane features] -> one MLP
```

Learned: the head (about 40-60 K parameters) and about 10 scalars.

**Ego-motion.** Rotation from the gyro. For translation, the gate uses Vicon pose plus ground-truth depth as an oracle; the deployable form estimates the coarse slip field from the memory's own residual. If registration fails beyond the match radius, kappa goes to 0, no anti-events are emitted, and the model falls back to its lab-frame twin. It is not applicable without an IMU (for example 1 Mpx).

**Why it addresses the shortcoming.** A lab-frame or patch memory can only react to events that arrive. A registered edge of strength S must fire S events per px of travel, so the expected count behind a target keeps growing while the camera moves, and absence becomes a test. The deficit signal rises with clutter density, exactly where the target's own-event contrast falls.

**Closest prior art and the exact difference.**

- **Kim et al. 2014; Reinbacher et al. 2017:** the same predicted field (rate = G.v; events per unit camera path). They use the residual to track pose and refresh the map; neither represents a missing event.
- **Event Probability Mask (Baldwin et al., CVPR 2020):** predicts where an event should occur under rotation in a static scene, for noise labelling.
- **Mitrokhin 2018; Vasco 2017; Falanga 2020:** keep the surplus only.
- **Cross-sensor precedent:** LiDAR free-space violation and video-SAR shadow use the same negative-evidence logic.
- **What remains claimed:** the deficit channel on events, with polarity charge matching, a travel-clocked deadline, and anti-events as inputs to a per-event head in one pass.
- **Search result:** no event paper found that emits or scores predicted-but-absent events as mover evidence (about 5 reviewer queries plus the proposer's 26).

**Testbed and expected gain.** EVIMO2 first, split by background-flow tercile and by mover events per window; M2E-UAV when downloaded.

- Expected +1 to +3 mIoU overall on EVIMO2, concentrated in few-event movers.
- Expected +0.03 to +0.05 per-event AUC over lab-frame memory plus patch in the top flow tercile.
- At most +0.03 to +0.05 mAP50:95 on M2E-UAV; the cue gives nothing over sky.
- Proposer's probability that the gate passes: about 0.3.

**First kill gates.** CPU on Slurm, EVIMO2 with oracle registration, about 40 CPU-hours (estimate).

| Gate | Pass | Kill |
|---|---|---|
| G-A0 explained fraction | At least 0.60 of static-background events confirmed, with anti-event rate on static background at most 0.25 per predicted event | Under 0.40 |
| G-A1 testable share | At least 25% of mover-mask 5x5 blocks (50 ms) have expected background count of 3 or more | Under 10% |
| G-A2 value | Anti-event z-score alone reaches block AUC 0.70; adding anti-events to (lab count + patch + novel) gives at least +0.03 AUC overall with lower bound above 0, and +0.05 in the bottom quartile of mover events | Increment under +0.01, or anti-event rate inside mover masks under 1.5x the static rate |

Training follows only after a pass: 5 arms x 3 seeds, roughly 90-150 GPU-hours (estimate).

**Twins.**

- T1 surplus-only (anti-events zeroed): the published compensate-and-residual line.
- T2 fixed 5 ms deadline in place of the travel clock.
- T3 lab-frame twin (kappa forced to 0).
- T4 unsigned count deficit with no matching: the published-logic control, which must lose.
- T5 gyro-derotated input into the lab-frame model: the reduction check.

**Fixable objections and fixes.**

| Objection | Fix |
|---|---|
| The gate is oracle-registered; a 32 px slip grid cannot register a tabletop with depth edges to 1.5 px. This is the objection that closed EFL | Add a gyro + slip arm to G-A2 as a pass condition with a retained-fraction bar |
| Static depth edges delete predicted events under translation | Do not z-buffer the oracle prediction; report anti-event rate at static depth edges separately |
| Events per px of travel is not speed-invariant on real sensors (refractory runs, 1-3 ms stragglers, readout bursts) | Report G-A0 per flow tercile and put the bar on the top tercile, not the middle one |
| A 40 px receptive field at 5 ms ticks may already see a silent blob in streaming texture | Add a ConvLSTM-on-registered-input control |
| The cue's natural case (near-zero image motion over streaming texture) is rare on EVIMO2 | G-A1 decides whether a pool exists on disk |
| The local DSEC audit found occluders replace events instead of deleting them | G-A2's 1.5x kill line tests exactly this |
| The match step has many hand-set parts | Report twin T4 to show the matching earns its place |
| Credits | Kim 2014, Reinbacher 2017, Event Probability Mask, LiDAR and video-SAR precedents, Jordan and Keller 2020 |

### 2.4 Rank 3: SES, the swept-exposure scene sphere

**Idea.** Store the scene's log-intensity gradient on a gyro-indexed sphere, estimated by regressing signed events on the known sweep velocity with a closed-form exposure normaliser. Each new event is then scored as explained by the static scene, unexplained, or missing where it was predicted.

**Coordinates.** Per-event indexing on a local chart of the sphere, pyramid levels of 1, 2, 4 and 8 px; the state is never resampled.

```
Bearing:        b_i = R(t_i) K^-1 x_i        (R from integrated gyro)
Sweep velocity: v_i = J_c (omega(t_i) x b_i) (depth-free; J_c is the 2x3 chart Jacobian)
```

**State and update (K = 3 learned time constants per level).**

```
Write, per event, O(1):
    s_k(c_i) <- decay*s_k(c_i) + w_i p_i v_i
    n_k(c_i) <- decay*n_k(c_i) + w_i
    (w_i = explained weight, stop-gradient, so movers do not write the scene)

Global, per gyro sample:
    Omega_k <- exp(-dt/tau_k)*Omega_k + omega omega^T dt

Exposure, closed form:
    A_k(c) = J_c [b]x (Omega_k - entry correction) [b]x^T J_c^T + lambda*I

Scene estimate:
    G_k(c) = A_k(c)^-1 s_k(c)     (least-squares solution of dn/dt = G.v)

Read, 7x7 patch per level, axes aligned to the sweep:
    predicted signed rate   r = G.v
    explained score         a = p*r / (|r| + r0)
    leverage                h = v^T A^-1 v   ("swept and silent" vs "never looked")
    deficit per cell        z = (mu - n_recent) / sqrt(mu + 1)
```

Memory is about 110 MB at 1280x720 plus one third for the pyramid. Learned: tau_k, lambda, r0 and one readout MLP of 40-60 K parameters.

**Ego-motion.** A 3-axis gyro with camera-IMU calibration; translation is not estimated. An event-only form tracks rotation against the memory itself (published SLAM machinery, not claimed). Under a registration error of d px, level l is unaffected until d reaches 2^l px. In the worst case the model behaves like derotated short-horizon counts, which is published IMU compensation.

**Scope limit.** SES is valid only where rotation dominates and the scene is far. EVIMO2 has fx of about 520 px and objects at 0.7-1.6 m, so 0.3 m/s of hand motion leaves roughly 100-220 px/s after derotation. SES does not address H2.

**Why it addresses H1.** A registered memory of event counts is not a scene property: the count depends on how fast and in which direction a bearing was swept. The gradient is the scene property. With it the memory predicts, for the current sweep, whether a static scene should fire here and with which polarity.

**Closest prior art and the exact difference.**

- **Kim et al. 2014:** the same generative model and gradient quantity. The exposure matrix A is the information matrix of Kim's per-pixel filter, so the normaliser is a batch reformulation with a global shortcut, not a new estimator.
- **Reinbacher et al. 2017:** scalar path-length normalisation, polarity dropped. SES adds polarity and sweep direction (a 2x2 exposure).
- **EventRadar (arXiv 2606.11285):** bearing-indexed clutter memory with counts and a persistence ratio; hand-built, no polarity, no predicted-event model.
- **Event Probability Mask:** per-pixel event occurrence from gradient times IMU rotation.
- **What remains claimed:** (a) one global gyro second-moment matrix giving every cell's directional exposure and the swept-and-silent distinction; (b) a polarity-aware explained score from an event-estimated gradient used for mover detection; (c) the learned single-pass per-event read.

**Testbed and expected gain.** Physics check on ECD rotation sequences (on disk); value check on EVIMO2 inside the H1 pass; showcase on M2E-UAV.

- Expected +3 to +8 per-event IoU over a pixel-frame gated patch memory on rotation-dominant M2E-UAV strata.
- At most +2 to +3 mIoU on EVIMO2, which is translation-heavy.
- Proposer's probabilities: physics gate about 0.5, value gate about 0.25.

**First kill gates.**

| Gate | Pass | Kill | Cost |
|---|---|---|---|
| G1 physics (ECD rotation, gyro only) | Among events with leverage at least 0.5 at the 1 px level, predicted polarity sign matches in at least 75% overall and 70% in the top angular-speed tercile | Under 65% (chance is 50%) | About 1 day of code, CPU-minutes |
| G2 value (EVIMO2 eval, oracle registration) | Readout on [a, h, abs(G), n] minus the same readout on registered unsigned counts at least +0.03 AUC in the top flow tercile with lower bound above 0; at least +0.05 over the lab-frame patch | Gain over registered counts under +0.01 | About 2 days of code on top of the H1 pass, CPU-hours |
| G3 deployability | Gyro-only arm reaches at least 50% of the oracle gain where derotated residual flow is under 30 px/s | If that stratum is under 10% of mover event mass, SES waits for M2E-UAV | Same pass |

G1 is the cheapest decisive gate in the whole set: one day, on disk, no oracle.

**Twins.**

- T1 same sphere with unsigned decayed counts: the published-compensation control and the headline baseline.
- T2 scalar path-length normalisation (Reinbacher).
- T3 SES without leverage and deficit features.
- T4 SES in the pixel frame.
- T5 lab-frame patch.
- T6 patch on gyro-derotated input: the reduction check.

**Fixable objections and fixes.**

| Objection | Fix |
|---|---|
| Where SES is valid, a gyro-derotated count memory is already fully registered, so the whole gain can go to T1 | Score the claim only as SES minus T1 and SES minus T2, at 3 seeds, with T1 fixed in advance as the headline baseline |
| G2 does not test the closed form: under oracle pose + depth registration the sweep velocity is no longer omega x b | Restrict G2 to the gyro-only, under-30-px/s stratum, or state that G2 tests gradient against count only |
| Oracle registration in the value gate | Make G3's gyro-only arm a pass condition, not a report |
| G1 on a DAVIS240 does not transfer to HD sensors | Repeat G1 on rotation-dominant background segments of EVIMO2 samsung_mono |
| The deficit read duplicates XAM's anti-event | Merge into one substrate (section 2.5) |
| Real counts are overdispersed; re-entry bookkeeping for the exposure is unspecified | Specify both before G2 |
| The exposure shortcut may not matter | Add a Kim-filter twin |
| M2E-UAV event labels are lifted from 10 Hz boxes | Report box metrics too and audit a sample |

### 2.5 How the survivors combine into one model

Both reviewers ask for SES and XAM to be one mechanism: they share the background layer, and the deficit is claimed once.

- **One substrate.** A registered signed-gradient map with a travel or exposure normaliser. SES is the rotation-only estimator inside XAM, with the closed-form global exposure where rotation dominates.
- **Two reads.** The explained/novel tag with leverage (from SES), and the anti-event deficit (from XAM).
- **One shared gate.** XAM's G-A0 and SES's G1 run as a single measurement, and one map formulation is kept.

CRW-2 joins at the head. This is my synthesis, not a reviewer statement. XAM's readout already takes the EvDerain pixel-memory and lane features, and CRW-2 is a normalising read on that same lane bank, so its unexplained mass U and ridge features enter the same single-pass MLP. The regimes are complementary:

| Component | Needs | Covers |
|---|---|---|
| CRW-2 | Depth variation and translation; no IMU | Parallax-confusable static structure (H2) |
| SES estimator | Gyro; rotation-dominant far field | Background reference under rotation (H1) |
| XAM deficit read | Gyro plus slip or depth | Few-event targets over textured background (H3) |

Pieces of rejected mechanisms survive only as arms or features:

- **IWT:** arm (f) of the H1 feature test, written in the fully registered frame, with its random-gate and feature-only twins.
- **ERC:** a cone-versus-bank twin on the same residual events.
- **POC / OCM:** the geometry-only conflict share, recorded once in the census; the "consistent order demotes a static depth edge" feature in XAM's read if XAM survives.
- **PRL:** its R0/R1 tests as an arm of the H2 pass, with 40 px/s noise added.
- **PRC:** the temporal spread of CRW-2's whitened coordinate as one extra feature, only if CRW-2 passes.
- **LHM:** the no-interpolation hop as an implementation detail of a bilinear-warp twin.

### 2.6 Rejected mechanisms

| Mechanism | Novelty (score) | Evidence (score) | Fatal objection | Paper or measurement that kills it |
|---|---|---|---|---|
| **BTN** baton memory | Survives (3) | Rejected (2) | The baton follows normal flow and slides along the edge: about 70 px/s at 100 px/s flow and a 45 degree edge, so it is 3 px off the ground-truth track after about 40 ms, shorter than the 70 ms patch dwell; its own gate G-B0 is predicted to fail. A chain rides its own edge, so its age, path and hop fields do not separate movers | Reviewer arithmetic, not a measurement; in-house nulls: advected state and drop-chain teacher tied the controls once the patch was in; comoving accumulation +0.02 AUC, five nulls |
| **PRL** parallax-ratio ledger | Rejected (2) | Rejected (2) | The core test is published for the same purpose; it has no carrier once BTN fails; normal-speed noise of about 40 px/s against flows of 25-220 px/s | Irani and Anandan 1996/1998; Kundu et al. IROS 2009; Yuan et al. 2007; Lourakis et al. ICCV 1998 |
| **LHM** lock-and-hop | Rejected (2) | Rejected (1) | Every element is published. The lock has 5-7 events per 12x12 px window per 5 ms tick to choose among 25 shifts. The map is rewritten every tick, so registration error does integrate | STMN MatchTrans (ECCV 2018); ABMOF (BMVC 2018); Quantized Warping; plain ConvLSTM at 81.55-85.12 mIoU; track-before-detect -3.15 HOTA |
| **POC** parallax order vs ownership | Rejected (2) | Rejected (1) | The same test as a published one. A lead vehicle sits near the focus of expansion where the hidden background also has near-zero flow. Pool about 10% of mover events on EVIMO2 | Ogale, Fermuller, Aloimonos, TPAMI 2005 (Class 2); DSEC occlusion audit (occluders replace events); DSEC-MOTS ablation +0.46 / +0.84 IoU |
| **PRC** parallax-ratio constancy | Rejected (2) | Rejected (1) | Same published core as PRL. The stored coordinate is not invariant in practice: the 6-40 px annulus turns over in about 0.3 s at 100+ px/s. It stacks three unproven layers | Irani and Anandan 1996/1998; reviewer arithmetic on surround turnover |
| **ERC** explain-gated cone | Rejected (2) | Rejected (1) | Both halves are published. A 23x12 px target fills 6.7% of a 64 px cell, so coarse levels stay clutter-dominated unless the explained fraction exceeds about 0.95. It cannot be tested on disk | Mitrokhin 2018; Falanga 2020; EventRadar; HMNet; comoving ceiling +0.02 AUC |
| **OCM** order-conflict memory | Rejected (2) | Rejected (1) | The same published test as POC. Its own gate (i) needs 30% of mover boundaries in the conflict class; tabletop movers are the near object, and the sibling estimate of about 10% is its kill line | Ogale et al. 2005; POC's 10% estimate |
| **IWT** innovation-written trace | Rejected (2) | Rejected (2) | The chain (compensate, keep the residual, integrate) is published. On EVIMO2 near movers sweep bearing cells at 100-220 px/s, so the gate cannot decide the claim. Horizon gain is 1/(1-q): 2.5x at q = 0.6 | Mitrokhin 2018; Falanga 2020; EventRadar (same coordinates); Reinbacher 2017; surprise-gated writes (Cambrian-S) |

**Does any rejected mechanism fail only for a missing measurement?** No.

- **BTN is the closest case.** It is the only rejected mechanism with no fatal novelty objection, and its evidence rejection rests on unrun arithmetic. Its chain-survival gate G-B0 (3-4 days of code, under 50 CPU-hours) would settle the aperture objection. The second objection, that a chain's own frame carries no mover information, is structural and a measurement would not remove it.
- **IWT and ERC** cannot be decided on disk data, but both are also rejected on novelty.
- **POC and OCM** have a free geometry-only measurement in the census, but both are rejected on novelty by Ogale et al. 2005.

---

## Part 3. What to run first

All bars are fixed before any run. All runs go to Slurm. Steps 1-5 use only data on disk.

| # | Measurement | Decides | Bars | Data | Cost |
|---|---|---|---|---|---|
| 1 | **EVIMO2 geometry census.** Background flow from Vicon pose and depth, split into rotation and translation, plus mover residual flow. No model | Whether EVIMO2 can test H1 and H4; CRW-2 G0; SES's far-field share; the POC/OCM conflict share (recorded once) | Kill H1 on this set if under 20% of mover event mass has background displacement above 7 px in 100 ms. Kill H4 if under 10% of frames exceed one stride-8 cell of rotation per tick. CRW-2 G0: 20% and 10% pass, 10% and 5% kill, on normal-projected flow. Conflict share under 10% closes POC and OCM for EVIMO2 | On disk | CPU; part of CRW-2's 3-4 days of instrument code, a few CPU-hours |
| 2 | **SES G1 physics check.** Predicted polarity sign on ECD rotation sequences, repeated on rotation-dominant EVIMO2 background segments | Whether the event generation model holds on real sensors | Pass 75% overall and 70% in the top angular-speed tercile; kill under 65% | On disk | About 1 day of code, CPU-minutes |
| 3 | **H1 feature test.** Decayed per-event state at 4, 16, 64, 250, 1000, 4000 ms in lab, rotation-only and fully registered frames, with the 27-point x 16 ms patch as control. Added arms: SES G2/G3, the gated-write arm (f), XAM G-A0 | H1; the pool for SES and XAM | Shortcoming: best lab-frame horizon in the top flow tercile at most 1/4 of the bottom tercile's, and long-minus-short gain there under +0.01 AUC. Pool: registered oracle minus lab memory plus patch at least +0.05 AUC in the top tercile, lower bound above 0. Kill: horizon ratio under 2 or oracle gain under +0.02. Reduction: derotation reaching 80% of the oracle gain closes the mechanism | On disk | CPU-hours; about 2 days of code for the SES arms, about 20 CPU-hours for arm (f) |
| 4 | **H2 strata test** in the same pass, plus CRW-2's aperture audit and G2, plus one trained baseline (time surface into a small ConvLSTM, 3 seeds) | H2; CRW-2 | Speed contrast minus lab-frame count at least +0.05 AUC, minus a one-velocity twin at least +0.02. Rigid-residual oracle minus speed contrast at least +0.05 inside the confusable stratum. The stratum holds at least 25% of the baseline's false positives at 3x the rate elsewhere. Kill: patch control at AUC 0.95 in the stratum, or the stratum under 10% of errors | On disk | CPU-hours for features; baseline 20-30 GPU-hours |
| 5 | **XAM G-A1 and G-A2**, with the gyro + slip arm as a pass condition | Whether a deficit pool exists on disk | G-A1 pass 25%, kill 10%. G-A2 pass +0.03 AUC overall and +0.05 in the bottom quartile of mover events; kill under +0.01 or anti-event rate inside masks under 1.5x static | On disk | About 40 CPU-hours (estimate) |
| 6 | **H5 false-positive decomposition** on stored detections (fp_decomp.py has smoke output only). Can run in parallel with steps 1-5 | Whether automotive detection is a target at all | Demoting background-structure false positives in the top ego tercile at least +1.5 mAP on 1 Mpx and +1.2 on DSEC; those false positives at least 2x more frequent in the top tercile; small-object recall at least 0.05 lower there. Any miss closes automotive detection | On disk | CPU, no training |
| 7 | **H4 trained test**, only if step 1 passes | H4 | Top rotation tercile at least 8 mIoU below the bottom; a warped state adds at least +3 mIoU beyond a derotated input | On disk | GPU; cost not estimated in the inputs |
| 8 | **H3 on M2E-UAV.** Snap oracle, then the lab / gyro-derotated / comoving count test | H3; the showcase for SES and XAM | Dead if box snapping recovers over 70% of the mAP50:95 gap and missed-target insertion is under +3 points. Otherwise comoving oracle minus (best lab horizon + patch) at least +0.05 AUC, lower bound above 0 | Not on disk: 21.4 GB, Baidu link untested; the RVT baseline must be re-established locally | Download plus CPU |
| 9 | **Learned confirmation**, only after a pass | Whether the feature-level gap survives training | An oracle-registered state adds at least +5 per-event IoU in the top flow tercile (H1). Convert every surviving AUC gap to mIoU at a matched false-positive rate first | On disk | CRW-2: 40-70 GPU-hours. XAM: 90-150 GPU-hours (estimate) |

If steps 1-6 come back flat, the moving-camera direction has no measured shortcoming on the data on disk. The next move is then acquiring M2E-UAV or an E-MOTION subset, not designing.

---

## Verdict

**No mechanism is ready to build.** Every survivor is conditional on a measurement that has not been run, and the supporting evidence is physics plus rain pilots, not moving-camera scene content.

**The expected gains are small on the data on disk.** Each survivor's own estimate is +1 to +3 mIoU on EVIMO2, against a plain ConvLSTM already at 81.55-85.12 mIoU and an eval split of 8 sequences that cannot resolve +1 mIoU. A second benchmark is needed for any of them to become a paper.

**The novelty left is narrow.** After the reviewers' credits:

- CRW-2 claims a normal-residual covariance fit and a lane-distribution read.
- XAM claims the event-native deficit channel.
- SES claims an exposure shortcut and a learned read on top of Kim et al. 2014.

**Build first, if its gates pass: CRW-2.**

- Its four gates are all on disk and need no oracle registration and no IMU.
- It ties for the highest novelty x gain product (6).
- It is the idea rejected last round only for the measurement that step 4 now supplies.
- If XAM's G-A1 and G-A2 also pass, XAM with the SES estimator goes into the same head as the second build.

**Probability-weighted risk that the shortcoming is not there.**

| Quantity | Probability | Source |
|---|---|---|
| H2 errors do not concentrate in the parallax stratum at all | 0.5 | Framing prior |
| H2 pool too small to carry a method (under 5 mIoU over a retrained ConvLSTM) | 0.70-0.75 | Framing prior |
| CRW-2 fails against its isotropic or one-velocity twin on real data | 0.70-0.75 | Proposer's estimate |
| XAM gate does not pass | About 0.7 | Proposer's estimate |
| SES value gate does not pass | About 0.75 | Proposer's estimate |

Treating H1 and H2 as independent, the chance that neither is large on EVIMO2 is about 0.5 (0.7 x 0.70-0.75). That is my arithmetic, and the two share one small dataset, so the true figure is probably higher.

**Where the upside is.** The largest headroom is on M2E-UAV (0.38-0.55 mAP50:95). That set is not on disk, its numbers differ between versions, and the framing's prior that memory rather than localisation limits it is 0.35. Getting that download working is worth starting in parallel with step 1.

**Relevant paths**

- EVIMO2: /fs/nexus-projects/DVS_Encodings/EVIMO2/samsung_mono/imo
- EVIMO2 per-event cache: /fs/nexus-projects/DVS_Encodings/adaptive_perception/real/cache/evimo2
- EVIMO2 audit: /fs/nexus-projects/DVS_Encodings/adaptive_perception/real/other_audit/evimo2_summary.json
- ECD: /fs/nexus-projects/DVS_Encodings/ECD/h5
- Stored 1 Mpx detections: /fs/nexus-projects/DVS_Encodings/adaptive_perception/real/host_runs/onempx_rvtb and onempx_tespec
- Stored DSEC detections: /fs/nexus-projects/DVS_Encodings/adaptive_perception/real/host_runs/rvt_*_s0
- False-positive decomposition script: /fs/nexus-scratch/tuxunlu/git/event-based-deraining/.claude/worktrees/event-extent-check/adaptive_perception/hosts/fp_decomp.py
- Prior round: /fs/nexus-scratch/tuxunlu/git/event-based-deraining/.claude/worktrees/event-extent-check/docs/adaptive_perception/mechanisms2/NOVELTY_GAIN.md
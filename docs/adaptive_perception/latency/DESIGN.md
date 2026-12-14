# Design report: a 5 ms event detector at a fraction of the sliding window's cost

**Short answer.** Of the nine mechanisms proposed, two survive review: **ATCE**, then **TTC**. Ranked by novelty × expected gain × feasibility, ATCE scores 3 × 3 × 4 = 36 and TTC scores 2 × 2 × 2 = 8. Both are compute methods. Feeding a full 50 ms window every 5 ms (the sliding window) already removes the thin-window collapse: at r = 10 it loses 0.00 mAP with no memory and 0.44 with lru@zoh (TEST_ALL 2.1). So neither mechanism can beat the sliding window on accuracy. Each has to match it at about 17–40% of its MACs. Nothing is built until the two owed baselines have run and passed the gate in Section 2. The first paid step is ATCE's stage 0. It needs no training, about 1–2 GPU-h and one CPU Slurm job. It decides whether a 20 Hz anchor leaves enough staleness loss for transport to fix.

---

## 1. The target

RVT-B is trained on 50 ms windows. When it is fed 5 ms windows (r = 10), detection collapses:

| Arm at r = 10 | mAP change |
|---|---|
| No memory | −26.5 |
| Base LSTM | −27.9 |
| Memories trained from scratch | −23 to −28 |
| lru@zoh on thin windows | −35.9 |
| 1 Mpx-pretrained LSTM (best arm) | −18.9 |

- **Faint objects:** faint-bin AP falls from 35–44 to 0.6–9.6.
- **Tracking:** HOTA falls from 63 to 32. For the pretrained memory it falls from 66.1 to 46.8, with faint AP going from 43.9 to 9.6.
- **Cause:** the input, not the memory. The difference in differences between the no-memory and LSTM arms is −1.5 [−5.6, +1.1] (MEASUREMENT_GATE.md job 2).
- **Published versions of the failure:** RVT on 1 Mpx goes from 47.40 to 18.15 at 200 Hz. Zubic's S5, with no retraining, goes from 47.80 to 39.70 (−8.1).
- **The sliding window has no such loss.** Fed a full 50 ms window every 5 ms, it loses 0.00 (no memory) and 0.44 (lru@zoh).

Its cost is the bar. It runs one full RVT-B pass per 5 ms step: about 15.8 GMAC at 384×640 on 1 Mpx (3.2 TMAC/s), or about 5.1 GMAC at 320×256 on DSEC. That is 10 passes per 50 ms.

**What success means:** at a 5 ms output rate, and against the sliding window,
- mAP within 1–2,
- faint AP within 3,
- T10b HOTA within 1.5,
- at ≤ 25–30% of its MACs,
- with wall-clock time and peak latency reported next to MACs,
- and above the accuracy-versus-compute curve of the simple compute controls listed in Section 2.

No published work claims 50 ms-level 1 Mpx accuracy at a 5 ms update rate with a per-update cost well below a full pass.

---

## 2. The two owed baselines and the gate

**B1. Native S5 in our exact 5 ms / r = 10 protocol.**
- Use the public uzh-rpg/ssms_event_cameras code and checkpoint, with Zubic's rate rescaling and bandlimiting (output masking, α = 0.5, or the H2 penalty). Do not use plain LRU/ZOH.
- Evaluate the public checkpoint first; inference only.
- If S5 lands near −8 in our protocol, find out why our from-scratch LRU loses 23–28. The candidate causes are bandlimiting/H2 (Zubic reports up to 20% loss without it), how r is rescaled, and a protocol difference in the 5 ms input.

**B2. LSTM trained with mixed window widths.**
- Trained on GT labels only.
- This is the published FATE / FlexEvent recipe without their dense pseudo-labels. Compare against FATE's 1 Mpx numbers: 51.04 at 20 Hz and 40.54 at 200 Hz.

**GPU-hours:** the inputs do not cost these. B2 is one RVT-B training run per seed, the same budget as lstm_reinit_s0. B1 starts as inference only.

**Gate (fixed now).** Let L* be the smaller of B1's and B2's r = 10 mAP losses, each against its own r = 1 score. Both baselines run a full pass every 5 ms, so they are at the sliding window's compute.
- **Design only if L* > 10 mAP.**
- Zubic's published S5 loses 8.1 on 1 Mpx. If our protocol reproduces that, the gate closes and neither mechanism below gets built. The remaining question would then be compute only: matching the sliding window more cheaply. That needs its own go decision from the advisor; it does not follow automatically from this report.

**Compute controls.** These are owed before any compute claim (added by the review). B1 and B2 run a full pass every 5 ms, so they only set accuracy floors. The real competitors for a compute claim are:

- **C1.** Sliding window at a 25 ms cadence (about 20% of the 5 ms sliding cost), plus hold or per-track linear extrapolation.
- **C2.** RVT-S / RVT-T as a sliding window every 5 ms. Their 1 Mpx scores are 44.1 and 41.5 against 47.4 for RVT-B, quoted from memory; check them.
- **C3.** Lab-frame delta inference of the sliding window, Eventful/DeltaCNN-style. This is TTC's stage-0 arm (a), and the rejected ECR's useful remnant.
- **C4.** A ChronoFuse/StreamYOLO-style forecaster the size of ATCE, trained on ATCE's schedule. It is ATCE's zero-evidence twin. ChronoFuse recovers 71% of the latency loss on 1 Mpx with 0.17 M parameters.

A compute claim stands only if it sits above the C1–C3 accuracy-versus-compute curve.

---

## 3. Surviving mechanisms

### 3.1 ATCE: Anchor Transport with a Comoving Evidence buffer (rank 1; novelty 3, gain 3, feasibility 4)

**Idea.**
- The unchanged RVT-B runs on 50 ms windows at 20 Hz (the "anchor"), on exactly the clock it was trained on.
- Between anchors, every 5 ms, each new thin window is written into a small buffer registered to the anchor's coordinates. There is one copy of the buffer per local velocity hypothesis, K = 5 around a velocity the anchor predicts.
- The anchor's FPN features are corrected with the evidence selected from that buffer.
- Each box is then moved to the present along the refined per-cell velocity.
- The trunk never sees a thin window. Up to 9 thin windows pile up at one address.

**State and update.** Input is padded to 384×640, with strides 4/8/16/32 (96×160, 48×80, 24×40, 12×20). Δ = 5 ms, anchors at t_a every 50 ms, and fast steps at t_n = t_a + 5n for n = 1..9.

```
ANCHOR:  (P_8,P_16,P_32,O_s,h,c) = RVT-B(H[t_a-50,t_a], committed LSTM state)
         [u_bar_s, sdot_s] = Conv3x3_s(P_s)          # px/ms, log-scale rate 1/ms
         u_{s,k} = u_bar_s + sigma_s d_k,  d_k in {0, ±e_x, ±e_y}, sigma_s init 0.1 px/ms
         B_k <- 0
WRITE:   each event (x_i, tau_i, p_i) in (t_{n-1}, t_n] splatted bilinearly into B_k
         (stride 4, 4 ch: count per polarity and sum of (tau - t_a)/50 ms per polarity)
         at y_{i,k} = x_i/4 - u_k(x_i)(tau_i - t_a)/4
         (written once per event; on 1 Mpx one 5 ms preprocessed bin = one thin window)
READ:    phi_k = Conv3x3 s2 (4->32, shared over k)(B_k)
         w_k = softmax_k( w^T [phi_k ; P_8] + b )
         E = sum_k w_k phi_k
         u* = u_bar + sigma sum_k w_k d_k            # pooled 2x2 / 4x4 for strides 16/32
CORRECT: [Delta_s, g_s] = DWS([P_s, E_s, gamma(n)])
         P'_s = P_s + sigmoid(g_s) * Delta_s
         same YOLOX head re-run only within 2 cells of cells where |g*Delta| > 0
TRANSPORT: c <- c + u*(t_n - t_a)
           (w,h) <- (w,h) exp(sdot (t_n - t_a))
           then NMS
```

- **Training:** YOLOX loss on GT at a random anchor phase n ∈ {0..9}. The trunk starts frozen from the public RVT-B 1 Mpx weights. No distillation.
- **Size:** about 0.76 M new parameters, +4% on RVT-B's 18.5 M.

**Why it should fix the failure.**
1. The trunk always gets the full 50 ms it was trained on. Its faint-object evidence is therefore at the 50 ms level (faint AP 35–44), not the 0.6–2.0 measured at 5 ms.
2. What remains is staleness: a box up to 45 ms old. An object moving at 200 px/s in 640-wide coordinates shifts 9 px in that time.
   - A 30 px box shifted 9 px keeps IoU 0.54. It fails AP75 and sits at the AP50 edge.
   - A 60 px box keeps IoU 0.74.
   - So the loss lands on small, faint and fast objects and on IoU-based association. DAGr measured this loss with an RGB anchor on DSEC: −10.8 mAP (constant) and −6.4 mAP (linear extrapolation) over 50 ms.
3. Objects that appear after the anchor accumulate up to 9× one window's evidence at one address before the next anchor.

This is not the +0.02 null on comoving tubes. That null asked whether tubes hold more first-detection evidence at 50 ms. ATCE uses transport to register evidence to the present, for localisation 5–45 ms after the anchor.

**Closest prior art and the difference.**
- **Deep Feature Flow** (CVPR 2017) and **Accel** (CVPR 2019, confirmed) warp key-frame features with a flow network and correct them from the current frame. **DVSNet** (CVPR 2018, from memory) chooses per region between warping and recomputing.
- ATCE differs in three ways:
  - (a) it has no flow network; velocity comes from the anchor's own features plus a K = 5 bank selected by post-anchor evidence;
  - (b) its correction input is a buffer registered to the anchor, holding up to 9 thin windows, not one sparse frame;
  - (c) it moves the output boxes (centre and log-scale) and re-runs the head sparsely.
- Event-domain anchors (DAGr, FESSM, FlexEvent, FAOD) are all RGB. An event-only dense anchor is unpublished; targeted searches found only RGB-anchored work.
- **Honest novelty:** a combination of existing parts. Each element exists separately.

**Compute against the sliding window** (1 Mpx; sliding window = 15.8 GMAC per step):

| Item | GMAC per 5 ms step |
|---|---|
| Anchor, amortised over 10 steps | 1.58 |
| Buffer writes (~20k events × 5 × 4 × 2) | 0.0008 |
| φ + selection + velocity heads | ~0.027 |
| Correction blocks, dense (sparse ~0.15) | 0.42 |
| Sparse head re-run, ρ_h 0.2–0.4 | 0.6–1.2 |
| **Total** | **2.6–3.2 (17–20%)** |
| Variant with the head re-run densely every step | 5.1 (32%) |

Every 10th step is still a full pass, so worst-case latency equals the sliding window. Spreading the anchor pass over the 10 steps (pipelining) flattens the per-step cost but doubles the transport horizon to 50–95 ms.

**Integration.**
- Wrap the YoloXDetector built by `hosts/rvt_host.py` (`rvt_model_cfg` 'base', gen4, partition_split_32 = 2). The backbone, LSTMs, PAFPN and head are unchanged and run only at anchors.
- A new `hosts/anchor_transport.py` holds the velocity heads, buffer and splat, φ, selection, correction blocks, sparse head reuse, and box transport ahead of RVT's postprocess (conf 0.1, NMS 0.45).
- Data: on 1 Mpx, preprocessed bins from `rvt_gen4.py`. On DSEC, `rate_shift.py` RawWindows.
- Training: a `train_rvt.py` arm with the trunk frozen and run under no_grad.
- Evaluation: a phase-swept mode in `rate_shift.py`, scored with `rate_shift_score.py` (mAP per phase and phase-averaged, faint bin, T3/T10b HOTA with the byte10 tracker).
- Slurm only, A5000/A6000 class.

**Kill gate.** Runs only after the Section 2 gate passes.

*Stage 0, no training.*
- (a) **Stale-GT ceiling**, CPU Slurm: replace each test GT box by the same track's box nΔ earlier and score it at each phase. Split the loss into first-detection misses and staleness. On 1 Mpx, 60% of misses are objects never detected; an anchor cannot catch those before the next anchor.
- (b) **Held RVT-B at 20 Hz**, phase-swept, about 1 GPU-h.
- (c) **(b) plus per-track constant-velocity extrapolation.**
- (d) **Oracle transport**: features moved by the GT track displacement. Adopted from the rejected ACP.

Kill or change course if:
- the held detector's phase-averaged loss is < 1.5 mAP **and** < 3 faint AP **and** < 1.5 T10b HOTA → **kill**;
- (c) recovers ≥ 80% of the hold's loss → **kill**;
- (d) recovers < 50% of the stale gap → **drop transport.** What is left is an event-only Accel; report it as that. This bar is new, taken from ACP's gate.

*Stage 1, about 15 GPU-h, frozen trunk, seed 0, then seed 1.* All of these must hold:
- phase-averaged mAP ≥ max(B1 @ 5 ms, B2 @ 5 ms, hold + linear) + 1.5;
- within 2.0 mAP of the sliding window at ≤ 25% of its MACs;
- beats its u = 0 twin (no transport) and K = 1 twin (no bank) by ≥ 1.0 mAP or ≥ 3 AP75;
- beats the trained zero-evidence forecaster C4 by ≥ 0.5 mAP;
- sits above C1–C3 at matched MACs. The proposed margin is ≥ 1.0 mAP, which is new and must be fixed before running.

Any failure kills it. Statistics use paired sequence bootstrap, with the CI required to exclude 0.

**Reviewer objections that can be fixed, with the fix.**
1. *Wrong competitors.* S5 and B2 do not save compute. **Fix:** add C1–C3 and report the accuracy-versus-compute curve.
2. *A learned forecaster may tie.* **Fix:** train C4 exactly like ChronoFuse/StreamYOLO, at the same size and schedule. Do not just ablate E at test time.
3. *The comoving bank belongs to a family with four nulls:* dead C5, the D5 tube-equals-fixed-box result, MCFNet's +0.4 mAP, and the motion-compensated SSM that tied its controls. **Fix:** expect the u = 0 and K = 1 twins to tie. If they do, report the event-only Accel with velocity box transport and make no bank claim.
4. *Compute honesty.* 17–20% is an average. **Fix:** report peak latency, wall-clock and MACs. DAGr turned about 10⁴× fewer operations into only a 3.7× speedup.
5. *Rule reading.* Anchor plus correction could be read as a "second readout stage". **Fix:** report the dense-head single-graph variant (32%) as the method, and check with the user.
6. *Headroom is unproven.* **Fix:** stage 0's split into first-detection and staleness losses.

**Other risks.**
- The velocity head may collapse to u = 0. The fallback is a label-free sharpness loss on the selected buffer copy, which is not distillation.
- Some fast objects fall outside the bank (|u − ū| > ~2σ).
- Zoom near the focus of expansion is not modelled, because ṡ is isotropic.
- Regions the anchor never saw (disocclusions) cannot be corrected.

### 3.2 TTC: Transported Token Cache (rank 2; novelty 2, gain 2, feasibility 2)

**Idea.**
- RVT keeps running on the exact 50 ms sliding window every 5 ms, so accuracy is bounded by the zero-loss sliding window.
- Only tokens whose new input is not explained by moving the cached activations along a per-token velocity are recomputed. The velocity is picked from a K = 5 bank.
- LSTM state is committed only on the trained 50 ms clock.

**State and update.**

```
Anchor every 50 ms: commit (h,c)_s on non-overlapping windows
  (committing overlapping windows measured lstm_reinit −6.74)
  cache X_s, Y_s, K_s, V_s, Z_s, PAFPN/head activations
  u_bar = Conv3x3(stride-8 PAFPN), upsampled to stride 4
  u_k = u_bar + sigma d_k,  K = 5
Step n: H_n = H_{n-1} + new 5 ms bin − bin from 50 ms ago
        (steady motion: H_n(x) = H_a(x − u(t_n − t_a)))
  r_k(x) = || S(H_n)(x) − S(H_a)(x − u_k(t_n − t_a)) ||_1    # S = 4x4 sum-pool
  w_k = softmax(−r_k/T)
  u* = u_bar + sigma sum_k w_k d_k
  g_1 = STE( sum_k w_k r_k > theta_1 )
  g = 0 tokens: read every cached activation once at x − u*(t_n − t_a)   (grid_sample)
  g = 1 tokens: recompute locally; MaxViT queries only for g = 1, against K/V that are
                recomputed where g = 1 and transported elsewhere; MLP on g = 1
  LSTM peek (uncommitted): Z_s = LSTMcell(Y_s, T[h_s^{a-1}] moved by u*(t_n − t_a + 50))
  next-stage gates: on the transported residual of each stage
  PAFPN/head: DeltaCNN-style masked convs
  unchanged head cells: boxes moved by u*(t_n − t_a)
Loss: YOLOX on GT at random phases + beta * sum_l rho_l MAC_l
Learned: ~2.5k parameters (velocity head, sigma, T, ~12 thresholds); trunk frozen
```

**Why it should fix the failure.** The trunk's input is always the 50 ms sliding window, so the faint-object and HOTA collapse cannot appear as θ → 0. The only open question is compute.
- Lab-frame reuse flags every moving edge on a moving camera, because the whole histogram translates each step.
- For steady motion the comoving residual is near zero. It is non-zero only for appearance change, occlusion, new objects and non-translational motion.
- This is also not the +0.02 null: TTC needs no extra evidence, only comoving addressing for reuse.

**Closest prior art and the difference.**
- Eventful Transformers (ICCV 2023): lab-frame token gating with cached K/V.
- DeltaCNN (CVPR 2022) and Skip-Convolutions (CVPR 2021): lab-frame sparse delta convolutions.
- MotionDeltaCNN (ICCV 2023, confirmed): global camera-motion compensation inside delta inference.
- DVSNet (CVPR 2018) and DFF.
- **TTC's claimable delta:** per-token bank velocity on an event sliding window, applied to K/V, the LSTM peek and the FPN/head caches, with state committed on the trained clock.
- **Novelty is thin.** The stated gap is an evaluation gap: incremental sliding-window recompute is unmeasured on attention-based event detectors.

**Compute against the sliding window** (1 Mpx):
- Fixed overhead: residual test about 25 M ops; transport reads about 30 M; anchor amortised 1.58 GMAC.
- Per step at mean recompute fraction ρ:
  - ρ = 0.08 → 2.9 GMAC (18%);
  - ρ = 0.15 → 4.0 GMAC (25%);
  - ρ = 0.3 → 6.4 GMAC (40%).
- Lab-frame reuse is expected to need ρ ≈ 0.6–0.9 on driving data.
- ρ is not measured for any rule.

**Integration.**
- A new `hosts/token_cache.py` patches RVT's RNNDetectorStage forward (downsample → MaxViT → DWSConvLSTM2d). It reuses RVT's `enable_masking` path and adds partial attention, the uncommitted peek, and masked PAFPN/YOLOX convs.
- Input: the 5 ms sliding histogram from the `rate_shift.py` slide_window ring buffer, or shifted bins on 1 Mpx.
- Training: a `train_rvt.py` arm with gradients only on the velocity head, σ, T and the thresholds.
- Evaluation: `rate_shift_score.py` at r = 10, with a MAC counter and per-step wall-clock on one A6000.

**Kill gate.**

*Stage 0, no training, about 5 GPU-h inference on the 1 Mpx test split, hand-set thresholds.*
- **First**, dense recompute (θ = 0) of the commit-plus-peek schedule. This schedule is new and unmeasured. References: stateless sliding window 47.88 on DSEC; lru@zoh slide −0.44.
- **Then** three reuse rules:
  - (a) lab frame (= C3);
  - (b) one global motion per step (the MotionDeltaCNN analogue);
  - (c) per-token bank velocity.
- Record the MACs each rule needs to stay within 0.5 mAP, 3 faint AP and 1.0 T10b HOTA of the sliding window.
- Report ρ per stage and per phase n. At n = 9 the anchor and current windows share only 5 ms of events.
- Add the coarse-staleness test from the rejected SSP: stage 3–4 outputs taken from t − d, d ∈ {10, 25, 45} ms, with and without transport. It gives a per-stage prior on ρ.
- Time the partial-attention kernel before any training.
- **KILL** if (c) is not ≤ 0.5× (a) **and** ≤ 0.7× (b), or if (c) cannot get below 0.35× the sliding window's MACs.

*Stage 1, about 10 GPU-h, 1–2 seeds.* All of these must hold:
- within 1.0 mAP of the sliding window at ≤ 30% of its MACs and ≤ 40% of its wall-clock;
- beats B1 @ 5 ms by ≥ 3 mAP at ≤ its per-step MACs;
- sits above C1 and C2 at matched MACs.

**Reviewer objections that can be fixed, with the fix.**
1. *Close prior art.* **Fix:** claim only per-token bank velocity on an event sliding window, and run a targeted search of MotionDeltaCNN's follow-ups first.
2. *"Exact translate" holds only in expectation.* Poisson resampling noise on textured regions may keep ρ high. **Fix:** report ρ against phase.
3. *The ceiling is not the zero-loss sliding window.* **Fix:** measure the θ = 0 schedule first.
4. *Global grid attention and stride-16/32 transport break equivariance; forward-driving zoom is not a translation.* Expect ρ near 1 at stages 3–4. **Fix:** the per-stage ρ and coarse-staleness measurements decide this.
5. *Weak compute bar.* **Fix:** include C1 and C2.
6. *Wall-clock.* **Fix:** time the kernel before training.
7. *Framing.* **Fix:** present it as a comoving activation memory, not an efficiency trick, and do not call it a state-space model.
8. *Engineering cost.* Weeks of work, though little GPU. **Fix:** stage 0 can use hand-set thresholds before any kernel work.

### 3.3 How the two combine

ATCE and TTC share most of their structure:
- the same anchor schedule (full RVT-B every 50 ms, LSTM committed on the trained clock);
- the same velocity source (Conv3x3 on the anchor's stride-8 PAFPN with a K = 5 bank);
- the same box transport for unchanged cells;
- the same phase-swept evaluation.

So build the anchor, velocity head and bank once.
- TTC is the accuracy-bounded mode: sliding-window input, recompute where the comoving residual is high.
- ATCE is the cheap mode: thin evidence only, with a correction.
- TTC's comoving residual r(x) is a natural selector for ATCE's sparse head re-run. This option is untested.
- ATCE's u = 0 twin and TTC's rule (a) versus (c) test the same claim: that per-token velocity beats the lab frame. If both tie, the comoving claim dies for both, and what remains is an event-only Accel (ATCE) or lab-frame delta inference (TTC).

---

## 4. Rejected mechanisms

- **CMR (comoving multi-rate memory).** It is HMNet with flow-warped transfer between levels. The trunk still sees only 5 ms windows, there is no pretrained start, and the native training cost runs past a few GPU-weeks. Killed by **HMNet (CVPR 2023)**, plus our comoving nulls (C5 reach 2.9%, D5, MCFNet +0.4 mAP).
- **ECM (event-clocked memory).** The boxcar sliding window is already exactly partition-invariant at 0 measured loss. The stem is a learned count-decayed histogram, on the dead input-representation list. Killed by **SITS (CVPR 2019)**; its sparsity half is **Eventful Transformers (ICCV 2023)**.
- **ESR (evidence-sufficient read).** It is an input representation: multi-timescale, mass-normalised traces. Killed by **Lundell et al. (ECCV 2026 NEVi workshop)** and **normalised convolution (Knutsson & Westin 1993)**.
- **EPA (evidence-phased anchor).** Once the event-only anchor is credited to ATCE, EPA is key frame plus correction with adaptive key frames, and its lab-frame readout cannot localise. Killed by **Accel (CVPR 2019)** and **Li et al. (CVPR 2018)**. Run it as ATCE's u = 0 twin; its G0 is ATCE's stage 0.
- **M1 ECR (expiring-count change-set refresh).** No mechanism novelty and 0 learned parameters. Its change set saturates under ego-motion at strides 16–32 (DSEC per-50 ms frame coverage is 0.33–0.89). Killed by **DeltaCNN (CVPR 2022)**, **Eventful Transformers (ICCV 2023)** and **AsyNet (ECCV 2020)**. Kept as compute control C3.
- **M2 ACP (anchored comoving pyramid).** Its 49-velocity lattice repeats the dead C5 machinery, and ATCE dominates it. Killed by **Deep Feature Flow (CVPR 2017)** and our C5 result. Its oracle-transport test moves into ATCE's stage 0.
- **M3 SSP (stride-split pyramid).** Built from two killed parts plus a per-stage clock. Its coarse clock alone reaches only 0.64× the sliding window's cost. Killed by **Clockwork convnets (Shelhamer 2016)**, **SlowFast (ICCV 2019)** and **HMNet**. Its coarse-staleness test moves into TTC's stage 0.

---

## 5. Experiment plan, in order (decision bars fixed now)

| # | Step | Cost | Decision |
|---|---|---|---|
| 1 | **B1** native S5, public checkpoint, our 5 ms / r = 10 protocol (train only if needed) | Inference first; GPU-h not given in the inputs | Gives L*. If about −8, find why our LRU loses 23–28 |
| 2 | **B2** mixed-window-width LSTM, GT only | One RVT-B training run per seed (as lstm_reinit_s0) | Gives L*; compare with FATE's 40.54 at 200 Hz |
| 3 | **Gate** | — | Design only if L* > 10 mAP at matched compute. Otherwise stop and take the compute-only question to the advisor |
| 4 | **Compute controls**: C1 (25 ms cadence + hold/linear), C2 (RVT-S/T sliding), C3 (lab-frame delta = TTC rule a) | C1 and C3 inference only; C2 needs checkpoints | Build the C1–C3 accuracy-versus-compute curve every claim must beat |
| 5 | **ATCE stage 0**: stale-GT ceiling split into first-detection and staleness (CPU Slurm); held RVT-B phase-swept; + per-track linear; + oracle transport. Also the CMR displacement census: share of all and faint boxes moving > 16 px in 45 ms and > 8 px in 15 ms (CPU, minutes) | ~1–2 GPU-h + CPU jobs | Kill if hold loss < 1.5 mAP and < 3 faint AP and < 1.5 HOTA; kill if linear recovers ≥ 80%; drop transport if oracle recovers < 50% |
| 6 | **ATCE stage 1**: frozen trunk, seed 0, with twins u = 0 and K = 1 and trained forecaster C4; then seed 1 | ~15 GPU-h per seed, plus twins and C4 at similar cost each (not costed in the inputs) | ≥ max(B1, B2, hold + linear) + 1.5; within 2.0 of the sliding window at ≤ 25% MACs; twins beaten by ≥ 1.0 mAP or ≥ 3 AP75; C4 beaten by ≥ 0.5; above C1–C3 at matched MACs (≥ 1.0 mAP, proposed). Report wall-clock and peak latency. Any failure kills |
| 7 | **TTC stage 0** (can run beside step 5): θ = 0 schedule check, rules a/b/c, ρ per stage and per phase, coarse staleness, kernel timing | ~5 GPU-h | Kill unless (c) ≤ 0.5× (a) and ≤ 0.7× (b) and < 0.35× sliding MACs |
| 8 | **TTC stage 1**: trained gates, 1–2 seeds | ~10 GPU-h | Within 1.0 mAP at ≤ 30% MACs and ≤ 40% wall-clock; ≥ B1 + 3 at ≤ its MACs; above C1 and C2 |

**Rules for every step:**
- Statistics use paired sequence bootstrap; a claimed difference needs a CI that excludes 0.
- Thresholds are frozen on val before test.
- All jobs run on Slurm, A5000/A6000/L40S class.
- Training uses GT labels only, with no teacher outputs.
- The single-graph question (anchor plus correction) goes to the user before any write-up.

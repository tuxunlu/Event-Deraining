# Does event tracking under camera motion fail on small or low-event objects and through gaps?

## Verdict

The generic failure modes are real. A tie to camera motion is **not shown**: it is neither established nor cleanly refuted.

- **Small objects.** Event detection fails most on small objects (+0.15 to +0.25 miss rate, small minus large, CIs exclude 0).
- **Detection gaps.** They are a large tracking-loss pool on DSEC.
- **Small-object penalty vs camera motion.** No consistent tie.
  - Pooled (between-sequence) difference-in-differences say the penalty shrinks under strong ego-motion.
  - Within-sequence results shrink slightly on the rate scale and **grow** on the logit scale (1 Mpx, both detectors).
  - Pedestrians, the small class, lean toward "worse under motion".
- **Few-event silencing.** Camera motion does not cause it. Static scene objects fire under ego-motion. For moving targets on EVIMO2, low-event windows are not more common under camera motion (within-sequence -0.0 [-1.6, 1.7]).
- **Effects that are tied to camera motion:**
  - Lower object-to-background contrast on EVIMO2: about 1.6x within sequence, 3-5x pooled.
  - More target-absence gaps under the COESOT CM tag. These are visibility gaps, not detection gaps.
  - The link of either to tracker or detector failure is weak, scale-dependent or tag-level.

| Part | Generic effect | Tied to camera motion? | Verdict |
|---|---|---|---|
| P1 small objects | Confirmed: +0.15 to +0.25 small minus large | **Not shown.** Pooled DiD negative (scene-confounded). Within-seq rate DiD -0.04 to -0.07, logit FE interaction +ve for "worse" on 1 Mpx; pedestrians lean worse | partly confirmed |
| P2 as worded (few events, silencing) | Rate effect modest on excess density (+0.05 to +0.19), none on raw density; not where misses concentrate | **No** for silencing: null for moving targets within sequence, opposite for static objects and cross-dataset | refuted |
| P2 alternative (low contrast vs background) | Confirmed: +0.09 to +0.27 miss rate at fixed size | Precondition yes (EVIMO2, about 1.6x within seq). Consequence: logit FE interaction significant on DSEC (all, cars) and 1 Mpx peds; null for 1 Mpx cars; rate-scale within-seq opposite on 1 Mpx | partly confirmed, unclear |
| P3 gaps | Confirmed: +4.2/+4.6 HOTA coast ceiling; 56-68% of ID switches follow a gap | **Unclear.** Detection gaps flat on DSEC (weak test). Annotation gaps higher under the COESOT CM tag (robust to OV/FOC/LI), larger CM gap pools on VisEvent/COESOT. CRSOT name split opposite | partly confirmed |
| P3 "gaps are low-event" | Not by density (12-16% of gap rows). Low-contrast is about 2.8x enriched (28-29%) but carries a roughly proportional share of the gain | n/a | refuted as the main mechanism |

**Caveats that apply to every ego-motion row**

- **The proxy failed validation.** The event-based ego proxy scored rho 0.49 [0.23, 0.71] against GT flow, below the pre-registered 0.7.
  - It separates stopped from moving frames well (AUC 0.94).
  - Measurement error pulls contrasts toward 0.
- **Pooled terciles are scene comparisons.** 36-38% of ego variance is between sequences, so pooled terciles are partly scene contrasts.
  - The significant *negative* pooled DiDs on DSEC and 1 Mpx cars can come from scene confounding, even though attenuation cannot produce them.
  - Within-sequence and fixed-effects estimates are the ones to trust, and they disagree in sign depending on the scale (rate vs logit).
- **Static-vs-moving comparisons are cross-dataset.** eTraM vs DSEC/1 Mpx differ in sensor, resolution, size bins, traffic state and label conventions. The CRSOT moving split is name-based and dominated by DSEC clips.
- **Many tests.** The analysis runs dozens of contrasts: 2 datasets x 2 runs x classes x 3 event measures x pooled/within x rate/logit, plus SOT. Several "significant" results have a CI bound within 0.01 of 0, and they are fragile:
  - 1 Mpx car contrast -0.10 [-0.20, -0.00];
  - ped C_fe -0.20 [-0.38, -0.01];
  - COESOT one-tracker DiD [-0.219, -0.015];
  - VisEvent reacquisition [-0.296, -0.002];
  - CRSOT pooled coast ratio [1.01, 13.29].
- **Tracker tallies are not replications.** Counts like 24/25 or 25/25 trackers on the same sequences are correlated, and gap rates are annotation facts identical across trackers.

## Evidence per part

### P1: small objects

**Generic effect: holds, as a rate.**
- Small-minus-large miss rate at fixed raw-density tertile and ego tercile:
  - DSEC +0.205 [0.053, 0.314] / +0.186 [0.053, 0.292];
  - 1 Mpx RVT-B +0.186 [0.152, 0.221], TESPEC +0.149 [0.115, 0.180].
- At fixed contrast tertile with within-sequence ego: DSEC +0.253 [0.164, 0.332] / +0.218 [0.120, 0.303]; 1 Mpx +0.173 [0.139, 0.209].
- It holds with unfiltered detections, IoU 0.3 and a centre rule (point estimates only).
- GT with min side >= 15:
  - DSEC is n.s. under density bins (+0.068 [-0.076, 0.179]) but holds under contrast bins (+0.109 [0.029, 0.172]);
  - 1 Mpx +0.134 [0.103, 0.165].
- Small hits have lower best IoU: -0.08 to -0.12.
- 1 Mpx recall is 0.692 at 16-32 px against 0.863-0.887 above. This rate gradient is the concentration evidence. The "60% of the never-detected pool" figure has no base share of boxes, so it is not enrichment by itself.
- SOT, observed minus mechanical IoU null:
  - VisEvent -0.104 [-0.159, -0.050] (non-CM), -0.137 [-0.210, -0.057] (CM);
  - COESOT -0.060 [-0.107, -0.014], -0.187 [-0.282, -0.094].
  - This is one RGB+E tracker. Size-normalised precision gives -0.33 to -0.45.
- Literature on moving platforms agrees: M2E-UAV mAP50 0.82 vs mAP50:95 0.38; AE-UAV AP75 far below AP50; EventVOT small-target SR 27.5 vs 59.0.
- **Confound:** at fixed per-pixel density a small box carries proportionally fewer events, so "small" is not separated from "few events in total".

**Camera-motion link: not shown.**
- Pooled DiD (small-minus-large at T3 minus at T1):
  - DSEC -0.185 [-0.295, -0.062] / -0.197 [-0.300, -0.045];
  - 1 Mpx all -0.071 [-0.128, -0.017], cars -0.113 [-0.192, -0.034];
  - TESPEC all -0.046 [-0.106, 0.011] (n.s.).
- Within-sequence rate DiD (contrast bins):
  - DSEC -0.065 [-0.136, 0.048] / -0.066 [-0.139, 0.044];
  - 1 Mpx -0.037 [-0.068, -0.006], cars -0.047 [-0.086, -0.005], peds -0.042 [-0.128, 0.039].
- Within-sequence logit with sequence fixed effects, size x T3:
  - 1 Mpx -0.40 [-0.71, -0.12] / -0.49 [-0.86, -0.26]. This is **worse under motion** on the log-odds scale, on both detectors.
  - DSEC +0.6, n.s.
- Pedestrians:
  - 1 Mpx ped pooled DiD +0.064 [-0.057, 0.190].
  - Ped miss rises across ego deciles: 0.239 to 0.343 (RVT-B), 0.185 to 0.345 (TESPEC). This is pooled and not size-controlled.
  - Ped FE-logit AME of T3 +0.056 [0.007, 0.105] / +0.078 [0.030, 0.138].
- Cars: miss is highest in the bottom ego decile (0.239 vs about 0.10 in the middle). Boxes in fit-failed frames (10%) miss 0.29, but fit failure is not a validated "static" label; it may be night or low texture. The "near-static is worst" pattern is a car pattern; for pedestrians the top decile is worst.
- SOT:
  - VisEvent DiD +0.017 [-0.075, 0.106].
  - COESOT one tracker -0.114 [-0.219, -0.015].
  - COESOT 29 trackers: median +0.075, 0/29 significant (IoU scale, no null).
  - CRSOT name-based moving split: median +0.242, 24/25 CI > 0. These are the same sequences each time, with a DSEC-domain confound.
- Cross-dataset static references:
  - eTraM small recall 0.694 vs 1 Mpx 0.692 (different bins and resolution).
  - Small-box localisation pool +17.8-18.7 vs +8.2-8.9 mAP; eTraM's pool is label extent.
  - TUMTraf and EV-UAV (static) also show large small-object deficits.

### P2: low-event objects

**As worded (few events, co-motion silencing): refuted. The generic half partly survives.**
- *Rate at fixed size and ego, bottom tertile minus top:*
  - Raw density: DSEC +0.077 [-0.107, 0.248] / +0.035 [-0.149, 0.207]; 1 Mpx +0.010 [-0.035, 0.054] / -0.006 [-0.048, 0.035]. No effect.
  - Excess density (object minus masked ring): DSEC +0.189 [0.025, 0.344] / +0.163 [-0.003, 0.313]; 1 Mpx +0.065 [0.028, 0.103] / +0.048 [0.011, 0.083]. A modest effect.
- *Extremes:*
  - Zero events in 50 ms: 1 Mpx recall 0.468.
  - Silent+still <32 px 0.291 vs visible+moving 0.732. Silence and stillness are confounded in this cross-tab.
  - Gen1 slowest-flow quintile mAP 0.172 vs 0.414-0.455. That is a flow quintile, not size-controlled.
- *Concentration: fails.*
  - 64-67% of never-detected 1 Mpx boxes are "visible", and 89-90% have >= 5 counts (a low bar).
  - Small visible moving boxes are 36.7% of misses; small silent still ones are 6.6%.
- *Camera motion:*
  - EVIMO2 moving objects <200 ev/50 ms: T1 4.0% vs T3 1.4%, T3-T1 -2.6 [-7.8, 1.0] (CI includes 0). Within sequence -0.0 [-1.6, 1.7]. Standardised -3.0 [-5.7, -0.0] / -4.6 [-7.8, 0.3]. So low-event windows are not more common under motion; that they become rarer is not shown.
  - Never-moving objects: 16.7% to 1.0%, -15.6 [-21.8, -10.0]. Static scene objects fire under ego-motion.
  - Co-motion (relative speed <20 px/s): 5.4% [2.2, 7.9] at T1 vs 0.2% [0.0, 0.5] at T3 (global terciles only).
  - Cross-dataset: eTraM 6.1% silent boxes vs DSEC 0.05-0.45%; 648 vs 2 silent stretches >= 1 s; stationary recall 0.398 vs 0.744 on 1 Mpx. Traffic state, sensor and labels differ.
  - AE-UAV pursuit is not worse than evasion.
  - Slow relative speed misses *less* at fixed size, events and ego: DSEC -0.15/-0.13, 1 Mpx -0.07/-0.08. Conditioning on events blocks the silencing path.

**Alternative route (low share against a firing background): precondition shown; consequence mixed.**
- *EVIMO2 moving objects,* log10 object/ring contrast T3-T1:
  - pooled -0.64 [-0.76, -0.45] at fixed size x relative speed, -0.75 [-0.87, -0.61] by regression (about 6x to 1.3x);
  - **within sequence -0.21 [-0.45, -0.04]** (scene CI [-0.34, -0.04]), about 1.6x.
  - Ring density rises 0.33 to 0.95 ev/px. Object density also *falls* (2.01 to 1.35); readout saturation or mask misalignment would do that, and neither was tested.
  - Within-sequence tight-mask signal-to-clutter -0.029 [-0.066, 0.005].
- *Generic consequence:* low contrast predicts misses at fixed size and ego: DSEC +0.265 [0.186, 0.345] / +0.236 [0.142, 0.308]; 1 Mpx +0.111 [0.088, 0.136] / +0.093 [0.068, 0.122].
- *Motion-specific consequence, mixed:*
  - Logit contrast x T3 with sequence FE:
    - DSEC all -0.50 [-1.13, -0.04] / -0.68 [-1.33, -0.13];
    - DSEC cars -0.52 [-1.00, -0.09] / -0.69 [-1.44, -0.20];
    - 1 Mpx peds -0.20 [-0.38, -0.01] / -0.25 [-0.44, -0.02];
    - 1 Mpx all and cars about 0.
  - Rate-scale contrast DiD:
    - DSEC pooled +0.175 [-0.019, 0.347] / +0.161 [-0.035, 0.345], within +0.045 / +0.030 (n.s.);
    - 1 Mpx within -0.055 [-0.092, -0.019], i.e. opposite; TESPEC -0.026 [-0.059, 0.010].
- *Does ego-motion lower contrast on driving data?*
  - 1 Mpx peds -0.56 [-0.73, -0.39];
  - 1 Mpx cars -0.10 [-0.20, -0.00], a small and marginal fall;
  - DSEC cars +0.15 [-0.06, 0.33].
- *Pedestrian ego effect on misses:* pooled +0.088 [0.020, 0.155]; within-tercile +0.011 [-0.030, 0.051]; FE-logit AME +0.056 [0.007, 0.105] / +0.078 [0.030, 0.138].
- *Against a large clutter pool:* the false-positive oracle is equal on moving 1 Mpx (+2.26) and static eTraM (+2.48), cross-dataset. AE-UAV daytime is best (illumination confounded).

### P3: gaps

**A large pool, and ID switches follow gaps.**
- DSEC coast ceiling: +4.17 HOTA (per-sequence +4.53 [2.92, 6.40]) and +4.56 (+4.70 [2.07, 8.17]).
- With a tracker that outputs coasted boxes, 56% [45, 74] / 68% [55, 90] of ID switches follow a gap, against a gap-row base rate of about 5-8%. The loss linkage (55% / 64%) is still largely definitional.
- **Qualifications:**
  - A practical coasting tracker loses 1.6-1.9 HOTA.
  - Policy alone (a low-score pass plus max_age 10) recovers +1.4 HOTA.
  - On 1 Mpx every continuity oracle is under +1.5 mAP, and 60% of misses are objects not yet detected.
- SOT gaps are annotation absences, not detection gaps:
  - within-sequence MH hazard VisEvent 2.78 [2.12, 3.71], COESOT 1.71 [1.29, 2.22], CRSOT median 1.24 (1/25);
  - gap share of the failure pool 26-47%.

**Gap boxes are mostly not low-event by density, but they are enriched for low contrast.**
- Low-event share of gap rows: 0.16 [0.09, 0.25] / 0.12 [0.05, 0.21] by density, against 0.28-0.29 by contrast (about 2.8x the 0.10 detected-row reference).
- Coast gain by subset:
  - density-low +0.54 / +0.19 vs rich +3.37 / +4.32;
  - contrast-low +1.08 / +0.74 vs rich +2.87 / +3.86;
  - small +3.07 / +3.65 vs rest +0.83 / +0.81.
- The p10 cut is per class and pooled over sizes. Small gap boxes at typical density therefore carry few absolute events, so "small, not low-event" is a per-pixel statement.

**Camera-motion link: unclear.**
- *Detection gaps on DSEC: not shown, and the test is weak.*
  - Within-sequence gap-row rate T3-T1: -0.010 [-0.041, 0.015] / -0.019 [-0.038, 0.009]. This excludes rises above about +20-30% before attenuation.
  - ID switches per 1000 rows: 0.83/0.67/0.62 (reinit) but 0.47/0.30/0.63 (lstm_s0).
  - Losses flat.
  - Per-row coast ratio T3/T1: within 0.94 [0.46, 1.82] / 1.84 [0.96, 3.05]; pooled 0.67 [0.27, 1.22] / 6.38 [1.01, 13.29].
  - Camera-motion IDSW oracle +0.03 [0.00, 0.08] HOTA.
  - DSEC's motion range is mild, and the proxy is unvalidated on highway.
- *Visibility and annotation gaps: some support.*
  - COESOT CM: +24.4 [13.3, 36.7] gaps per 1000 frames. Regression with size, OV, FOC, POC, FM, LI and BC: +18.4 [9.2, 28.2]. Restricted to OV = FOC = 0: +17.5 [7.7, 28.9].
  - Gap-onset pool larger under CM: VisEvent +0.076 [0.037, 0.120], COESOT +0.049 [0.011, 0.090].
  - VisEvent reacquisition worse under CM: -0.141 [-0.296, -0.002].
  - EVIMO2 interior visibility ends rise 0.35 to 0.53 and border exits 0.28 to 0.39 per object-second (counts only).
- *Against:*
  - VisEvent gap rate, adjusted: +0.6 [-5.2, 6.2].
  - Post-gap hazard not higher under CM: log MH -0.43 [-0.95, 0.11] / -0.30 [-0.81, 0.22].
  - CRSOT name-based moving split has fewer gaps. That is one annotation fact, not 25 replications.
  - EVIMO2 low-event run time >= 100 ms: T3-T1 -2.3 [-6.4, 0.4] (n.s.).
  - The CM tag is annotated difficulty, not measured ego-motion.

## Alternative explanations

1. **Generic small-object precision and label extent.** The small-box localisation pool is larger on static eTraM, and its errors are event-consistent. The size penalty survives the IoU-scale null, so it is not purely a metric artefact.
2. **Small objects carry fewer absolute events.** At fixed density, a small box has proportionally fewer events. Size and total event count are not separated in any analysis here.
3. **Low relative motion (stopped ego or stopped objects).** This is worst for *cars* in near-static frames (bottom decile 0.239). It is not the pattern for pedestrians.
4. **First-detection latency.** 37% of 1 Mpx misses fall in a track's first 0.5 s, and 60% are objects not yet detected.
5. **A pedestrian-specific fault.** The motion-leaning signals are concentrated in pedestrians: the contrast drop, the rising miss rate across ego deciles, positive FE AMEs, and event-blind box errors. Whether ego-motion or the scene type at high ego causes this is not resolved; the within-tercile version is n.s.
6. **Tracker policy.** max_age deletions cause about half the gap switches.
7. **Scene and illumination.** Pooled ego effects flip or shrink within sequence. The COESOT CM main-effect penalty sits in low-light CM sequences (LI x CM -0.204 [-0.344, -0.068]), although the COESOT gap excess survives LI adjustment. AE-UAV lit night 31.9 vs daytime 53.6.
8. **SOT tag composition and domain.** The CRSOT CM tag misses 54 of 56 ego-moving sequences, and its name-based moving group is DSEC driving.
9. **Fast motion and blur.** Secondary: faster relative speed raises misses (logit +0.29 to +0.51).
10. **Scale dependence.** Whether the small-object or low-contrast penalty "grows" with motion flips between rate and logit scales. Neither scale is privileged by the claim.

## Corrected claim

On moving event cameras, small objects are missed and mislocalised much more often than large ones. Detection gaps on mostly density-normal (but about 2.8x low-contrast-enriched), often small objects are a large tracking-loss pool.

Neither has been shown to worsen with stronger camera motion:
- pooled contrasts go the other way;
- within-sequence results are null or depend on the scale;
- the ego proxy failed validation.

Camera motion does not cause few-event silencing. What camera motion is shown to do is cut object-to-background event contrast (about 1.6x within sequence, 3-5x pooled, on EVIMO2) and, under the COESOT CM tag, add target-absence gaps. Both have only weak, scale-dependent or tag-level links to failures, mostly for pedestrians.

## Untested, and the cheapest next test

**Not tested yet:**
- No run holds detector and scene fixed while ego-motion varies strongly. DSEC and 1 Mpx motion range is limited, and highway ego is unvalidated.
- EVIMO2 has strong motion but no detector or tracker.
- P2 cannot be tested on the SOT sets (no event streams).
- Size and absolute event count have not been disentangled.
- The EVIMO2 object-density fall (saturation or mask) is untested.

**Cheapest test (no new inference):** re-cut the stored per-box tables with a binary stopped/moving split. That is the one thing the proxy validates (AUC 0.94).
- Tables: `/fs/nexus-projects/DVS_Encodings/adaptive_perception/real/host_runs/measure/claim_check/{dsec,onempx}_full_boxes.npz`.
- Cut within sequence and per class, on both rate and logit scales.
- Report small-minus-large, contrast tertile, gap-row rate, and a size x absolute-count cross-tab.
- Treat pedestrians separately: they are the one class where a motion effect is plausible.

**Contrast route consequence:** a host with a detector and graded ego-motion.
- Gap-coast ceilings stratified on the FEMOT CM tag plus the global-fit proxy.
- Or E-MOTION's slow/normal/fast sequences with static twins.
- The inputs do not say whether E-MOTION is on disk.

## Skeptic changes

- **P1, motion link.** "Reversed" was downgraded to "not shown, direction scale-dependent".
  - The significant negative DiDs are pooled, i.e. between-sequence and scene-confounded.
  - Within-sequence rate DiDs (now with CIs from report_full.md) are small: 1 Mpx -0.037 [-0.068, -0.006]; DSEC n.s.
  - The within-sequence FE logit interaction (-0.40 / -0.49, CIs exclude 0, both 1 Mpx detectors) points to "worse under motion". The draft wrongly said it does not replicate.
  - Removed the argument that the pooled DiDs cannot be explained.
- **P1, additions.**
  - TESPEC pooled DiD n.s.
  - Pedestrian ego-decile rise and FE AMEs.
  - The "near-static worst" pattern holds for cars only.
  - The 60% pool share has no base rate.
  - The CRSOT 24/25 tally counts the same sequences, so it is not independent replication.
  - Size vs absolute event count is confounded.
- **P2 as worded.**
  - Added the excess-density rate effect (DSEC +0.189 [0.025, 0.344], 1 Mpx +0.065 [0.028, 0.103]), which the draft omitted.
  - EVIMO2 moving-object low-event T3-T1 -2.6 [-7.8, 1.0] includes 0 and within-sequence is null. "Camera motion makes few-event objects rarer" now applies to static scene objects only; for moving targets it is "not more common".
  - Flagged the static-vs-moving silence numbers as cross-dataset.
  - Verdict kept at refuted.
- **P2 alternative.**
  - "About 3-5x" is the pooled figure; within sequence it is about 1.6x. Flagged the untested fall in object density.
  - Added the omitted DSEC FE-logit contrast x T3 interactions (all -0.50 [-1.13, -0.04] / -0.68 [-1.33, -0.13], cars significant too) and the 1 Mpx rate-scale opposite (-0.055).
  - 1 Mpx car contrast does fall slightly (-0.10 [-0.20, -0.00]); the draft said it did not.
  - "Pedestrian effect disappears within sequence" corrected: the FE-logit AMEs stay positive (+0.056 [0.007, 0.105], +0.078 [0.030, 0.138]).
- **P3.**
  - camera_motion_specific changed from "no" to "unclear". The draft dismissed the COESOT CM gap excess as out-of-view tag effects, but it survives OV = FOC = 0 (+17.5 [7.7, 28.9]) and regression on OV/FOC/LI. VisEvent's worse reacquisition under CM (-0.141 [-0.296, -0.002]) was added.
  - The DSEC null was reframed as a weak test.
  - The cherry-picked IDSW-by-ego row was replaced with both runs (lstm_s0 0.47/0.30/0.63). Added the pooled lstm_s0 coast ratio 6.38 [1.01, 13.29].
  - EVIMO2 low-event run-time drop marked n.s.
  - Loss linkage marked as still largely definitional.
  - SOT gaps flagged as annotation absences.
  - The CRSOT 25/25 gap result is one annotation fact.
  - Low-contrast enrichment of gap rows (about 2.8x) added. The corrected claim no longer calls gap boxes plainly "event-rich".
- **Global.**
  - Added a multiple-comparisons caution listing the borderline CIs.
  - Added a non-independence caution for tracker tallies.
  - Corrected claim rewritten accordingly.

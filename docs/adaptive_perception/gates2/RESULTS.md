## Measurement 1: false-positive decomposition and rank oracles (full test splits)

**Verdict.** The measurement supports neither a temporal reading of cell A nor CRS.
- **Cell A:** transient false positives are worth +0.09 mAP on 1 Mpx TESPEC against a bar of 1.35, and the tenure AUC at matched score is 0.553 (bar 0.60).
- **CRS:** the one-parameter re-ranker gives +0.05 mAP [-0.10, +0.18] on 1 Mpx TESPEC (pass at +0.4, kill under +0.2). The cross-context share is +0.63 mAP there, under the 0.8 kill line and far under the 1.5 build line.
- **eTraM:** the CRS gates (b) and (c) cannot be scored because the stored confidence floor is 0.1. The cross-context share there (+0.72) is provisional for the same reason.

Runs: 1 Mpx TESPEC (`onempx_tespec`, 120 sequences), 1 Mpx RVT-B (`onempx_rvtb`, 120), eTraM TESPEC (`etram_tespec_s0`, 30). Intervals are 95% bootstraps over sequences (1,000 resamples, paired for differences).

### Base and pools

| | 1 Mpx TESPEC | 1 Mpx RVT-B | eTraM TESPEC |
|---|---|---|---|
| Stored confidence floor | 0.001 | 0.001 | 0.100 |
| Label step | 100 ms | 100 ms | 50 ms |
| Base mAP / AP50 | 51.42 / 82.71 | 48.59 / 79.23 | 38.39 / 75.97 |
| Detections >= 0.3 in scored frames | 335,738 | 325,262 | 217,231 |
| Matched / false positives | 273,548 / 62,190 | 264,568 / 60,694 | 177,718 / 39,513 |
| Precision at 0.3 | 0.815 | 0.813 | 0.818 |
| Delete all false positives >= 0.3 | +2.26 [+1.87, +2.68] | +2.47 [+2.09, +2.95] | +2.48 [+1.74, +3.16] |
| Delete all unmatched under 0.3 | +0.73 [+0.57, +0.85] | +0.66 [+0.55, +0.79] | +0.12 [+0.05, +0.23] |
| Delete all unmatched, any confidence | +3.29 [+2.74, +3.76] | +3.41 [+2.96, +3.97] | +2.65 [+1.88, +3.36] |

Base mAP equals the stored evaluations (51.42, 48.59, 38.39). The global rank oracle equals the earlier rescoring results (+3.32, +3.44).

### (a) False-positive classes: count and share of false positives >= 0.3

| Class | 1 Mpx TESPEC | 1 Mpx RVT-B | eTraM TESPEC |
|---|---|---|---|
| Duplicate of a matched object | 2,431; 0.039 [0.031, 0.047] | 2,883; 0.048 [0.037, 0.059] | 239; 0.006 [0.003, 0.012] |
| Wrong class (other-class GT unmatched) | 1,161; 0.019 [0.014, 0.023] | 1,475; 0.024 [0.018, 0.031] | 25; 0.001 [0.000, 0.002] |
| On a filtered-out label | 7,555; 0.121 [0.103, 0.143] | 6,356; 0.105 [0.089, 0.123] | 4,902; 0.124 [0.052, 0.195] |
| Near miss (IoU 0.3-0.5) | 12,434; 0.200 [0.171, 0.229] | 13,937; 0.230 [0.198, 0.262] | 9,838; 0.249 [0.170, 0.325] |
| Persistent background response | 17,802; 0.286 [0.258, 0.318] | 16,409; 0.270 [0.245, 0.299] | 20,270; 0.513 [0.440, 0.604] |
| Continues a matched track (new class) | 4,224; 0.068 [0.060, 0.076] | 4,116; 0.068 [0.059, 0.076] | 454; 0.011 [0.008, 0.016] |
| Transient (response <= 2 label steps) | 5,769; 0.093 [0.082, 0.106] | 5,404; 0.089 [0.078, 0.102] | 517; 0.013 [0.011, 0.015] |
| Other | 10,814; 0.174 [0.161, 0.188] | 10,114; 0.167 [0.152, 0.183] | 3,268; 0.083 [0.067, 0.105] |

- Most duplicates on 1 Mpx are a second box of another class on a detected object: 2,007 of 2,431 on TESPEC.
- Near misses are mostly on a GT box that stays unmatched: 9,622 of 12,514 (TESPEC), 11,515 of 14,033 (RVT-B), 9,005 of 9,878 (eTraM).
- Under the rule before the fix (unmatched part <= 2 steps), 18,947 false positives on 1 Mpx TESPEC met the transient rule. With the response followed through matched detections too, 8,507 do, and 5,769 remain after the label-contact and persistence rules.

### (a) Delete-class oracle: mAP recovered by deleting each class

| Class deleted | 1 Mpx TESPEC | 1 Mpx RVT-B | eTraM TESPEC |
|---|---|---|---|
| Duplicate | +0.08 [+0.06, +0.12] | +0.09 [+0.06, +0.12] | +0.00 [-0.03, +0.01] |
| Wrong class | +0.18 [+0.08, +0.32] | +0.21 [+0.09, +0.38] | +0.00 [+0.00, +0.00] |
| Filtered-out label | +0.28 [+0.24, +0.33] | +0.22 [+0.18, +0.26] | +0.23 [+0.08, +0.41] |
| Near miss | +0.62 [+0.38, +0.90] | +0.83 [+0.56, +1.10] | +0.68 [+0.43, +0.93] |
| Persistent | +0.43 [+0.31, +0.58] | +0.42 [+0.33, +0.54] | +1.26 [+0.76, +1.84] |
| Continues a matched track | +0.10 [+0.09, +0.12] | +0.10 [+0.08, +0.12] | +0.01 [+0.00, +0.01] |
| Transient | +0.09 [+0.06, +0.12] | +0.10 [+0.07, +0.14] | +0.01 [+0.00, +0.01] |
| Transient, single step only | +0.06 [+0.04, +0.08] | +0.07 [+0.05, +0.10] | +0.00 [+0.00, +0.00] |
| Other | +0.29 [+0.22, +0.36] | +0.28 [+0.21, +0.37] | +0.08 [+0.06, +0.10] |
| Transient + other | +0.38 [+0.29, +0.48] | +0.39 [+0.30, +0.51] | +0.08 [+0.06, +0.11] |
| Transient + all unmatched under 0.3 | +0.84 [+0.67, +0.97] | +0.78 [+0.66, +0.93] | +0.13 [+0.05, +0.24] |
| Transient + other + all unmatched under 0.3 | +1.17 [+0.95, +1.35] | +1.11 [+0.93, +1.32] | +0.21 [+0.13, +0.34] |

The largest single class by mAP is near miss on 1 Mpx (27% and 34% of the delete-all-false-positives gain) and persistent background on eTraM (51%). Filtered-out labels are 9-12%.

### (b) Rank oracles by scope (mAP change; AP50 change)

| Scope | 1 Mpx TESPEC | 1 Mpx RVT-B | eTraM TESPEC (floor 0.1) |
|---|---|---|---|
| Within frame | +1.27 [+1.10, +1.46]; AP50 +3.46 | +1.27 [+1.08, +1.49]; AP50 +3.59 | +0.58 [+0.36, +0.81]; AP50 +1.45 |
| Within sequence | +2.69 [+2.36, +3.04]; AP50 +6.66 | +2.80 [+2.52, +3.20]; AP50 +6.93 | +1.94 [+1.39, +2.55]; AP50 +4.96 |
| Global | +3.32 [+2.80, +3.82]; AP50 +7.72 | +3.44 [+3.02, +4.03]; AP50 +7.90 | +2.65 [+1.89, +3.36]; AP50 +6.70 |
| Sequence minus frame | +1.42 [+1.19, +1.68] | +1.53 [+1.32, +1.85] | +1.35 [+0.98, +1.83] |
| **Cross-context (global minus sequence)** | **+0.63 [+0.41, +0.85]**; AP50 +1.06 [+0.65, +1.38] | **+0.65 [+0.46, +0.88]**; AP50 +0.98 [+0.74, +1.37] | **+0.72 [+0.28, +1.15]**; AP50 +1.74 [+0.70, +2.59] |

About 80% of the global oracle is reachable inside a sequence, and 38% (1 Mpx) or 22% (eTraM) inside a frame.

### (c) Causal tenure AUC (true vs false positives, links through detections >= 0.3)

| | 1 Mpx TESPEC | 1 Mpx RVT-B | eTraM TESPEC |
|---|---|---|---|
| Overall | 0.736 [0.714, 0.756] | 0.719 [0.697, 0.739] | 0.563 [0.519, 0.609] |
| **Matched score** | **0.553 [0.519, 0.588]** | **0.559 [0.511, 0.603]** | **0.513 [0.465, 0.567]** |
| Confidence 0.3-0.4 | 0.534 | 0.526 | 0.489 |
| 0.4-0.5 | 0.536 | 0.533 | 0.491 |
| 0.5-0.6 | 0.532 | 0.533 | 0.482 |
| 0.6-0.7 | 0.534 | 0.526 | 0.509 |
| 0.7-0.8 | 0.534 | 0.522 | 0.502 |
| 0.8-0.9 | 0.580 | 0.550 | 0.563 |
| 0.9-1.0 | 0.648 | 0.716 | 0.349 (258 false positives) |
| Tenure 0: share of true / false positives | 0.047 / 0.186 | 0.048 / 0.181 | 0.009 / 0.051 |
| Median tenure, true / false (steps) | 37 / 7 | 35 / 8 | 65 / 54 |
| Matched score, links through >= 0.1 | 0.554 [0.519, 0.591] | 0.557 [0.509, 0.601] | 0.504 [0.455, 0.566] |

Tenure separates true from false positives overall on 1 Mpx, but almost all of that is already in the confidence: at matched score it is 0.55.

### (d) Newborn oracle

| Arm | 1 Mpx TESPEC | 1 Mpx RVT-B | eTraM TESPEC |
|---|---|---|---|
| Delete false positives with tenure 0 | +0.20 [+0.15, +0.27] (11,584) | +0.26 [+0.18, +0.36] (10,980) | +0.02 [+0.01, +0.03] (1,999) |
| Same, links through >= 0.1 | +0.14 [+0.09, +0.20] | +0.19 [+0.12, +0.29] | +0.00 |
| Delete every tenure-0 detection (GT-free) | -1.42 [-1.79, -1.13] | -1.41 [-1.82, -1.11] | -0.15 [-0.32, -0.10] |

### (e) CRS gates

| | 1 Mpx TESPEC | 1 Mpx RVT-B | eTraM TESPEC |
|---|---|---|---|
| Low-score band | 0.001-0.1 | 0.001-0.1 | 0.1-0.3 (substitute, not the gate band) |
| Spearman, low-score rate vs false positives per frame | 0.674 [0.569, 0.753] | 0.737 [0.648, 0.804] | 0.461 [0.030, 0.764] |
| **Partial Spearman given GT per frame** | **0.448 [0.261, 0.616]** | **0.507 [0.348, 0.633]** | 0.191 [-0.235, 0.570] |
| Fitted k per fold | -0.05, -0.1, -0.1, -0.1, -0.05 | 0.05, -0.05, 0, 0, 0 | 0, 0, 0, -0.05, 0.05 |
| **Re-ranker, pooled leave-sequences-out (mAP)** | **+0.05 [-0.10, +0.18]** | **-0.08 [-0.18, +0.03]** | -0.18 [-0.38, +0.06] |
| Re-ranker, held-out folds only | +0.02 [-0.08, +0.13] | -0.04 [-0.11, +0.02] | -0.09 [-0.18, +0.02] |
| Best single k in-sample (optimistic) | +0.07 [-0.10, +0.24] at k = -0.1 | +0.00 at k = 0 | +0.00 at k = 0 |
| Whole-sequence-mean rate (non-causal), pooled | -0.01 [-0.13, +0.11] | -0.10 [-0.25, +0.05] | -0.21 [-0.43, +0.06] |

The low-score rate does track the false-positive rate across sequences, but a per-sequence bias built from it does not improve the ranking. On 1 Mpx TESPEC the fitted k is negative: the small in-sample gain comes from raising scores in cluttered sequences, the opposite of the CRS idea.

### Bars (NOVELTY_GAIN.md Part 3, step 1)

| Bar | Measured | Outcome |
|---|---|---|
| Cell A temporal: transient + motion-inconsistent >= half of +2.7 (1.35 mAP), 1 Mpx TESPEC | Transient +0.09 [+0.06, +0.12]. Bound with other and all unmatched under 0.3: +1.17 [+0.95, +1.35] | Fail (motion-inconsistent class itself not measurable) |
| Cell A head problem: duplicates + near misses dominate | +0.70 of +2.26 (31%); RVT-B 37%; eTraM 28% | Not met |
| Cell A label-bound: filtered-out GT dominates | +0.28 of +2.26 (12%); RVT-B 9%; eTraM 9% | Not met (1 Mpx is a lower bound) |
| Cross-context kill leg: under +0.8 on 1 Mpx TESPEC | +0.63 [+0.41, +0.85] | Fail (under the line) |
| Cross-context kill leg: under +0.6 on eTraM | +0.72 [+0.28, +1.15] at floor 0.1 | Not measurable as specified (provisional value is above the line) |
| Cross-context build: >= +1.5 mAP | +0.63 / +0.65 / +0.72 | Fail |
| Cross-context with AP50 pre-stated | AP50 +1.06 / +0.98 / +1.74 | No threshold fixed |
| Tenure AUC at matched score >= 0.60 | 0.553 [0.519, 0.588]; RVT-B 0.559; eTraM 0.513 | Fail (temporal reading ended) |
| BPM reopens: newborn oracle >= +1.5 mAP and tenure AUC >= 0.7 | +0.20 [+0.15, +0.27]; AUC 0.553 matched, 0.736 overall | Fail under either AUC |
| CRS (b): partial rho >= 0.4, 1 Mpx | 0.448 [0.261, 0.616]; RVT-B 0.507 [0.348, 0.633] | Pass (TESPEC interval includes 0.4) |
| CRS (b) on eTraM | Band absent at floor 0.1 | Not measurable |
| CRS (c): re-ranker >= +0.4, interval above 0; kill under +0.2 | +0.05 [-0.10, +0.18]; RVT-B -0.08 | Fail, killed under every estimate |
| CRS (c) on eTraM | Band absent at floor 0.1 | Not measurable |

The proposer's cross-context kill is written as a conjunction (under 0.8 on 1 Mpx TESPEC and under 0.6 on eTraM). Only the 1 Mpx leg is met, so that gate alone does not kill CRS. Gate (c) does.

**Bars**

- FAIL: Cell A is temporal: transient + motion-inconsistent classes hold >= half of the +2.7 pool (1.35 mAP), 1 Mpx TESPEC -> Transient class +0.09 mAP [+0.06, +0.12] (RVT-B +0.10, eTraM +0.01). Upper bound adding 'other' and every unmatched detection under 0.3: +1.17 [+0.95, +1.35] (RVT-B +1.11, eTraM +0.21). The motion-inconsistent class has no rule in the report and cannot be built from stored boxes.
- FAIL: Cell A is a head problem: duplicates and near misses dominate -> Duplicate + near miss = +0.70 of the +2.26 delete-all-FP gain (31%) on 1 Mpx TESPEC; +0.92 of +2.47 (37%) on RVT-B; +0.69 of +2.48 (28%) on eTraM. Near miss is the largest single class on 1 Mpx but does not dominate; condition not met.
- FAIL: Cell A is label-bound: detections on filtered-out GT dominate -> +0.28 [+0.24, +0.33] of +2.26 (12%) on 1 Mpx TESPEC; +0.22 (9%) RVT-B; +0.23 [+0.08, +0.41] (9%) eTraM. Condition not met. On 1 Mpx this is a lower bound: original truck / bus / sign / light labels are not on disk.
- FAIL: CRS cross-context share (global minus within-sequence) kill leg: under +0.8 mAP on 1 Mpx TESPEC -> +0.63 mAP [+0.41, +0.85] (AP50 +1.06 [+0.65, +1.38]); under the 0.8 line, interval upper end just above it
- NOT-MEASURABLE: CRS cross-context share kill leg: under +0.6 mAP on eTraM -> +0.72 mAP [+0.28, +1.15] (AP50 +1.74 [+0.70, +2.59]) on etram_tespec_s0 at stored floor 0.1; provisional, not under the line; the report asks for a 0.001-floor re-dump, which does not exist
- FAIL: CRS build bar: cross-context share >= +1.5 mAP -> +0.63 [+0.41, +0.85] 1 Mpx TESPEC; +0.65 [+0.46, +0.88] 1 Mpx RVT-B; +0.72 [+0.28, +1.15] eTraM (floor 0.1)
- NOT-MEASURABLE: CRS build alternative: AP50 pre-stated as the claim metric -> No AP50 threshold was fixed. Cross-context AP50 share: +1.06 [+0.65, +1.38] 1 Mpx TESPEC; +0.98 [+0.74, +1.37] RVT-B; +1.74 [+0.70, +2.59] eTraM
- FAIL: Causal tenure AUC at matched score: under 0.60 ends the temporal reading of cell A -> 0.553 [0.519, 0.588] 1 Mpx TESPEC; 0.559 [0.511, 0.603] RVT-B; 0.513 [0.465, 0.567] eTraM. Overall (unmatched) AUC 0.736 / 0.719 / 0.563
- FAIL: BPM reopens only at newborn-FP oracle >= +1.5 mAP and tenure AUC >= 0.7 -> Newborn oracle +0.20 mAP [+0.15, +0.27] 1 Mpx TESPEC; +0.26 [+0.18, +0.36] RVT-B; +0.02 [+0.01, +0.03] eTraM. AUC 0.553 at matched score, 0.736 overall; fails under either AUC reading
- PASS: CRS gate (b): partial Spearman (given GT count) between low-score rate (0.001-0.1) and FP rate >= 0.4, 120 1 Mpx sequences -> 0.448 [0.261, 0.616] 1 Mpx TESPEC; 0.507 [0.348, 0.633] RVT-B (plain Spearman 0.674 / 0.737). TESPEC interval includes 0.4
- NOT-MEASURABLE: CRS gate (b) on eTraM -> Stored floor 0.1: the 0.001-0.1 band does not exist. Substitute band 0.1-0.3 gives 0.191 [-0.235, 0.570] over 30 sequences; not the gate quantity
- FAIL: CRS gate (c): one-parameter GT-free re-ranker >= +0.4 mAP on 1 Mpx TESPEC with paired CI excluding 0; under +0.2 kills -> +0.05 mAP [-0.10, +0.18] pooled leave-sequences-out; +0.02 [-0.08, +0.13] held-out folds only; best single k in-sample +0.07 [-0.10, +0.24] at k = -0.1 (opposite sign to the CRS idea). RVT-B -0.08 [-0.18, +0.03]. Under the kill line by every estimate
- NOT-MEASURABLE: CRS gate (c) on eTraM -> Stored floor 0.1: band absent. Substitute band gives -0.18 [-0.38, +0.06]; best single k is 0; not the gate quantity

**Caveats.** **Not measurable from stored files**
- eTraM stored floor is 0.100 (1 Mpx runs: 0.001). CRS gates (b) and (c) cannot be scored on eTraM; the script reports a 0.1-0.3 substitute band and marks it as not the gate. The eTraM cross-context share is provisional for the same reason. The 0.001-floor re-dump the report asks for is a GPU job and was not launched in this CPU step.
- The "motion-inconsistent" class in the cell A bar has no rule in the report and cannot be built from stored boxes. The fail rests on the transient class (+0.09 of 1.35) and on a bound that adds "other" and every unmatched detection under 0.3 (+1.17 [+0.95, +1.35]). If persistent background responses (+0.43) were counted as motion-inconsistent on the moving camera, the total would pass 1.35; that reading cannot be tested here.
- Filtered-out labels on 1 Mpx are only stored labels that fail the size filter. The original truck / bus / sign / light labels are not on disk, so the filtered-label class is a lower bound there and some of those detections sit in persistent / other.

**Readings that need care**
- The cross-context kill is written as a conjunction. The 1 Mpx TESPEC leg is under its line (+0.63 vs 0.8, interval to +0.85); the eTraM leg is not (+0.72 vs 0.6, interval +0.28 to +1.15, floor 0.1). CRS is killed by gate (c), not by gate (a) alone.
- CRS gate (b) passes with the 1 Mpx TESPEC interval [0.261, 0.616] including the 0.4 bar.
- The BPM bar does not say which tenure AUC. Both are reported; the newborn oracle (+0.20) fails it either way.
- The fixed "+2.7" is the 1 Mpx TESPEC demotion pool; for RVT-B and eTraM the 1.35 line is applied as written.
- "Transient" means a response of at most 2 label steps: up to 200 ms on 1 Mpx (about 4 windows) and 100 ms on eTraM. The single-step part is given separately (+0.06 on 1 Mpx TESPEC). The persistence window (3 of 5 steps) spans 500 ms on 1 Mpx and 250 ms on eTraM.
- One checkpoint per run, no seed spread. Intervals cover sequence sampling only (120 sequences on 1 Mpx, 30 on eTraM).
- On full eTraM the unfiltered label source gives 227,706 evaluated boxes against the loader's 227,704 (exact on the smoke). The two boxes do not enter the filtered-label class.
- Tenure is unknown for 28 detections on each 1 Mpx run and 149 on eTraM (previous label step missing); they are left out of the AUC and the newborn oracle.

**Smoke vs full**
Smoke numbers (3-9 sequences) are not results and differ a lot from the full splits.

| | Smoke | Full |
|---|---|---|
| 1 Mpx TESPEC base mAP | 59.70 (4 seq) | 51.42 |
| 1 Mpx TESPEC global rank oracle | +2.63 | +3.32 |
| 1 Mpx TESPEC cross-context | +0.10 | +0.63 |
| 1 Mpx TESPEC partial rho | 0.873 | 0.448 |
| eTraM cross-context | +0.09 (3 seq), +1.01 (9 seq) | +0.72 |

**Not done**
- The exact causal-bias ceiling per class x region x time block (section 2.2 fix table) is not in Part 3 step 1 and was not implemented.
- The arXiv paper in the relayed request (2612.12418) is outside this step and was not read.
- Nothing was committed; `fp_decomp.py` is untracked in the worktree.

**Fixes applied.** All six review items were applied to `fp_decomp.py`; none was rejected. One optional suggestion was replaced by a simpler exact bound. Re-smoked on Slurm (4 jobs, all completed) before the full runs.

**Wrong-number fixes**
- **Gate (c) re-ranker:** the rate is now centred on its mean over scored frames before scaling, so folds with different k carry no offset. Two more estimates are reported next to the pooled one: held-out folds only (fold's k minus k = 0, mean over folds, same bootstrap) and the best single k in-sample. The gate verdict uses the pooled number and flags whether every estimate agrees.
- **Transient class:** response length now follows every stored detection >= 0.3, matched or not, and transient needs both neighbouring steps known. False positives with a short unmatched part inside a response of 3 or more steps go to a new class, `track_cont`, with its own delete arm. Short responses next to an unknown step are counted apart (52 / 43 / 5 on the full runs). A single-step arm (`del_transient1`) is added. eTraM uses `rt.WIN_US` as the nominal step.

**Minor fixes**
- **Cross-class duplicates:** a false positive at IoU >= 0.5 with an already-matched other-class GT box is now a duplicate; wrong class needs the other-class box to be unmatched. The membership table shows both.
- **Cell A scope:** the gate prints the unclassified remainder under 0.3 and states it covers confidence >= 0.3. New arms: `del_all_below_tau`, `del_transient_other`, `del_transient_below`, `del_temporal_upper`.
- **Gate (b):** sequences without a scored frame are left out and counted (none on the full splits); inputs are asserted finite; the partial-rho interval is in the gate output.
- **Gate verdicts:** cross-context carries `evaluable: false` and a provisional note when the floor is above 0.001. The tenure gate reports both AUCs and notes an interval under 0.5. The BPM gate gives the verdict under both AUC readings.

**Replaced, not rejected:** the optional temporal classification of unmatched detections in 0.1-0.3. The upper-bound arms delete every unmatched detection under 0.3 instead, which bounds any such class from above.

**Check after the fixes:** smoke base and rank numbers are unchanged (1 Mpx TESPEC 4 sequences 59.70 / +2.63; eTraM 3 sequences 44.88 / +1.71). Fast AP against pycocotools differs by at most 1.7e-16 on every arm.

---

## Measurement 2: perfect-tracker split on eTraM (full test split, 30 sequences, 1000 sequence resamples)

**Cell C is killed on both detectors.** The moved part outside test_day_005/007 is +1.18 mAP (etram_lstm_s0) and +1.02 (etram_tespec_s0) on the bar's definition, against the fixed +1.5. The two consistent definitions give +0.82/+0.89 and +0.72/+0.68.

All intervals are 95% per-sequence bootstrap. Changes are mAP / AP50 in points, recall as a fraction at confidence 0.3, IoU 0.5.

### Reference checks (all pass: 48/48 on LSTM, 45/45 on TESPEC)

| Quantity | Reproduced | Stored reference |
|---|---|---|
| LSTM base / perfect tracker mAP | 36.46 / 39.55 (+3.0969, 32,529 boxes added) | 36.4552 / 39.5521 (the "+3.09") |
| LSTM hold with last box | 37.92 (+1.46) | 37.92 |
| LSTM event-gated hold (10 s, release 0.10) | 35.4555 (-0.9997), 20,179 emitted | 35.4555, 20,179 |
| TESPEC base / perfect tracker mAP | 38.39 / 40.73 (+2.33) | 38.39 / 40.73 |

GT boxes evaluated: 227,704.

| Run | Hit | Missed, hold | Missed, moved | Never detected |
|---|---|---|---|---|
| LSTM | 172,027 (0.755) | 25,125 (0.110) | 14,880 (0.065) | 15,672 (0.069) |
| TESPEC | 0.780 | 24,785 (0.109) | 12,586 (0.055) | rest |

### (a) Ceiling split

The consistent split is hold = hold_carried - base and moved = track - hold_carried. The bar row (track - hold_last) is an upper bound on the moved part, because it also contains the gain from carrying hold boxes with GT motion.

**etram_lstm_s0, all 30 sequences (base 36.46 mAP, 72.53 AP50, recall 0.755)**

| Part | mAP change | AP50 change | Recall change |
|---|---|---|---|
| hold = hold_carried - base | +1.99 [+0.58, +3.61] | +7.90 [+4.14, +11.65] | +0.110 [+0.060, +0.167] |
| moved = track - hold_carried | +1.11 [+0.74, +1.44] | +5.82 [+4.06, +7.28] | +0.064 [+0.050, +0.074] |
| hold, last box where it was | +1.46 [+0.26, +2.78] | +5.44 [+2.03, +8.98] | +0.090 [+0.041, +0.144] |
| moved alone (moved - base) | +1.06 [+0.76, +1.43] | +5.22 [+3.99, +6.93] | +0.064 [+0.050, +0.074] |
| bar row: track - hold_last | +1.63 [+1.05, +2.24] | +8.28 [+5.99, +10.54] | +0.084 [+0.065, +0.097] |
| track = both parts | +3.10 [+1.41, +4.96] | +13.72 [+9.25, +17.82] | +0.174 [+0.114, +0.234] |

**etram_lstm_s0, without test_day_005/007 (28 sequences, base 38.01 mAP)**

These two are also the top two sequences by recovered hold boxes.

| Part | mAP change | AP50 change | Recall change |
|---|---|---|---|
| hold = hold_carried - base | +0.75 [+0.48, +0.85] | +5.26 [+3.34, +6.20] | +0.066 [+0.049, +0.078] |
| moved = track - hold_carried | +0.82 [+0.62, +1.14] | +5.62 [+3.80, +7.34] | +0.059 [+0.045, +0.070] |
| hold, last box where it was | +0.39 [+0.16, +0.56] | +2.45 [+1.51, +3.05] | +0.046 [+0.036, +0.056] |
| moved alone | +0.89 [+0.61, +1.13] | +5.53 [+3.68, +7.16] | +0.059 [+0.044, +0.070] |
| **bar row: track - hold_last** | **+1.18 [+0.83, +1.50]** | +8.43 [+5.49, +10.63] | +0.079 [+0.057, +0.096] |
| track = both parts | +1.57 [+1.19, +1.84] | +10.88 [+7.49, +13.21] | +0.125 [+0.097, +0.147] |

**etram_lstm_s0, without the top two by recovered moved boxes (test_day_009, test_day_005; base 39.95)**

| Part | mAP change | AP50 change | Recall change |
|---|---|---|---|
| moved = track - hold_carried | +0.97 [+0.62, +1.25] | +4.89 [+3.50, +6.25] | +0.058 [+0.043, +0.070] |
| moved alone | +0.95 [+0.65, +1.22] | +4.82 [+3.44, +6.11] | +0.058 [+0.044, +0.070] |
| track - hold_last | +1.44 [+0.82, +1.97] | +7.21 [+5.13, +8.60] | +0.073 [+0.055, +0.087] |
| hold = hold_carried - base | +1.45 [+0.51, +2.85] | +6.23 [+3.52, +9.23] | +0.091 [+0.050, +0.152] |
| track = both parts | +2.41 [+1.24, +4.03] | +11.12 [+7.49, +14.72] | +0.148 [+0.096, +0.219] |

**etram_tespec_s0, all 30 sequences (base 38.39 mAP, 75.97 AP50, recall 0.780)**

| Part | mAP change | AP50 change | Recall change |
|---|---|---|---|
| hold = hold_carried - base | +1.53 [+0.46, +3.08] | +6.46 [+4.02, +10.24] | +0.109 [+0.058, +0.165] |
| moved = track - hold_carried | +0.80 [+0.42, +1.10] | +4.81 [+2.83, +6.47] | +0.054 [+0.036, +0.067] |
| hold, last box where it was | +1.24 [+0.16, +2.57] | +4.38 [+1.64, +7.69] | +0.088 [+0.039, +0.144] |
| moved alone | +0.79 [+0.41, +1.11] | +4.37 [+2.89, +6.26] | +0.054 [+0.037, +0.066] |
| bar row: track - hold_last | +1.09 [+0.69, +1.65] | +6.90 [+4.68, +9.66] | +0.074 [+0.051, +0.091] |
| track = both parts | +2.33 [+1.11, +4.06] | +11.28 [+7.47, +15.78] | +0.163 [+0.104, +0.219] |

**etram_tespec_s0, without test_day_005/007 (base 39.16 mAP)**

| Part | mAP change | AP50 change | Recall change |
|---|---|---|---|
| hold = hold_carried - base | +0.49 [+0.33, +0.73] | +4.54 [+3.20, +5.76] | +0.064 [+0.048, +0.077] |
| moved = track - hold_carried | +0.72 [+0.41, +1.01] | +4.65 [+2.93, +6.50] | +0.053 [+0.036, +0.066] |
| hold, last box where it was | +0.19 [+0.06, +0.46] | +1.80 [+1.23, +2.88] | +0.044 [+0.033, +0.054] |
| moved alone | +0.68 [+0.41, +0.99] | +4.57 [+2.88, +6.38] | +0.053 [+0.036, +0.066] |
| **bar row: track - hold_last** | **+1.02 [+0.61, +1.40]** | +7.39 [+4.60, +9.89] | +0.073 [+0.049, +0.093] |
| track = both parts | +1.21 [+0.81, +1.66] | +9.19 [+6.28, +12.03] | +0.117 [+0.086, +0.141] |

**etram_tespec_s0, without the top two by recovered moved boxes (test_day_009, test_day_005; base 41.62)**

- moved = track - hold_carried: +0.63 [+0.31, +0.89]
- moved alone: +0.61 [+0.30, +0.89]
- track - hold_last: +0.81 [+0.52, +1.16]
- hold = hold_carried - base: +0.74 [+0.34, +1.33]
- track: +1.37 [+0.80, +1.91]

### (b) Concentration and per-sequence split

The hold part sits in two sequences; the moved part does not.

| Run | Part | Boxes | Recovered at IoU 0.5 | Top-2 share (boxes / recovered) | Top-5 share | Share in 005+007 | Sequences with any |
|---|---|---|---|---|---|---|---|
| LSTM | hold | 25,125 | 20,339 | 50% / 57% (005, 007) | 73% / 76% | 50% / 57% | 30 |
| LSTM | moved | 14,880 | 14,500 | 33% / 33% (009, 005) | 57% / 56% | 24% / 23% | 26 |
| TESPEC | hold | 24,785 | 19,969 | 51% / 58% (005, 007) | 74% / 77% | 51% / 58% | 30 (29 recovered) |
| TESPEC | moved | 12,586 | 12,267 | 38% / 38% (009, 005) | 66% / 65% | 19% / 18% | 26 |

Per sequence: boxes / recovered, then mAP change / recall change. Hold = hold_last arm, moved = moved-alone arm.

| Sequence | LSTM hold n | LSTM hold | LSTM moved n | LSTM moved | LSTM track mAP | TESPEC hold n | TESPEC hold | TESPEC moved n | TESPEC moved | TESPEC track mAP |
|---|---|---|---|---|---|---|---|---|---|---|
| test_day_005 | 6637 / 5906 | +6.69 / +0.237 | 2173 / 2126 | +2.42 / +0.084 | +10.34 | 7686 / 6888 | +7.54 / +0.275 | 2145 / 2069 | +1.83 / +0.083 | +10.80 |
| test_day_007 | 5980 / 5714 | +4.69 / +0.424 | 1352 / 1210 | +1.55 / +0.099 | +8.20 | 4965 / 4772 | +2.11 / +0.352 | 186 / 172 | +0.25 / +0.014 | +2.80 |
| test_day_009 | 2975 / 1719 | +0.18 / +0.054 | 2678 / 2671 | +1.20 / +0.084 | +2.18 | 2707 / 1503 | +0.13 / +0.047 | 2647 / 2639 | +1.53 / +0.083 | +2.70 |
| test_day_010 | 1503 / 1228 | +0.59 / +0.093 | 1348 / 1274 | +1.30 / +0.097 | +2.20 | 1533 / 1143 | +0.67 / +0.087 | 1380 / 1339 | +1.43 / +0.102 | +2.36 |
| test_day_013 | 1371 / 872 | +0.28 / +0.067 | 882 / 844 | +0.51 / +0.065 | +1.14 | 1556 / 1055 | +0.63 / +0.082 | 1237 / 1139 | +0.79 / +0.088 | +1.79 |
| test_night_014 | 595 / 422 | +0.80 / +0.041 | 848 / 841 | +1.35 / +0.081 | +1.89 | 653 / 454 | +0.49 / +0.044 | 872 / 830 | +1.40 / +0.080 | +1.80 |
| test_night_015 | 563 / 396 | +0.24 / +0.038 | 850 / 843 | +2.08 / +0.082 | +2.63 | 750 / 650 | +0.94 / +0.063 | 669 / 669 | +1.90 / +0.065 | +3.14 |
| test_day_006 | 738 / 507 | +0.32 / +0.045 | 648 / 628 | +0.74 / +0.055 | +1.75 | 646 / 411 | +0.07 / +0.036 | 507 / 488 | +0.62 / +0.043 | +1.26 |
| test_night_004 | 479 / 322 | +0.31 / +0.044 | 668 / 656 | +1.79 / +0.089 | +2.64 | 375 / 230 | -0.03 / +0.031 | 539 / 526 | +1.89 / +0.073 | +2.32 |
| test_night_006 | 612 / 598 | +2.75 / +0.106 | 328 / 328 | +1.11 / +0.058 | +4.07 | 204 / 193 | +0.07 / +0.034 | 189 / 189 | +0.74 / +0.033 | +0.86 |
| test_day_014 | 548 / 376 | +0.31 / +0.060 | 283 / 283 | +0.38 / +0.045 | +0.91 | 588 / 384 | +0.44 / +0.061 | 309 / 309 | +0.26 / +0.049 | +0.90 |
| test_night_010 | 262 / 127 | -0.10 / +0.018 | 511 / 510 | +2.37 / +0.070 | +2.86 | 193 / 112 | +0.13 / +0.015 | 309 / 307 | +1.12 / +0.042 | +1.28 |
| test_day_002 | 385 / 229 | -0.22 / +0.036 | 348 / 343 | +1.19 / +0.054 | +1.83 | 402 / 247 | -0.31 / +0.039 | 227 / 225 | +0.74 / +0.035 | +1.27 |
| test_night_002 | 280 / 222 | +0.30 / +0.046 | 419 / 419 | +1.06 / +0.087 | +1.68 | 250 / 187 | +0.17 / +0.039 | 279 / 279 | +0.66 / +0.058 | +1.08 |
| test_night_007 | 186 / 115 | +0.28 / +0.033 | 447 / 440 | +5.86 / +0.128 | +6.98 | 271 / 203 | +0.70 / +0.059 | 337 / 333 | +4.30 / +0.097 | +6.79 |
| test_night_011 | 370 / 272 | +0.54 / +0.035 | 200 / 200 | +0.24 / +0.026 | +0.99 | 174 / 78 | -0.60 / +0.010 | 162 / 162 | -0.34 / +0.021 | -0.63 |
| test_night_008 | 380 / 236 | +0.42 / +0.039 | 150 / 150 | +0.46 / +0.025 | +1.26 | 393 / 252 | +0.64 / +0.042 | 80 / 80 | +0.17 / +0.013 | +1.28 |
| test_night_009 | 391 / 353 | +0.52 / +0.051 | 26 / 24 | +0.00 / +0.003 | +0.45 | 542 / 484 | +0.74 / +0.070 | 83 / 83 | +0.22 / +0.012 | +0.94 |
| test_night_005 | 136 / 121 | -0.01 / +0.022 | 194 / 194 | +1.45 / +0.035 | +1.50 | 89 / 52 | -0.09 / +0.009 | 189 / 189 | +0.58 / +0.034 | +0.61 |
| test_night_013 | 128 / 83 | +0.10 / +0.011 | 108 / 108 | +0.29 / +0.015 | +0.60 | 141 / 110 | +0.13 / +0.015 | 60 / 60 | +0.08 / +0.008 | +0.25 |
| test_day_003 | 72 / 60 | +0.68 / +0.024 | 151 / 151 | +1.17 / +0.060 | +1.91 | 67 / 55 | +0.11 / +0.022 | 60 / 60 | +0.44 / +0.024 | +0.58 |
| test_night_001 | 115 / 93 | +0.16 / +0.035 | 91 / 91 | +0.16 / +0.034 | +0.57 | 130 / 105 | +0.10 / +0.039 | 14 / 14 | +0.05 / +0.005 | +0.40 |
| test_night_012 | 17 / 13 | +0.02 / +0.003 | 122 / 122 | +0.82 / +0.031 | +0.84 | 29 / 14 | -0.00 / +0.004 | 14 / 14 | +0.00 / +0.004 | +0.13 |
| test_day_011 | 127 / 127 | +0.46 / +0.034 | 0 / 0 | +0.00 / +0.000 | +0.20 | 155 / 154 | +0.56 / +0.041 | 16 / 16 | +0.12 / +0.004 | +0.47 |
| test_night_003 | 80 / 63 | +0.43 / +0.036 | 32 / 32 | +0.10 / +0.018 | +0.52 | 52 / 26 | +0.23 / +0.015 | 61 / 61 | +0.10 / +0.034 | +0.35 |
| test_day_001 | 59 / 50 | +0.11 / +0.016 | 6 / 6 | -0.02 / +0.002 | +0.11 | 54 / 54 | +0.48 / +0.018 | 0 / 0 | +0.00 / +0.000 | +0.48 |
| test_day_015 | 56 / 55 | +0.18 / +0.014 | 0 / 0 | -0.00 / +0.000 | +0.41 | 115 / 112 | +0.18 / +0.028 | 0 / 0 | +0.00 / +0.000 | +0.18 |
| test_day_008 | 36 / 26 | +0.24 / +0.050 | 17 / 6 | +0.04 / +0.011 | +0.39 | 32 / 18 | +0.22 / +0.034 | 15 / 15 | +0.58 / +0.029 | +1.00 |
| test_day_012 | 28 / 28 | +1.01 / +0.035 | 0 / 0 | +0.00 / +0.000 | +1.01 | 25 / 23 | +1.22 / +0.028 | 0 / 0 | +0.00 / +0.000 | +1.37 |
| test_day_004 | 16 / 6 | -0.71 / +0.017 | 0 / 0 | +0.00 / +0.000 | -0.18 | 8 / 0 | -0.66 / +0.000 | 0 / 0 | +0.00 / +0.000 | -0.18 |

### (c) Time since last hit

Boxes of each part (share; how many become hits at IoU 0.5).

| Run | Part | <1 s | 1-3 s | 3-10 s | 10-30 s | >30 s |
|---|---|---|---|---|---|---|
| LSTM | hold | 12,476 (50%; 9,137) | 3,770 (15%; 3,270) | 5,289 (21%; 4,900) | 3,590 (14%; 3,032) | 0 |
| LSTM | hold, without 005/007 | 9,640 (77%) | 1,454 (12%) | 968 (8%) | 446 (4%) | 0 |
| LSTM | moved | 4,513 (30%; 4,456) | 4,634 (31%; 4,539) | 3,590 (24%; 3,497) | 1,561 (10%; 1,426) | 582 (4%; 582) |
| LSTM | moved, without 005/007 | 4,070 (36%) | 3,960 (35%) | 2,536 (22%) | 207 (2%) | 582 (5%) |
| TESPEC | hold | 13,467 (54%; 10,245) | 3,691 (15%; 3,143) | 4,349 (18%; 3,860) | 2,289 (9%; 1,732) | 989 (4%; 989) |
| TESPEC | hold, without 005/007 | 10,123 (83%) | 1,263 (10%) | 495 (4%) | 253 (2%) | 0 |
| TESPEC | moved | 4,009 (32%; 3,954) | 4,069 (32%; 3,953) | 2,894 (23%; 2,751) | 856 (7%; 851) | 758 (6%; 758) |
| TESPEC | moved, without 005/007 | 3,600 (35%) | 3,467 (34%) | 2,167 (21%) | 263 (3%) | 758 (7%) |

Outside the two heavy sequences the hold boxes are short gaps: 77-83% are under 1 s.

### (d) GT-free floor: ByteTrack-style re-emission

The best config recovers 14-16% of the perfect-tracker ceiling, and almost none of its recall.

Grid: velocity gain {0, 0.5, 1} x max_age {5, 10, 20, 60} x confidence decay {1, 0.98, 0.95, 0.9}, 48 configs, best picked on the test set.

| Run | Best config | mAP change | AP50 change | Recall change | mAP change without 005/007 | Share of track ceiling | Precision at >= 0.3 |
|---|---|---|---|---|---|---|---|
| LSTM | gain 0, max_age 60, decay 0.9 | +0.49 [+0.25, +0.75] | +1.08 [+0.77, +2.12] | +0.005 [+0.004, +0.006] | +0.31 [+0.20, +0.38] | 16% of +3.10 | 0.180 (1,171 of 6,499) |
| TESPEC | gain 0.5, max_age 60, decay 0.9 | +0.32 [+0.14, +0.44] | +0.80 [+0.46, +1.47] | +0.005 [+0.005, +0.006] | +0.16 [+0.11, +0.32] | 14% of +2.33 | 0.248 (1,222 of 4,921) |

At any confidence the precision of the best configs is 0.066 (LSTM) and 0.081 (TESPEC).

Best per velocity gain (all at max_age 60, decay 0.9):

| Run | Gain 0 | Gain 0.5 | Gain 1 |
|---|---|---|---|
| LSTM | +0.49 [+0.25, +0.75] | +0.48 [+0.26, +0.67] | +0.41 [+0.25, +0.56] |
| TESPEC | +0.29 [+0.12, +0.47] | +0.32 [+0.14, +0.44] | +0.30 [+0.12, +0.39] |

Velocity does not matter at the mAP level. The reviewer's concern that the floor is understated on stationary objects is not borne out.

Grid excerpt: mAP change / AP50 change / recall change / precision at >= 0.3 (scored boxes at >= 0.3). Gain 0.5 and decays 0.98/0.95 are in the JSON.

| Gain | max_age | Decay | LSTM | TESPEC |
|---|---|---|---|---|
| 0 | 5 | 1 | +0.00 / -0.19 / +0.016 / 0.268 (13,381) | -0.06 / -0.21 / +0.017 / 0.265 (14,979) |
| 0 | 5 | 0.9 | +0.07 / -0.05 / +0.005 / 0.254 (4,405) | -0.00 / -0.08 / +0.005 / 0.250 (4,595) |
| 0 | 10 | 1 | -0.07 / -0.15 / +0.023 / 0.211 (24,616) | -0.12 / -0.51 / +0.025 / 0.211 (26,853) |
| 0 | 10 | 0.9 | +0.10 / +0.23 / +0.005 / 0.225 (5,106) | +0.04 / -0.12 / +0.005 / 0.225 (5,212) |
| 0 | 20 | 1 | -0.18 / -0.69 / +0.031 / 0.156 (45,357) | -0.24 / -0.81 / +0.034 / 0.160 (48,317) |
| 0 | 20 | 0.9 | +0.22 / +0.21 / +0.005 / 0.216 (5,323) | +0.16 / +0.16 / +0.005 / 0.219 (5,397) |
| 0 | 60 | 1 | -1.27 / -2.73 / +0.049 / 0.086 (127,820) | -1.46 / -3.35 / +0.049 / 0.085 (132,673) |
| 0 | 60 | 0.9 | +0.49 / +1.08 / +0.005 / 0.180 (6,499) | +0.29 / +0.69 / +0.005 / 0.183 (6,594) |
| 1 | 5 | 1 | +0.05 / -0.10 / +0.016 / 0.286 (12,742) | +0.00 / -0.15 / +0.017 / 0.275 (14,446) |
| 1 | 5 | 0.9 | +0.08 / -0.03 / +0.005 / 0.291 (3,973) | +0.04 / -0.06 / +0.005 / 0.281 (4,266) |
| 1 | 10 | 1 | +0.05 / +0.10 / +0.023 / 0.243 (21,704) | -0.04 / -0.33 / +0.025 / 0.233 (24,185) |
| 1 | 10 | 0.9 | +0.11 / +0.27 / +0.005 / 0.278 (4,264) | +0.05 / -0.09 / +0.005 / 0.270 (4,571) |
| 1 | 20 | 1 | +0.08 / -0.12 / +0.031 / 0.201 (35,264) | -0.03 / -0.33 / +0.033 / 0.197 (38,391) |
| 1 | 20 | 0.9 | +0.23 / +0.26 / +0.005 / 0.277 (4,316) | +0.18 / +0.21 / +0.005 / 0.268 (4,652) |
| 1 | 60 | 1 | -0.01 / +0.10 / +0.043 / 0.140 (70,298) | -0.23 / -0.59 / +0.045 / 0.135 (75,452) |
| 1 | 60 | 0.9 | +0.41 / +1.21 / +0.005 / 0.275 (4,406) | +0.30 / +0.82 / +0.006 / 0.268 (4,688) |

- **Recall and mAP trade off.** Configs that buy recall (decay 1: up to +0.049) buy no mAP (at best +0.08 on LSTM, +0.00 on TESPEC).
- **The mAP-best configs barely change recall.** At decay 0.9 almost all re-emitted boxes fall under 0.3 (recall +0.005), so the gain comes from boxes added to the low-confidence tail.
- **Coasted boxes are mostly wrong.** With gain 1, decay 1, precision at >= 0.3 is 0.08-0.16 for coasted boxes and about 0.36 for raised sub-threshold detections.

### (e) Event-gated hold: where the loss comes from

The loss is almost entirely boxes held after the object's GT track has ended.

| Class of re-emitted box | LSTM emitted / raised / both (share; mean conf) | TESPEC emitted / raised / both (share; mean conf) |
|---|---|---|
| correct | 1,589 / 767 / 2,356 (10.5%; 0.34) | 1,676 / 1,392 / 3,068 (13.8%; 0.33) |
| duplicate | 492 / 4 / 496 (2.2%; 0.61) | 195 / 58 / 253 (1.1%; 0.60) |
| false from birth | 4,491 / 721 / 5,212 (23.1%; 0.38) | 3,588 / 1,593 / 5,181 (23.4%; 0.38) |
| stale, GT track has no box now | 12,095 / 575 / 12,670 (56.3%; 0.58) | 11,001 / 1,029 / 12,030 (54.3%; 0.54) |
| stale, object moved (IoU < 0.5) | 1,306 / 253 / 1,559 (6.9%; 0.36) | 990 / 291 / 1,281 (5.8%; 0.33) |
| unscored (frame without evaluated GT) | 228 (1.0%) | 359 (1.6%) |
| precision at >= 0.3 | 0.106 (2,356 of 22,293) | 0.141 (3,068 of 21,813) |

Every "GT track has no box now" box sits after that track's last label (12,670 of 12,670; 12,030 of 12,030).

Delete-class mAP on all 30 sequences ("returned" = change against the full hold):

| Arm | LSTM mAP | LSTM vs base | LSTM returned | TESPEC mAP | TESPEC vs base | TESPEC returned |
|---|---|---|---|---|---|---|
| hold | 35.46 | -1.00 [-1.71, -0.37] | | 37.83 | -0.56 [-1.17, -0.07] | |
| hold - false from birth | 35.51 | -0.95 [-1.65, -0.32] | +0.05 [+0.02, +0.10] | 37.92 | -0.48 [-1.08, +0.00] | +0.09 [+0.03, +0.16] |
| hold - stale (both) | 36.57 | +0.12 [-0.04, +0.38] | +1.12 [+0.56, +1.80] | 38.53 | +0.14 [-0.18, +0.49] | +0.70 [+0.33, +1.15] |
| hold - stale, track ended | 36.56 | +0.10 [-0.06, +0.36] | +1.10 [+0.55, +1.78] | 38.52 | +0.12 [-0.19, +0.47] | +0.68 [+0.32, +1.14] |
| hold - stale, moved | 35.47 | -0.98 [-1.70, -0.35] | +0.02 [+0.01, +0.03] | 37.84 | -0.55 [-1.16, -0.04] | +0.01 [+0.00, +0.02] |
| hold - duplicate | 35.47 | -0.99 [-1.68, -0.35] | +0.01 [-0.00, +0.07] | 37.87 | -0.53 [-1.13, -0.04] | +0.03 [+0.00, +0.11] |
| hold - all wrong classes | 36.65 | +0.19 [+0.05, +0.44] | +1.19 [+0.65, +1.88] | 38.66 | +0.26 [+0.01, +0.59] | +0.83 [+0.44, +1.29] |
| hold - correct | 35.26 | -1.19 [-1.86, -0.64] | -0.19 [-0.42, -0.05] | 37.58 | -0.81 [-1.27, -0.43] | -0.25 [-0.56, -0.01] |

Without test_day_005/007:
- **LSTM:** hold -1.24 [-2.04, -0.62]; deleting stale returns +1.31 [+0.68, +2.12]; hold with only correct boxes +0.15 [+0.01, +0.27].
- **TESPEC:** hold -0.84 [-1.38, -0.46]; deleting stale returns +0.74 [+0.36, +1.27]; hold with only correct boxes +0.03 [+0.00, +0.11].

Even with every wrong box removed by an oracle, the event-gated hold is worth +0.19 (LSTM) and +0.26 (TESPEC) mAP.

### (f) Moved stratum, tube vs fixed box (the LATR line; added in this step, not independently reviewed)

Every arm acts on the same moved-part boxes with the same confidences.

| Run | Arm | Boxes acted on | Stratum hits | Stratum recall | Recall over all boxes | Not a hit |
|---|---|---|---|---|---|---|
| LSTM | fixed (last detection box) | 14,880 | 2,309 | 0.155 | +0.0111 | 12,345 |
| LSTM | causal velocity, 0.25 s | 14,880 | 2,942 | 0.198 | +0.0139 | 11,709 |
| LSTM | causal velocity, 0.5 s | 14,880 | 3,469 | 0.233 | +0.0160 | 11,239 |
| LSTM | causal velocity, 1 s | 14,880 | 3,776 | 0.254 | +0.0176 | 10,881 |
| LSTM | GT-motion carry (oracle) | 14,880 | 14,500 | 0.974 | +0.0644 | 212 |
| TESPEC | fixed | 12,586 | 2,015 | 0.160 | +0.0094 | 10,447 |
| TESPEC | causal velocity, 0.25 s | 12,586 | 2,905 | 0.231 | +0.0133 | 9,564 |
| TESPEC | causal velocity, 0.5 s | 12,586 | 3,290 | 0.261 | +0.0153 | 9,110 |
| TESPEC | causal velocity, 1 s | 12,586 | 3,438 | 0.273 | +0.0158 | 8,997 |
| TESPEC | GT-motion carry (oracle) | 12,586 | 12,267 | 0.975 | +0.0543 | 229 |

| Run | Stratum share of boxes | Tube (1 s) - fixed, stratum recall | Tube - fixed, all boxes | Oracle - fixed, stratum | Causal share of oracle lift |
|---|---|---|---|---|---|
| LSTM, all | 6.5% | +0.099 [+0.057, +0.164] | +0.0064 [+0.0037, +0.0098] | +0.819 | 12% [7%, 20%] |
| LSTM, without 005/007 | 6.0% | +0.121 [+0.071, +0.194] | +0.0070 [+0.0041, +0.0111] | +0.830 | 15% [8%, 23%] |
| TESPEC, all | 5.5% | +0.113 [+0.077, +0.178] | +0.0064 [+0.0040, +0.0090] | +0.815 | 14% [9%, 22%] |
| TESPEC, without 005/007 | 5.4% | +0.118 [+0.075, +0.195] | +0.0064 [+0.0041, +0.0094] | +0.816 | 14% [9%, 25%] |

Even at gaps under 1 s the causal carry recovers 1,725 of the oracle's 4,456 hits on LSTM (fixed box: 852).

**Bars**

- FAIL: Cell C kill bar on etram_lstm_s0: moved part outside test_day_005/007 must reach +1.5 mAP, otherwise cell C is killed -> +1.18 mAP [+0.83, +1.50] on the bar's definition (track - hold_last, an upper bound on the moved part). Consistent definitions: track - hold_carried +0.82 [+0.62, +1.14]; moved alone +0.89 [+0.61, +1.13]. All three under +1.5. The whole moved part on all 30 sequences reproduces at +1.63 [+1.05, +2.24].
- FAIL: Cell C kill bar rerun on TESPEC detections (etram_tespec_s0): same +1.5 mAP threshold -> +1.02 mAP [+0.61, +1.40] on the bar's definition; track - hold_carried +0.72 [+0.41, +1.01]; moved alone +0.68 [+0.41, +0.99]. All three under +1.5. Whole moved part on all sequences +1.09 [+0.69, +1.65].
- PASS: Split of the +3.09 reproduced before splitting (reference check) -> LSTM: base 36.4552, perfect tracker 39.5521, +3.0969 mAP, 32,529 boxes added, identical to the stored file. Event-gated hold 35.4555 (-0.9997), 20,179 emitted, identical. TESPEC: +2.33 against the stored +2.34 (within the 0.01 check). Checks 48/48 and 45/45 OK.
- PASS: Moved half concentration (section 2.1 risk line: if it sits in two sequences the pool is gone; no numeric threshold fixed) -> Top two sequences (test_day_009, test_day_005) hold 33% of recovered moved boxes on LSTM and 38% on TESPEC; top five 56% and 65%; test_day_005/007 hold 23% and 18%; 26 of 30 sequences have moved boxes. The hold half is 57-58% in its top two. The moved half is spread out, so it fails on size, not on concentration.
- PASS: LATR stratum line, condition 1: found-moved-lost boxes are at least 3% of boxes -> 6.5% of evaluated GT boxes on LSTM (14,880 of 227,704), 5.5% on TESPEC (12,586); 6.0% and 5.4% without test_day_005/007.
- NOT-MEASURABLE: LATR stratum line, condition 2: tube vs fixed box gives at least +0.05 recall at matched false positives -> Within the stratum: +0.099 [+0.057, +0.164] (LSTM), +0.113 [+0.077, +0.178] (TESPEC). Over all boxes: +0.0064 [+0.0037, +0.0098] and +0.0064 [+0.0040, +0.0090]. The bar does not say which recall it means, and the arms are matched on re-emitted box count and confidence, not on false positives. Over the stratum it clears +0.05; over all boxes it does not.
- FAIL: LATR stratum line, condition 3: causal velocity keeps at least half of the oracle (GT-motion) lift -> 12% [7%, 20%] on LSTM and 14% [9%, 22%] on TESPEC (best of three velocity windows, picked on test; 15% and 14% without the heavy sequences). Stratum recall: fixed 0.155 / 0.160, causal 0.254 / 0.273, GT motion 0.974 / 0.975.
- FAIL: LATR stratum line overall (all three conditions required for it to become an ECPC arm) -> Condition 3 fails on both detectors, so the line fails whichever way condition 2 is read. Measured with a simple endpoint-difference velocity and a fixed box size.
- NOT-MEASURABLE: Tuned ByteTrack / OC-SORT re-emission as the GT-free floor (deliverable; Part 3 fixes no threshold for it) -> Best of 48 ByteTrack-style configs: +0.49 mAP [+0.25, +0.75] on LSTM (16% of +3.10; recall +0.005; precision at 0.3 of 0.180) and +0.32 [+0.14, +0.44] on TESPEC (14% of +2.33; precision 0.248). Without test_day_005/007: +0.31 [+0.20, +0.38] and +0.16 [+0.11, +0.32]. No OC-SORT variant was run.
- NOT-MEASURABLE: Decomposition of the event-gated hold's -1.0 mAP into false-from-birth, stale and duplicate boxes (deliverable; no threshold) -> LSTM hold -1.00 [-1.71, -0.37]: deleting stale boxes returns +1.12 [+0.56, +1.80] (track-ended +1.10, moved +0.02), false-from-birth +0.05 [+0.02, +0.10], duplicate +0.01 [-0.00, +0.07]. Counts: stale track-ended 12,670, false-from-birth 5,212, stale moved 1,559, duplicate 496, correct 2,356. TESPEC hold -0.56 [-1.17, -0.07]: stale +0.70 [+0.33, +1.15], false-from-birth +0.09, duplicate +0.03.
- NOT-MEASURABLE: ECPC section 2.1 pass bars that read this measurement (precision at least +10 points over the constant-velocity coast and the Kugele-style hold; at least +0.5 mAP without the two heavy sequences) -> These belong to step 4, which Part 3 runs only if step 2 passes; step 2 failed. Baselines for them, at confidence >= 0.3: event-gated hold precision 0.106 (LSTM) and 0.141 (TESPEC); constant-velocity coast 0.140 to 0.286 (LSTM) and 0.135 to 0.275 (TESPEC) for max_age 60 to 5 at decay 1; best-mAP coast 0.180 and 0.248. The whole perfect-tracker ceiling without the heavy sequences is +1.57 [+1.19, +1.84] and +1.21 [+0.81, +1.66].

**Caveats.** **Bar reading**
- The bar's definition (track - hold_last) overstates the moved part. On LSTM its interval ends at +1.499, just under +1.5; on the same 28 sequences with different resampling draws it reads [+0.83, +1.53]. The point estimate and both consistent definitions are clearly under the bar on both detectors.
- One checkpoint per detector (seed 0). The three-seed eTraM runs of Part 3 step 3 are not part of this measurement.
- The ceiling arms use GT identity and GT motion. They are upper bounds, not methods.

**Stored detections**
- eTraM detections are stored from confidence 0.1. The tracker and the oracle's "raise" rule can only use boxes at or above that floor, and the precision-recall tail below 0.1 is missing from every arm.
- This probably flatters the floor in (d). The mAP-best configs use decay 0.9, which pushes most re-emitted boxes under 0.3, so recall moves by only +0.005. Configs that keep confidence (decay 1) gain at most +0.08 mAP on LSTM and +0.00 on TESPEC. A re-dump at a 0.001 floor would be needed to tell how much of the +0.49 / +0.32 is tail filling.

**Tracker floor (d)**
- The best config is picked on the test set, so the floor is generous.
- It is ByteTrack-style only. No OC-SORT variant and no Kalman or long-window velocity were run. The velocity is a smoothed one-step centre difference, tuned only through a gain of 0, 0.5 or 1.
- Detections under the evaluation's size filter are not tracked.

**Hold decomposition (e)**
- The hold's settings (10 s, release at 0.10) were chosen on LSTM. The TESPEC hold has no earlier reference; only the equality of the tagged re-implementation with etram_hold.held_conf was checked there (three sequences).
- Every "GT track has no box now" box lies after its track's last label. I did not check whether the object really left or the labels simply end.
- 228 (LSTM) and 359 (TESPEC) re-emitted boxes fall on frames without evaluated GT and are unscored.

**Moved stratum line (f)**
- I added this arm in this step, and the independent review did not cover it. Its only check is that the zero-velocity arm equals hold_oracle.oracle(det) on three sequences.
- Arms are matched on box count and confidence, not on false positives. The velocity is an endpoint difference over at most 1 s of the track's matched detections, with identity from GT and box size fixed. The window is picked on test.

**Review fixes**
- All seven review items were applied; none was rejected outright.
- The floor item was applied only in part: the velocity gain grid and deletion of unconfirmed tracks after two missed steps are in, the Kalman velocity and unfiltered tracker input are not.
- The stale reference-check JSON was regenerated with the current script (job 8926510) and now carries is_verdict false. The verdict comes only from the two tracker_split_etram_*_s0.json files.

**Other**
- Small sequences give noisy per-sequence mAP changes (test_day_004 has 344 boxes).
- Recall under an oracle arm is computed after the evaluation filter, so the track arm reads 0.930 against the earlier 0.931.
- The 1 Mpx run was only smoke-tested (4 sequences, job 8926234) to exercise the new code; it is not part of Measurement 2.
- Full runs used 2 CPUs each because the per-user CPU and memory caps were full; each took about 2 h 5 min at 2.8 GB.
- The arXiv question in the user request is not part of this step and was not touched.
- Nothing was committed. The only code file touched is tracker_split.py in the worktree hosts dir.

**Fixes applied.** All in /fs/nexus-scratch/tuxunlu/git/event-based-deraining/.claude/worktrees/event-extent-check/adaptive_perception/hosts/tracker_split.py. Re-smoked on Slurm after the changes: 8926232 (eTraM, 3 sequences, 9/9 checks), 8926233 (TESPEC, 4 sequences including the heavy two, 10/10), 8926234 (1 Mpx, 4 sequences, 3/3).

1. **Bar row (wrong number): applied.**
   - The bar is still read on track - hold_last, the definition behind the +1.63.
   - "track - hold_carried" and "moved alone" are now printed with intervals in every pass, and bar["robust"] records whether all three fall on the same side of +1.5.
   - hold_carried and moved were added to the --ref-only arms.
   - The docstring states that the bar row is an upper bound and gives the consistent split.

2. **Tracker precision convention (wrong number): applied.**
   - tally() now also counts each class restricted to confidence >= 0.3 and reports precision at that convention next to the any-confidence value.
   - Both are printed in the (d) table and the (e) summary.
   - On the full runs the "correct" count at 0.3 matches the recall gain at decay 1.

3. **Floor understated on stationary objects (minor): applied in part.**
   - Added a velocity gain to the grid (0, 0.5, 1; 0 means the box stays), with the best config reported overall and per gain with intervals.
   - Unconfirmed tracks are now dropped after two missed steps.
   - Not done: Kalman or long-window velocity, and tracking the detections under the size filter. The gain grid answers the concern: gain 0 and gain 1 differ by under 0.1 mAP.

4. **Stale reference-check JSON (minor): applied.** The --ref-only job was re-run with the current file (8926510, 45/45 checks); the JSON now has is_verdict false, ref_only true and all three definitions.

5. **Hard-coded LSTM numbers in labels and JSON keys (minor): applied.** The numbers were removed and the ceiling check is named with the run.

6. **Crash guards: applied.** cv_tracker no longer indexes an empty GT track array, and the AP assert is skipped when the evaluation returns nothing.

7. **Bootstrap size and top-2 ranking (minor): applied.** Full runs used --n-boot 1000. The top-2 subsets now rank by recovered boxes; the ranking by all boxes of the part is stored next to it (same two sequences either way on both runs).

**Added beyond the review:** part (f), the moved-stratum tube vs fixed-box line (the LATR line of Part 3 step 2), so that its bar could be scored. Per-detection matches of non-best tracker configs are freed during the grid to bound memory.

---

# Measurement 3: never-detected cause split on 1 Mpx (full test split)

Both runs cover 120/120 sequences and 329,006 evaluated boxes. Matching is confidence 0.3, IoU 0.5, same class. All eight reference checks per run reproduce the stored ledger and the `onempx_misses` border cell exactly.

**Verdict for cell D:**
- **Lane head: closed.** The odds ratio, the pair-velocity step and the pool all fail, on both detectors and under every definition tried.
- **Realistic-box ceiling: clears +1.5 mAP.** +3.54 [2.94, 4.19] on TESPEC and +4.19 [3.48, 4.90] on RVT-B, so this bar does not close the cell.
- **Residual-spectrum gate: runs, but the verdict depends on a definition.** It passes under two treatments of the 16-24 px size bin and fails under the third.
- **Free rival (NMS 0.65 / Soft-NMS): not measurable.** The stored detections are post-NMS.

## Base

| | TESPEC | RVT-B |
|---|---|---|
| Base mAP / AP50 | 51.42 / 82.71 | 48.59 / 79.23 |
| Recall at 0.3 | 0.831 | 0.804 |
| Never-detected boxes | 33,429 (10.2% of boxes) | 38,358 (11.7%) |
| ... track detected later / track never detected | 16,149 / 17,280 | 18,358 / 20,000 |
| No stored same-class box at IoU >= 0.5 at any confidence | 13,489 (40.4% of never) | 18,637 (48.6%) |
| Sub-0.3 box already on the object (raised, not added, in the ceilings) | 15,593 | 15,409 |
| Matched by a >= 0.3 detection that the evaluation size filter removes | 2,774 (8.3%) | 2,660 (6.9%) |
| Median TP confidence / median first-hit confidence | 0.877 / 0.666 | 0.898 / 0.691 |
| Stored confidence floor | 0.001 | 0.001 |

## (a) Strata of the never-detected boxes

Share = share of the never-detected pool, with a per-sequence 95% interval. Rate = never-detected boxes / boxes of the stratum. dmAP = mAP change with the GT box inserted for that stratum only (ledger oracle d; point estimates, not additive). Where two box counts are given they are TESPEC / RVT-B.

| Group | Stratum | Boxes | TESPEC never | share % [95% CI] | rate % | dmAP | RVT-B never | share % [95% CI] | rate % | dmAP |
|---|---|---|---|---|---|---|---|---|---|---|
| all | all | 329,006 | 33,429 | 100 | 10.2 | +5.88 | 38,358 | 100 | 11.7 | +7.57 |
| track | detected later | 311,726 / 309,006 | 16,149 | 48.3 [41.5, 55.2] | 5.2 | +2.30 | 18,358 | 47.9 [43.0, 52.8] | 5.9 | +2.93 |
| track | never detected | 17,280 / 20,000 | 17,280 | 51.7 [45.0, 58.5] | 100 | +3.60 | 20,000 | 52.1 [47.2, 56.8] | 100 | +4.70 |
| size | 16-32 | 122,237 | 20,045 | 60.0 [51.8, 68.0] | 16.4 | +3.77 | 24,006 | 62.6 [55.1, 69.7] | 19.6 | +5.17 |
| size | 32-64 | 104,308 | 6,432 | 19.2 [16.1, 23.0] | 6.2 | +1.14 | 7,310 | 19.1 [16.1, 22.2] | 7.0 | +1.30 |
| size | 64-128 | 63,565 | 4,670 | 14.0 [8.3, 19.9] | 7.3 | +0.60 | 4,469 | 11.7 [7.2, 16.4] | 7.0 | +0.69 |
| size | >=128 | 38,896 | 2,282 | 6.8 [2.7, 11.7] | 5.9 | +0.34 | 2,573 | 6.7 [2.1, 12.8] | 6.6 | +0.42 |
| class | pedestrian | 98,503 | 13,760 | 41.2 [32.5, 49.1] | 14.0 | +2.05 | 16,221 | 42.3 [33.6, 50.3] | 16.5 | +2.85 |
| class | two-wheeler | 22,085 | 2,989 | 8.9 [6.8, 11.3] | 13.5 | +2.45 | 3,340 | 8.7 [6.5, 11.2] | 15.1 | +2.96 |
| class | car | 208,418 | 16,680 | 49.9 [40.8, 59.2] | 8.0 | +1.38 | 18,797 | 49.0 [40.1, 58.9] | 9.0 | +1.77 |
| track length | 1 label | 1,829 | 1,119 | 3.3 [2.8, 4.0] | 61.2 | +0.26 | 1,163 | 3.0 [2.5, 3.5] | 63.6 | +0.33 |
| track length | 2 labels | 2,517 | 1,340 | 4.0 [3.4, 4.8] | 53.2 | +0.23 | 1,390 | 3.6 [3.1, 4.2] | 55.2 | +0.29 |
| track length | 3-5 | 9,444 | 3,569 | 10.7 [9.0, 12.5] | 37.8 | +0.64 | 3,820 | 10.0 [8.6, 11.4] | 40.4 | +0.76 |
| track length | 6-10 | 18,607 | 4,540 | 13.6 [11.4, 15.8] | 24.4 | +0.78 | 5,389 | 14.0 [12.1, 16.0] | 29.0 | +1.05 |
| track length | 11-30 | 74,164 | 9,418 | 28.2 [23.7, 32.2] | 12.7 | +1.59 | 11,271 | 29.4 [25.5, 32.8] | 15.2 | +2.05 |
| track length | >30 | 222,445 | 13,443 | 40.2 [32.2, 48.2] | 6.0 | +2.36 | 15,325 | 40.0 [32.8, 47.0] | 6.9 | +3.17 |
| truncation | touches the frame edge | 50,553 | 4,890 | 14.6 [11.0, 18.5] | 9.7 | +0.93 | 5,064 | 13.2 [10.1, 16.8] | 10.0 | +1.13 |
| truncation | inside | 278,453 | 28,539 | 85.4 [81.6, 89.0] | 10.2 | +4.96 | 33,294 | 86.8 [83.2, 90.0] | 12.0 | +6.42 |
| crowd, loose (IoU > 0 or centre < 1 box size) | crowded | 241,299 | 23,933 | 71.6 [66.2, 76.4] | 9.9 | +4.00 | 27,728 | 72.3 [67.6, 76.3] | 11.5 | +5.21 |
| crowd, loose | alone | 87,707 | 9,496 | 28.4 [23.4, 33.5] | 10.8 | +1.87 | 10,630 | 27.7 [23.3, 32.3] | 12.1 | +2.43 |
| crowd, strict (IoU >= 0.2 or >= 30% covered) | crowded | 92,491 | 12,709 | 38.0 [32.8, 43.3] | 13.7 | +2.06 | 14,580 | 38.0 [33.3, 43.1] | 15.8 | +2.60 |
| crowd, strict | alone | 236,515 | 20,720 | 62.0 [57.1, 67.0] | 8.8 | +3.83 | 23,778 | 62.0 [57.3, 66.8] | 10.1 | +4.97 |
| overlapped by a detected object | yes | 163,006 / 160,124 | 14,219 | 42.5 [36.8, 48.4] | 8.7 | +2.17 | 15,617 | 40.7 [35.6, 45.9] | 9.8 | +2.56 |
| overlapped by a detected object | no | 166,000 / 168,882 | 19,210 | 57.5 [52.1, 63.0] | 11.6 | +3.71 | 22,741 | 59.3 [54.2, 64.3] | 13.5 | +5.03 |
| detection under the size filter | yes | 4,526 / 4,336 | 2,774 | 8.3 [6.4, 10.7] | 61.3 | +0.68 | 2,660 | 6.9 [5.6, 8.6] | 61.3 | +0.70 |
| event level (census excess) | silent | 42,172 | 8,660 | 25.9 [17.1, 35.5] | 20.5 | +1.25 | 9,029 | 23.5 [15.3, 32.5] | 21.4 | +1.70 |
| event level | faint | 32,487 | 3,358 | 10.0 [8.0, 12.2] | 10.3 | +0.69 | 3,791 | 9.9 [7.7, 12.3] | 11.7 | +0.92 |
| event level | visible | 254,347 | 21,411 | 64.0 [55.3, 73.5] | 8.4 | +3.90 | 25,538 | 66.6 [58.1, 75.1] | 10.0 | +5.02 |
| track age | <0.5 s | 63,933 | 18,409 | 55.1 [48.0, 62.2] | 28.8 | +3.22 | 20,673 | 53.9 [48.1, 59.8] | 32.3 | +3.92 |
| track age | 0.5-2 s | 94,100 | 7,425 | 22.2 [19.2, 25.0] | 7.9 | +1.42 | 9,382 | 24.5 [22.0, 26.5] | 10.0 | +1.98 |
| track age | 2-5 s | 64,169 | 2,951 | 8.8 [7.0, 10.6] | 4.6 | +0.56 | 3,557 | 9.3 [7.5, 11.0] | 5.5 | +0.82 |
| track age | 5-15 s | 54,739 | 2,671 | 8.0 [4.7, 11.5] | 4.9 | +0.43 | 2,919 | 7.6 [4.8, 10.6] | 5.3 | +0.65 |
| track age | >=15 s | 52,065 | 1,973 | 5.9 [1.3, 11.5] | 3.8 | +0.22 | 1,827 | 4.8 [0.9, 9.3] | 3.5 | +0.27 |
| stored counts in the box | <= 1 (about < 5 sensor events) | 8,312 | 2,722 | 8.1 [4.9, 11.8] | 32.7 | +0.42 | 2,736 | 7.1 [4.2, 10.5] | 32.9 | +0.61 |
| stored counts in the box | 2-4 (about 5-20 sensor events) | 3,893 | 1,086 | 3.2 [1.9, 4.6] | 27.9 | +0.17 | 1,178 | 3.1 [1.8, 4.4] | 30.3 | +0.25 |
| stored counts in the box | >= 5 | 316,801 | 29,621 | 88.6 [83.8, 93.0] | 9.4 | +5.27 | 34,444 | 89.8 [85.4, 93.8] | 10.9 | +6.73 |
| evidence (ledger 0.9 level) | limited | 14,668 / 28,562 | 3,662 | 11.0 [6.7, 15.5] | 25.0 | +0.69 | 6,157 | 16.1 [10.3, 22.6] | 21.6 | +1.38 |
| evidence | no 0.9 level (16-24 px), under the 0.8 level | 6,953 / 11,015 | 2,616 | 7.8 [5.2, 10.9] | 37.6 | +0.43 | 3,732 | 9.7 [7.1, 12.6] | 33.9 | +0.81 |
| evidence | no 0.9 level (16-24 px), over the 0.8 level | 49,806 / 45,744 | 10,368 | 31.0 [25.9, 36.2] | 20.8 | +1.97 | 11,187 | 29.2 [24.5, 34.1] | 24.5 | +2.35 |
| evidence | not limited | 257,579 / 243,685 | 16,783 | 50.2 [45.9, 54.4] | 6.5 | +2.77 | 17,282 | 45.1 [41.0, 49.3] | 7.1 | +3.12 |
| label-validity proxy | track <= 2 labels or <= 1 stored count | 12,648 | 5,171 | 15.5 [12.6, 18.4] | 40.9 | +0.92 | 5,281 | 13.8 [11.1, 16.4] | 41.8 | +1.17 |
| label-validity proxy | neither | 316,358 | 28,258 | 84.5 [81.5, 87.4] | 8.9 | +4.98 | 33,077 | 86.2 [83.3, 88.8] | 10.5 | +6.42 |

What the split shows:
- **Small and young.** 60-63% of the pool is 16-32 px, and 54-55% is in the first 0.5 s of the track, where the never-detected rate is 29-32%.
- **Truncation is not a cause.** Boxes at the frame edge are missed at the same rate as boxes inside (9.7% vs 10.2% TESPEC, 10.0% vs 12.0% RVT-B).
- **Loose crowding is not a cause.** It marks 72% of never-detected boxes and 74% of hits. Being overlapped by a detected object is less common among never-detected boxes (41-43%) than among hits (50-51%).
- **Strict crowding is mildly enriched.** 38% of never-detected boxes against 26% of hits.
- **Events are mostly present.** 64-67% of the pool is "visible" and 89-90% holds >= 5 stored counts.
- **About 7-8% of the pool is an evaluation artefact:** a detection >= 0.3 matches the box but falls under the evaluation size filter (worth +0.68 / +0.70 mAP).

## (b) Lane-head crowd tests

Bars: crowd share >= 30%, odds ratio >= 2, >= 50% of pairs differ by >= 1 px per 50 ms, >= 50% of overlapped misses have a detection >= 0.1 on the other box, pool >= 2% of test boxes (6,580). Odds ratios are against hit boxes; MH = Mantel-Haenszel over class x size bin.

| Run | Population, crowding | n | Crowd share % [CI] | Of hits % | OR crude [CI] | OR MH [CI] | Pairs (velocity known) | Pairs >= 1 px/50 ms % [CI] | Other box >= 0.1 % [CI] | Pool, % of test boxes [CI] | Open |
|---|---|---|---|---|---|---|---|---|---|---|---|
| TESPEC | **Proposal wording:** enough events, no stored box; strict | 11,469 | 31.4 [26.0, 37.3] | 26.0 | 1.30 [1.05, 1.63] | 1.37 [1.06, 1.80] | 3,596 (3,166) | 38.6 [30.8, 49.8] | 79.4 [70.2, 87.4] | 987 = 0.30 [0.25, 0.35] | no |
| RVT-B | same | 14,043 | 30.7 [25.8, 36.2] | 25.7 | 1.28 [1.06, 1.59] | 1.37 [1.12, 1.73] | 4,309 (3,752) | 41.3 [35.1, 48.5] | 76.6 [68.3, 83.7] | 1,277 = 0.39 [0.32, 0.47] | no |
| TESPEC | **Task-brief wording:** all never-detected; loose; pairs with IoU > 0 | 33,429 | 71.6 [66.4, 76.4] | 73.7 | 0.90 [0.71, 1.15] | 1.02 [0.82, 1.29] | 20,607 (18,591) | 29.5 [23.9, 36.6] | 73.7 [66.0, 80.3] | 4,638 = 1.41 [1.22, 1.61] | no |
| RVT-B | same | 38,358 | 72.3 [67.8, 76.3] | 73.6 | 0.93 [0.76, 1.15] | 1.09 [0.90, 1.32] | 23,409 (21,183) | 29.6 [24.5, 35.5] | 65.8 [56.1, 74.9] | 5,237 = 1.59 [1.38, 1.82] | no |
| TESPEC | all never-detected; strict | 33,429 | 38.0 [32.6, 43.0] | 26.0 | 1.75 [1.46, 2.10] | 1.91 [1.55, 2.36] | 12,709 (11,341) | 33.3 [26.7, 41.3] | 84.1 [78.8, 89.1] | 3,408 = 1.04 [0.88, 1.19] | no |
| RVT-B | same | 38,358 | 38.0 [33.1, 42.7] | 25.7 | 1.77 [1.53, 2.06] | 1.97 [1.64, 2.39] | 14,580 (13,065) | 32.5 [26.6, 39.7] | 75.3 [65.9, 84.1] | 3,805 = 1.16 [0.99, 1.32] | no |

Sensitivity of the proposal population (strict crowding):

| Variant | TESPEC n | share % | OR MH | pairs sep % | pool % | RVT-B n | share % | OR MH | pairs sep % | pool % |
|---|---|---|---|---|---|---|---|---|---|---|
| 16-24 px bin uses its 0.8 level | 10,519 | 32.2 | 1.41 | 40.2 | 0.29 | 12,221 | 30.6 | 1.35 | 46.7 | 0.37 |
| 16-24 px bin counts as not enough events | 7,768 | 32.8 | 1.38 | 38.3 | 0.20 | 8,459 | 31.6 | 1.32 | 46.2 | 0.26 |
| "no stored box" one-to-one | 11,484 | 31.4 | 1.37 | 38.8 | 0.30 | 14,053 | 30.7 | 1.37 | 41.3 | 0.39 |
| first version of "no stored box" (before the fix) | 15,806 | 29.8 | 1.30 | 37.4 | 0.40 | 18,339 | 29.2 | 1.30 | 40.1 | 0.49 |

- Median relative speed of the pairs is 0.59 / 0.72 px per 50 ms on the proposal population and 0.34 / 0.39 on all overlapping pairs.
- Of the overlapped never-detected boxes, the other box is hit at 0.3 in 64.5% / 59.3% of cases.
- GT-box ceiling of the pool itself: +0.39 / +0.49 mAP (proposal wording), +0.70 / +0.83 (task-brief wording).

## (c) Realistic-box ceiling (all never-detected boxes, bar +1.5 mAP)

Paired per-sequence bootstrap, 1,000 resamples. `jit_fp` is the headline: GT box jittered with the error of a random hit of the same size bin, at the median first-hit confidence, with false positives added until each class's precision at 0.3 equals the base.

| Arm | TESPEC mAP | dmAP [95% CI] | dAP50 [95% CI] | RVT-B mAP | dmAP [95% CI] | dAP50 [95% CI] |
|---|---|---|---|---|---|---|
| base | 51.42 | | | 48.59 | | |
| gt_all (GT box, median TP confidence; ledger d) | 57.30 | +5.88 [4.81, 7.24] | +9.21 [7.81, 11.22] | 56.17 | +7.57 [6.28, 9.13] | +11.33 [9.41, 13.36] |
| gt_cfirst (GT box, first-hit confidence) | 56.48 | +5.07 [4.24, 6.06] | +8.08 [6.91, 9.76] | 54.76 | +6.16 [5.21, 7.27] | +9.72 [8.14, 11.29] |
| jit (jittered box, no false positives) | 55.24 | +3.82 [3.18, 4.53] | +7.66 [6.44, 9.25] | 53.13 | +4.54 [3.78, 5.33] | +9.00 [7.63, 10.66] |
| **jit_fp (headline)** | **54.96** | **+3.54 [2.94, 4.19]** | +6.97 [5.87, 8.41] | **52.78** | **+4.19 [3.48, 4.90]** | +8.13 [6.88, 9.58] |
| jitfirst_fp (errors from first hits only) | 54.46 | +3.04 [2.54, 3.62] | +6.91 [5.76, 8.34] | 52.15 | +3.55 [2.96, 4.18] | +8.09 [6.81, 9.53] |
| jit_fp_csamp (confidence sampled from first hits) | 54.36 | +2.94 [2.38, 3.57] | +6.38 [5.31, 7.80] | 52.30 | +3.71 [3.04, 4.44] | +7.55 [6.32, 9.04] |
| jitkeep_fp (boxes under the size filter redrawn) | 55.18 | +3.77 [3.16, 4.45] | +7.35 [6.29, 8.88] | 53.01 | +4.41 [3.72, 5.14] | +8.79 [7.37, 10.14] |

Headline arm bookkeeping:

| | TESPEC | RVT-B |
|---|---|---|
| Boxes given (added / raised) | 33,429 (17,836 / 15,593) | 38,358 (22,949 / 15,409) |
| Jittered boxes lost to the evaluation size filter | 1,507 | 1,879 |
| New true positives | 31,922 | 36,478 |
| False positives added (not placed) | 7,976 (21) | 9,593 (10) |
| Precision at 0.3 by class, with FPs / base | 0.7409/0.7409, 0.8245/0.8245, 0.8490/0.8489 | 0.7198/0.7198, 0.8232/0.8232, 0.8571/0.8570 |
| Pooled precision at 0.3, with FPs / base | 0.8132 / 0.8148 | 0.8107 / 0.8134 |
| Jitter IoU, min / median | 0.500 / 0.834 | 0.500 / 0.832 |

Per-class dmAP of the headline arm: pedestrian +3.11 / +3.68, two-wheeler +4.69 / +5.40, car +2.82 / +3.50.

## (d) Free rival: NMS at IoU 0.65

It cannot be run from the stored files. The largest same-class IoU between stored detections of a frame is 0.4500 with zero pairs above it (2,441,817 TESPEC and 1,690,823 RVT-B detections, 70,205 frames), so the detections are post-NMS and class-aware. A re-run needs a pre-NMS dump on GPU.

Approximate bounds from what is stored:

| | TESPEC | RVT-B |
|---|---|---|
| Never-detected boxes with another object's same-class detection >= 0.3 at IoU > 0.45 to their GT box | 77 (0.23% of never [0.15, 0.33]; 0.02% of test boxes) | 55 (0.14% [0.10, 0.19]; 0.02%) |
| ... of which IoU <= 0.65 | 77 | 54 |
| Never-detected boxes whose GT overlaps a same-class hit GT at IoU > 0.45 | 3 | 5 |
| Localisation near-misses (unmatched detection >= 0.3 at IoU 0.45-0.5) | 876 (2.6% of never) | 899 (2.3%) |
| Evaluated boxes with a same-class label at IoU > 0.45 (largest 0.593) | 94 | 94 |

## (e) Label-validity proxy

Share of never-detected boxes, with a per-sequence 95% interval; the same share among hits for comparison.

| Proxy | TESPEC n | share % [CI] | hits % | RVT-B n | share % [CI] | hits % |
|---|---|---|---|---|---|---|
| Track <= 2 labels | 2,459 | 7.4 [6.2, 8.7] | 0.6 | 2,553 | 6.7 [5.7, 7.7] | 0.6 |
| <= 1 stored count (about < 5 sensor events) | 2,722 | 8.1 [4.8, 11.8] | 1.7 | 2,736 | 7.1 [4.3, 10.4] | 1.5 |
| Zero stored counts | 1,998 | 6.0 [3.5, 8.8] | 1.2 | 1,971 | 5.1 [2.9, 7.7] | 1.0 |
| **Either (headline)** | **5,171** | **15.5 [12.5, 18.8]** | 2.3 | **5,281** | **13.8 [11.2, 16.8]** | 2.1 |
| ... among boxes of tracks never detected | 3,321 | 19.2 [16.1, 22.3] | | 3,451 | 17.3 [15.0, 19.8] | |
| ... among boxes of tracks detected later | 1,850 | 11.5 [6.2, 16.4] | | 1,830 | 10.0 [5.2, 15.0] | |
| < 5 stored counts (about < 20 sensor events) | 3,808 | 11.4 [6.9, 16.3] | 2.5 | 3,914 | 10.2 [6.0, 14.7] | 2.2 |
| Track <= 2 labels or < 5 stored counts (first version) | 6,252 | 18.7 [14.8, 23.0] | 3.1 | 6,454 | 16.8 [13.3, 20.9] | 2.9 |

## Residual-spectrum gate (bar: >= 2% of test boxes = 6,580)

Never-detected pedestrians under 32 px: 11,546 (3.51% of test boxes) on TESPEC, 13,683 (4.16%) on RVT-B. Valid (track > 2 labels, > 1 stored count) and event-sufficient:

| Treatment of the 16-24 px bin (no 0.9 level) | TESPEC n, % [CI] | RVT-B n, % [CI] | Gate |
|---|---|---|---|
| Counts as enough events (first version) | 9,860 = 3.00 [2.38, 3.62] | 11,813 = 3.59 [2.80, 4.38] | runs |
| Uses its 0.8 level (43 / 87 stored counts) | 8,696 = 2.64 [2.06, 3.21] | 9,831 = 2.99 [2.28, 3.77] | runs |
| Counts as not enough events | 2,361 = 0.72 [0.55, 0.90] | 3,057 = 0.93 [0.68, 1.18] | does not run |

Of the first row, 2,704 / 4,038 boxes have no stored box at any confidence. Switching validity to ">= 5 stored counts" changes no verdict.

## Smoke (4 sequences, RVT-B) vs full split

| Quantity | Smoke | Full |
|---|---|---|
| Never-detected share of boxes | 7.5% | 11.7% |
| jit_fp dmAP | +2.97 [1.59, 4.73] | +4.19 [3.48, 4.90] |
| Proposal population: crowd share / OR MH | 47.5% / 3.75 | 30.7% / 1.37 |
| Proposal population: pool | 0.15% | 0.39% |
| Spectrum gate (first treatment) | 2.36% [0.34, 4.13] | 3.59% [2.80, 4.38] |
| Label proxy (headline) | 11.7% | 13.8% |

The smoke passed the odds-ratio bar; the full split fails it.

**Bars**

- PASS: Lane head step 1a: crowd share of never-detected boxes >= 30% -> Proposal wording (strict crowding; enough events, no stored box): 31.4% [26.0, 37.3] TESPEC, 30.7% [25.8, 36.2] RVT-B; the interval spans the bar. Task-brief wording (loose crowding, all never-detected): 71.6% [66.4, 76.4], 72.3% [67.8, 76.3].
- FAIL: Lane head step 1b: odds ratio >= 2 against detected boxes -> Proposal wording, class x size Mantel-Haenszel: 1.37 [1.06, 1.80] TESPEC, 1.37 [1.12, 1.73] RVT-B (crude 1.30, 1.28). Task-brief wording, crude: 0.90 [0.71, 1.15], 0.93 [0.76, 1.15]. Highest of any variant: 1.97 [1.64, 2.39] (RVT-B, all never-detected, strict crowding).
- FAIL: Lane head step 2: >= 50% of overlapping pairs differ by >= 1 px per 50 ms -> Proposal wording: 38.6% [30.8, 49.8] TESPEC, 41.3% [35.1, 48.5] RVT-B. Task-brief wording: 29.5% [23.9, 36.6], 29.6% [24.5, 35.5]. Label jitter biases this share upwards and it still fails.
- PASS: Lane head step 3: >= 50% of overlapped misses have a detection >= 0.1 on the other box -> Proposal wording: 79.4% [70.2, 87.4] TESPEC, 76.6% [68.3, 83.7] RVT-B. Task-brief wording: 73.7% [66.0, 80.3], 65.8% [56.1, 74.9].
- FAIL: Lane head pool: boxes passing all three steps >= 2% of test boxes (6,580) -> Proposal wording: 987 = 0.30% [0.25, 0.35] TESPEC, 1,277 = 0.39% [0.32, 0.47] RVT-B. Task-brief wording: 4,638 = 1.41% [1.22, 1.61], 5,237 = 1.59% [1.38, 1.82].
- FAIL: Lane head overall (all of the above, else it stays closed) -> Closed on both detectors under both wordings, both odds-ratio versions, all three event-sufficiency treatments and all three 'no stored box' rules. Odds ratio, step 2 and pool fail everywhere.
- PASS: Realistic-box ceiling at a matched false-positive rate vs +1.5 mAP (under the bar closes cell D) -> jit_fp: +3.54 [2.94, 4.19] mAP TESPEC, +4.19 [3.48, 4.90] RVT-B. Lowest sensitivity arm: +2.94 [2.38, 3.57] TESPEC (jit_fp_csamp), +3.55 [2.96, 4.18] RVT-B (jitfirst_fp). Above the bar, so this bar does not close the cell; it is an upper bound over all never-detected boxes.
- PASS: Residual-spectrum gate runs only if >= 2% of test boxes are valid, event-sufficient small pedestrians -> 3.00% [2.38, 3.62] TESPEC, 3.59% [2.80, 4.38] RVT-B when the 16-24 px bin counts as enough events; 2.64% [2.06, 3.21] and 2.99% [2.28, 3.77] with that bin's 0.8 level; 0.72% [0.55, 0.90] and 0.93% [0.68, 1.18] if the bin counts as not enough. Passes under two of three treatments, so the verdict depends on that definition.
- NOT-MEASURABLE: Free rival: Soft-NMS or NMS at IoU 0.65 -> Stored detections are post-NMS (largest same-class IoU 0.4500, zero pairs above, both runs); needs a pre-NMS dump on GPU. Approximate bound: 77 (TESPEC) and 55 (RVT-B) never-detected boxes, 0.02% of test boxes, have another object's same-class detection >= 0.3 at IoU > 0.45.
- NOT-MEASURABLE: Cause split by occlusion (part of 'occlusion or truncation') -> No occlusion label exists. Truncation was measured (14.6% / 13.2% of never-detected, same miss rate as boxes inside the frame); crowding and overlapped-by-a-detected-object strata stand in for occlusion.

**Caveats.** **Scope**
- The relayed request also asks to read arXiv 2612.12418 and explain its numbers. That is outside this step and I did not do it.
- Full runs cover the two 1 Mpx runs the measurement names. eTraM was only smoke-run as a crash check (3 sequences); its stored confidence floor is 0.1 and it has no per-box event count.
- One checkpoint per detector; seed spread on 1 Mpx is unmeasured.

**Realistic ceiling (c)**
- It is an upper bound: every never-detected box is assumed found, with a hit-quality box (IoU always >= 0.5, median 0.83). Hits localise better than misses would.
- The pool is mixed. 15,593 (TESPEC) / 15,409 (RVT-B) of the boxes already carry a sub-0.3 detection that is raised, which overlaps the rescoring pool. 2,774 / 2,660 are size-filter artefacts, and 5,171 / 5,281 fall under the label-validity proxy.
- No realistic-box arm was run on the "no stored box" subset alone (13,489 / 18,637 boxes), so the share of the +3.5 / +4.2 that needs a genuinely new detection is not measured.
- Matched false positives hold each class's precision, not the pooled one, which moves from 0.8148 to 0.8132 (TESPEC) and 0.8134 to 0.8107 (RVT-B). 21 / 10 false positives could not be placed.
- Stratum ceilings in (a) use GT boxes at the median TP confidence, are point estimates without intervals, and are not additive.

**Definitions that carry weight**
- The 16-24 px size bin never reaches fitted recall 0.9 on either run (max 0.867 / 0.849) and holds 12,984 / 14,919 never-detected boxes. The spectrum gate passes or fails on how that bin is treated; I read the 0.8-level treatment as the most defensible, and it passes with the interval above 2%.
- The stored event count is the model input, which keeps one sensor pixel in four and clips bins at 10. "< 5 events" is approximated by <= 1 stored count; an exact count needs the raw events.
- The crowd share of the proposal population is 31.4% / 30.7% with intervals that span the 30% bar. The lane head fails on other steps regardless.
- Crowding counts every stored label of the frame, including those the evaluation filter drops.
- Relative velocity comes from label-track centres over +-250 ms with at least 3 labels; about 10-13% of pairs have no velocity and are excluded from step 2.

**Free rival (d)**
- Not run. The bounds compare detections with the GT box, not with the hypothetical correct detection, so they are approximate.

**Smoke vs full**
- The 4-sequence smoke overstated crowd enrichment (OR 3.75 vs 1.37) and understated the never-detected share (7.5% vs 11.7%) and the realistic ceiling (+2.97 vs +4.19). Smoke numbers should not be quoted.

**Housekeeping**
- Stored confidence floor is 0.001 on both 1 Mpx runs, matching the proposal's "no box above 0.001". Scoring caps detections at 100 per frame and class; the "no stored box" rule uses every stored detection.
- mAP intervals use 1,000 paired sequence resamples; count intervals use 2,000.
- Nothing was committed. Only `never_split.py` in the worktree was edited.

**Fixes applied.** All five review items were applied; none was rejected. The fixed script was re-smoked on Slurm (jobs 8927623, 8927624, 8927625), and the RVT-B smoke still reproduces the stored 4-sequence ledger exactly.

1. **"No stored box" (wrong number).** It is now "no stored same-class detection at IoU >= 0.5 at any confidence", over every stored detection before the size filter and the top-100 cap. The one-to-one version and the first version are kept as sensitivity rows. On the full split 4,345 (TESPEC) and 4,312 (RVT-B) never-detected boxes moved out of the population, more than the review's lower estimate. The proposal population went from 15,806 to 11,469 and from 18,339 to 14,043.
2. **Event-count unit (wrong number).** I confirmed in RVT's `preprocess_dataset.py` that the stored input is downsampled by nearest-exact at 0.5. The headline is now <= 1 stored count (about < 5 sensor events); < 5 stored counts is kept as a second row. This applies to the label-validity proxy, the strata and the spectrum gate. The proxy's event half fell from 11.4% to 8.1% (TESPEC) and 10.2% to 7.1% (RVT-B).
3. **Size bins with no 0.9 level (minor).** The spectrum gate and the proposal population are printed under three treatments (counts as enough, uses the bin's 0.8 level, counts as not enough), and the script flags when verdicts disagree. The spectrum gate does depend on it; the lane head does not.
4. **Task-brief gate (minor).** Crowd share and odds ratio come from loose crowding; steps 2, 3 and the pool come from pairs that overlap (IoU > 0). "Open" is printed for both the crude and the Mantel-Haenszel odds ratio.
5. **NMS bound (minor).** It now counts only detections that belong to another label. Unmatched detections at IoU 0.45-0.5 are reported apart as localisation near-misses (876 / 899); the true suppressor count is 77 / 55, down from 953 in the first version.
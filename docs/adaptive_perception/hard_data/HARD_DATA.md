# Hard moving-camera event tracking: datasets, failure evidence and a headroom plan

**Date:** 2026-12-14
**Scope:** event-camera (multi-)object tracking with a moving camera. DSEC stays a negative control: camera-motion ID switches there are worth +0.03 HOTA.

## Summary

- **No event dataset yet has all five things we need:** a moving camera, multi-object track IDs, a stated licence, a public download, and published per-attribute numbers.
  - **FEMOT** comes closest. It has 100 RGB+event MOT sequences, 39 of them tagged camera motion. The image version is 3.68 GB on Dropbox with no login, but **it states no dataset licence**. Downloading it needs the user's decision.
  - **EVIMO2** is the best licence-clear option already on disk (CC BY-SA 4.0, 27 GB). It has Vicon camera and object poses, and per-object mask IDs that convert directly to boxes and tracks. It is small: 8 eval sequences, about 31 s per camera, table-top objects.
- **No source shows camera motion as the main failure of event tracking.**
  - In FEMOT's RGB+E radar, camera motion (CM) sits near the tracker's mean: about 47 vs a mean of about 48.
  - In EventVOT (event-only SOT), CM costs 5.7 SR points below the overall score (53.3 vs 59.0). Small targets (27.5), full occlusion (33.5), out-of-view (37.5) and fast motion (40.5) cost far more.
- **The documented failures are other things:**
  - **Detection:** FEMOT event-only DetA is 6.6–7.8 while AssA is 32.3–40.1.
  - **Tiny-target localisation:** M2E-UAV RVT mAP50 is 0.8186 but mAP50:95 is 0.3815.
  - **Train/test rate mismatch:** AE-UAV FocusTrack SR drops from 60.05 to 41.16.
  - **Continuation through detection gaps:** on JRDB, the best tracker keeps identity in 45.4% of 1.0 s gaps vs 86.8% for the GT-assisted tracker.
- **The only measured camera-motion association gain is on RGB frames, not events.** In DynUAV, camera-motion compensation (CMC) adds +5.34 HOTA to AdapTrack, mostly AssA (+7.74). It adds only +2.10 to the strongest tracker, TrackTrack.
- **Recommendation:**
  1. Run a stratified headroom decomposition on FEMOT, if the user accepts the missing licence, and on EVIMO2.
  2. Decide on a method only for a pool that passes the bars in section 3.4.
  3. Estimated cost (my estimate, not from any source): about 45 GPU-hours plus about 100 CPU core-hours on Slurm. Add about 100 GPU-hours only if FEMOTR/MeMOTR checkpoints are not released and an end-to-end event-only tracker must be retrained.

---

## 1. Hard moving-camera tracking data we can use

### 1.1 Status at a glance

**Usable now (on disk or downloading, licence clear):**

| Dataset | What we have | Use |
|---|---|---|
| EVIMO2 imo / imo_ll | Full subset on disk, 27 GB, CC BY-SA 4.0 | Second headroom host (MOT from mask IDs) |
| VisEvent | Test annotations, CM list (136 sequences) and one tracker's per-sequence results on disk; MIT | CM vs non-CM SR gap, CPU-only Slurm job |
| COESOT | Test annotations and attributes, CM list (91 sequences) on disk; tracker results in the CRSOT zip | Same SOT probe as VisEvent |
| ESOT500-L | 13,358,447,320-byte zip downloaded (size matches HF), CC-BY-4.0 | Rate and latency side only; no camera-motion tag |
| PEDRo | Downloading, CC BY 4.0. At 02:15 numpy.zip was at 1.81 of 6.3 GB; wget PID 2982743 (parent 2982367) still running; log `/fs/nexus-projects/DVS_Encodings/hard_mc/PEDRo/download.log` | People detector pretraining from a handheld camera. Not hard. |
| EventVOT, FEOT, FE108 metadata | Attribute files and split lists only | Planning only |
| MVSEC, N-MuPeTS, M3ED (2 car sequences), DSEC events | On disk, but no moving-camera object tracks | Controls or unlabelled material |

Current `hard_mc` usage is 15 GB of the 150 GB shared budget.

**Public with no login, but blocked by the download rules (the user decides):**
- **FEMOT image version:** 3.68 GB, no dataset licence.
- **FEMOT raw events:** 131 GB, over the 60 GB cap.
- **ESOT500-H:** 25.7 GB zip. It fits the rules but is not camera-motion data.
- **E-MOTION:** 2.098 TB, ODbL. One sequence is 32–33 GB.
- **M3ED Spot/Falcon:** 23–150 GB per sequence, CC BY-SA.
- **FRED:** 204.66 GB, Apache-2.0, static camera.
- **FEOT:** 93.4 GB, CC-BY-NC.
- **VisEvent raw:** 232 GB.
- **EventVOT complete version:** 268 GB on Dropbox. val.zip (4.34 GB) is reachable only through the Dropbox web UI.
- **NU-AIR:** 238 GB, no licence.
- **MTevent:** 360 GB, no licence.
- **3EED:** 6.72 GB. Its licence is inconsistent and it bundles Waymo-derived data.
- **Pi3DET:** 17.76 GB public, MIT.
- **EMSGC:** unnamed licence.

**Needs an account or registration that the user must create:**
- **Baidu account:** M2E-UAV (21.4 GB), EventMAV, COESOT raw (265 GB), CRSOT, FELT v2, EventVOT event-image version (test.zip 9.94 GB).
- **Application form:** FE108. The form URL now returns 404.
- **Google Drive access request:** DSEC-MOTS.
- **IEEE DataPort login:** DSEC-MOT.

**Not released:**
- AE-UAV (repo has only README and figures; "will be publicly released")
- SkyEV
- HetVel
- CEAR and M-SEVIQ (no link found)
- Event versions of JRDB and DynUAV (none exist)
- Pi3DET full temporal release

### 1.2 Full table

"VER" means verified from the source. "snippet" means from a search snippet. "lab" means from lab notes, not re-checked today.

| Dataset | Platform and camera motion | Task and labels | Hard cases (numbers) | SOTA | Access, licence, size | Status and local path |
|---|---|---|---|---|---|---|
| **FEMOT** (arXiv 2606.14094) | DAVIS346 (346x260). Mixed rotation, translation, "abrupt camera shaking", some vehicle-mounted. No speeds given. Attributes over 100 sequences (VER, README figure): CM 39, DB 36, FM 67, SO 50, DS 51 | RGB+E MOT, people and vehicles. 100 sequences, 200K frames, 14.58K trajectories, 0.42M boxes, MOTChallenge layout. Test is most likely 20 sequences (seqmaps), not the README's 10 | Event-only: FEMOTR HOTA 14.3 / DetA 6.6 / AssA 32.3; MeMOTR 17.7 / 7.8 / 40.1 (VER). Per-attribute numbers exist only as a radar chart (section 2) | RGB+E: FEMOTR HOTA 48.9 / DetA 45.2 / AssA 53.8 / IDF1 62.0. MeMOTR 44.0, ByteTrack 36.3 | Dropbox, no login, 3,681,256,100 bytes. Raw events 131.0 GB. **No dataset licence** (the repo's MIT licence covers MeMOTR code). No IMU | Not downloaded (licence). Nothing created under hard_mc |
| **AE-UAV** (2607.14726) | Truly airborne: EVK4 1280x720 rigidly mounted on a DJI M300 chasing a Mavic 3T at 15–100 m. Target speed median 126 px/s, 9.2% above 300 px/s | Detection + SOT, one target. 178 sequences, about 2,140 s. Continuous-time B-spline GT and per-event labels | Head-on detection mAP ≤ 23.86 vs evasion 39.17. Head-on SR 47.45 vs evasion 62.13. Train at 30 Hz, test at 200 Hz: SR 60.05 → 41.16 (VER) | SMamba mAP 36.35. FocusTrack SR 60.05 | Not released. Repo is MIT; size not stated | Not released. Watch github.com/MSP-xEN/AE-UAV |
| **M2E-UAV** (2605.10496; NeurIPS 2026) | Drone-mounted IMX636 1280x720 with synchronised IMU. Ego-motion described only qualitatively | Single-target detection. Per-event labels; no IDs | RVT mAP50 0.8186 vs mAP50:95 0.3815 (VER). Global IMU conditioning gives about +0 (VER abstract); 0.5501 → 0.5561 (lab) | AP50:95 0.4921 on the temporal test | Baidu only (code `incr`, account and captcha). 21.4 GB. No licence | Not downloaded (gated) |
| **SkyEV** (2607.18747) | Tripod, panning. Target speed mean 206.5 px/s, max 14,130 px/s | Detection boxes in MOT format, about 1.2 per frame. 398 sequences | APsmall 32.2 (YOLOX-Events) | SAST+RGB mAP 45.8. No tracking metrics | Not released | Not released |
| **FRED** (2506.05163, ACM MM 2025) | **Static** tripod | Detection + MOT, 30 Hz IDs. More than 7 h | Canonical → challenging split: YOLO mAP50 87.68 → 79.60 | Faster-RCNN + ByteTrack MOTA 64.0 | HF, Apache-2.0, 204.66 GB (test split 40.53 GB) | Not downloaded (size, static camera). Possible static control |
| **EventMAV** (2506.19416) | Moving DVXplorer 640x480; platform not stated | Single-MAV detection in about 20 ms periods. No IDs | Tiny targets 39.7 mAP; indoor 57.0 | EvDetMAV F1 82.2 | Baidu (code `yk8i`). No licence | Not downloaded (gated) |
| **NU-AIR** (2302.09429; IJCV 2025) | Quadrotor at 10–50 m altitude, 0–15 m/s, Gen3.1 640x480 | Pedestrian and vehicle boxes at 30 Hz. 93,204 labels. **No IDs** | Small pedestrians in clutter; parked cars look dynamic under camera motion (no numbers) | YOLOv7 mAP 0.53; RVT-B 0.36 | Google Drive, 238 GB. No dataset licence | Not downloaded (size) |
| **EventVOT** (CVPR 2024) | EVK4-HD 1280x720. Mount not stated. CM = "abrupt motion of the camera" | Event SOT. 841 / 18 / 282 split | CM on 35 test sequences; CM with FM on only 1. CM SR 53.3 vs overall 59.0 (figure reading) | PSMTrack SR 60.3 | Baidu (test 9.94 GB) or Dropbox (268 GB full). No licence file | Attributes only: `/fs/nexus-projects/DVS_Encodings/hard_mc/EventVOT/attributes/` |
| **VisEvent** (T-Cyb 2023) | DAVIS346. Platform not stated; mostly traffic scenes | RGB+E SOT. 500 train / 320 test | CM 136 of 320 test sequences (42.5%). CM with FM 47, CM with OV 44 (VER) | EvoTrack PR/SR 80.1/62.1 (lab, unverified) | MIT. Raw 232 GB (Dropbox), or Baidu | Annotations plus CRSOT-tracker results on disk: `hard_mc/VisEvent/annos_repo/`, `hard_mc/CRSOT/evaluation/visevent-coesot-results.zip` |
| **COESOT** (PR 2025) | DAVIS346, platform not stated | RGB+E SOT. 827 / 528 split (counts disagree across sources) | CM 91 of 528 test sequences; CM with FM 33 (VER) | Event-only PSMTrack SR 56.6 | Baidu only, 265 GB. No licence file | Annotations: `hard_mc/COESOT/repo_annos/` |
| **CRSOT** (T-MM 2025) | CeleX-V 1280x800 + unaligned RGB. Mount not stated | RGB+E SOT. 836 / 194 split | The released zip has **no CRSOT attributes** (it holds LaSOT files) | PR 74.2 / SR 61.8 | Baidu only. Size not stated | Eval zip: `hard_mc/CRSOT/evaluation/` |
| **FE108 / FE240hz** (ICCV 2021) | Indoor Vicon arena, mostly static or light camera motion | SOT, 240 Hz boxes. 76 / 32 split | Fast motion near-solved (fast-with-blur RPR 100.0). HDR 59.9 / low light 65.6 RSR | Event-only PSMTrack SR 61.9 | Application form (URL 404). Size not stated | Split lists: `hard_mc/FE108/meta/` |
| **FELT** v1/v2 | DVS346; no CM attribute | Long-term SOT. v2 has 1,044 videos | Top three attributes: BI, OV, VT | AMTTrack SR 54.8 | Dropbox v1: 470 + 195 GB. v2 Baidu only | Nothing on disk |
| **ESOT500** (STARE, Nat. Commun. 2026) | L 346x260, H 1280x720. No camera-motion tag | Event SOT with 500 Hz boxes | Latency degrades online accuracy by more than 50% (snippet) | Not collected | HF, CC-BY-4.0. L zip 13.36 GB; H zip 25.7 GB | **Downloaded:** `/fs/nexus-projects/DVS_Encodings/hard_mc/ESOT500/ESOT500-L_zip/ESOT500-L.zip` |
| **FEOT** (EvoTrack, CVPR 2026) | EVK4 + mono FLIR, co-axial, 1070x610. Fixed rig (my inference). No CM attribute | Frame+E SOT. 220 / 150 split | Occlusion (OC) 134/150 test; FM with OC 75 (VER) | EvoTrack PR/SR 62.7/45.2 (lab) | HF, CC-BY-NC-4.0, 93.4 GB | Attributes: `hard_mc/FEOT/meta/` |
| **HetVel** (ASTW, CVPR 2026) | Camera motion not described | 33 videos, masks + boxes at 100 FPS (snippet) | ASTW SR 50.7 (unverified) | Same | No download found | Not released |
| **EVIMO2** imo / imo_ll | Handheld, indoor, Vicon. Camera rotation q5/25/50/75/95 = 0.7 / 2.1 / 6.6 / 18.6 / 51.1 deg/s. Background median 207 px/s; q95 frame 436 px/s (lab census) | Per-object masks with IDs (60 Hz, lab), depth, flow, camera and object poses. imo split 21 / 8 sequences. No boxes, no MOT protocol | Only 3.75 min contain moving objects. Movers move 35–47% of the time (stop-and-go). Parallax-confusable events are only 0.1–0.3% of mover events | Segmentation only, e.g. EMSGC 64.38 IoU (lab). No HOTA exists | CC BY-SA 4.0, no registration | **On disk:** `/fs/nexus-projects/DVS_Encodings/EVIMO2` (27 GB). Census at `.../adaptive_perception/real/host_runs/measure/evimo2/census.json` |
| **E-MOTION** (ECCV 2026) | Graded camera motion: translation, rotation and random paths, each slow/normal/fast, plus static twins. Drone movers. Speeds not published | Scene flow; 200 Hz GT including mover poses and masks. 34 / 9 split. 1–2 movers per sequence | Dose-response design; no baselines published | None | HF, ODbL, not gated, 2.098 TB. One sequence is 30–90 GB (masks sit inside gt.h5) | Not downloaded. Pilot needs approval (e.g. drone_slow_1, 33.4 GB) |
| **M3ED** + Pi3DET / 3EED | Car, Spot legged robot, Falcon UAV. EVK4 1280x720, IMU, poses | No 2D event boxes or IDs. Pi3DET and 3EED add 3D boxes only | Not published | None on events | S3, CC BY-SA. Spot 1,453.8 GB, Falcon 1,647.0 GB | Only 2 car sequences on disk: `/fs/nexus-projects/DVS_Actions/M3ED` (85 GB) |
| **MVSEC** | Hexacopter, car, motorcycle; DAVIS346 | No object labels | None | None | Public | On disk: `/fs/nexus-projects/DVS_Encodings/MVSEC` (255 GB) |
| **DSEC-MOTS / MOS / MOT** | Car-mounted, mild motion: 0.125–0.63 cells per 50 ms tick (lab) | DSEC-MOT: 12 sequences, 502 tracks (snippet) | Camera-motion ID-switch ceiling +0.03 HOTA (lab) | SpikeMOT 52.5 HOTA; Samba RGB-E 55.4 | MOTS: Drive access request. MOT: IEEE DataPort login | DSEC events on disk; no MOT labels. **Negative control only** |
| **PEDRo** (CVPRW 2023) | Handheld DAVIS346, slow motion | Person boxes, 27,000 samples. No IDs | 94% of test frames hold one person; median box height 160 of 260 px | Not read | Zenodo, CC BY 4.0, 6.4 GB | Downloading: `hard_mc/PEDRo/` |
| **EMSGC / EED** | Handheld | IMO masks; 2 sequences | EED detection rate 99.20 (saturated) | EMSGC 64.38 IoU | Drive; licence unnamed | Not downloaded |
| **CEAR, M-SEVIQ** | Legged robots with fast gaits | No object labels | — | — | No link | Not released |
| **EventEgo3D++, N-MuPeTS** | Head-mounted (wearer pose only); N-MuPeTS has a static camera | No external tracks / static MOT | — | — | Local | `/fs/nexus-projects/DVS_Encodings/N-MuPeTS` (39 GB): static-camera control |
| **JRDB, DynUAV, MTevent** | No event version of JRDB or DynUAV. MTevent has stereo events | MTevent: 6D pose, not tracking | See section 2 | — | MTevent: HF, 360 GB, no licence | Not available as event MOT |

---

## 2. Where strong trackers fall short in these data

### 2.1 Camera motion versus the other attributes

**FEMOT, RGB+E, Fig. 8 radar.** The metric is unnamed (probably HOTA) and the chart does not match Table 2, so treat the values as ranks. Reading uncertainty is ±2 for FEMOTR and MeMOTR and ±3 for the inner curves.

| Tracker | CM | FM | SO | HE | ECS | DB | LI | LT |
|---|---|---|---|---|---|---|---|---|
| FEMOTR | 47 | 48 | 44 | 37 | 39 | 48.5 | 57 | 52 |
| MeMOTR | 47 | 48 | 42–43 | 34 | — | 47 | 57 | — |
| ByteTrack | 30 | 33 | 29–30 | 30 | — | — | 39 | 48 |
| MixSort-Byte | 28 | 29 | 27 | — | — | — | 34 | — |
| Hybrid-SORT | 18–19 | 22 | 20 | — | — | — | — | — |

- For FEMOTR, CM is about average: 47 vs a mean of about 48 over 14 axes. The hardest axes are HE, ECS and SO.
- For the SORT family, CM is among the lowest axes, and FEMOTR leads ByteTrack by about 17 points on CM. That gap is about the same on LI (18), so it is a general gap between tracker families, not one specific to camera motion.
- There is **no event-only per-attribute breakdown.** Exact numbers would need FEMOT raw tracker outputs (not in the repo) plus per-sequence attribute labels.

**EventVOT, event-only SOT, HDETrack V2 Fig. 9 (SR, ±1.5).**
- HDETrack V2 scores 53.3 on CM vs 59.0 overall (−5.7).
- The hard attributes are ST 27.5, FOC 33.5, OV 37.5 and FM 40.5.
- Every trained tracker is bunched at about 40 SR on FM.
- V2's CM margin is +1.6 over HDETrack and +3.7 over OSTrack, which is within reading error plus run noise.
- EventVOT's CM clips are mostly slow-object clips: CM and FM overlap on 1 of 282 test sequences.

**AE-UAV (exact tables). Every sequence has ego-motion; the hard factor is motion geometry.**

| Measure | Head-on | Evasion | Pursuit | Daytime | Night, lights on |
|---|---|---|---|---|---|
| RVT detection mAP | 23.54 | 37.21 | 38.03 | 53.64 | 31.92 |
| SMamba detection mAP | 23.86 | 39.17 | 37.63 | 53.39 | 32.38 |
| YOLOX-S detection mAP | 14.55 | 34.54 | 30.62 | 47.98 | 25.09 |
| FocusTrack SR | 47.45 | 62.13 | 60.97 | — | — |

Head-on covers 19 of 178 sequences.

**AE-UAV rate mismatch (Fig. 6, ±0.5 SR).**
- Trained at 30 Hz and tested at 30 / 60 / 120 / 200 Hz:
  - FocusTrack: 60.0 / 55.2 / 45.1 / 41.1
  - ROMTrack: 55.8 / 51.4 / 40.4 / 37.1
  - AQATrack: 56.1 / 50.3 / 40.0 / 36.4
- A tracker trained at 120 Hz scores best when tested at 60 Hz (FocusTrack 48.4), not at 120 Hz.

**DynUAV (RGB frames, not events). CMC without → with, Table 5, exact.**

| Tracker | HOTA | AssA | DetA | IDSW |
|---|---|---|---|---|
| AdapTrack | 56.99 → 62.33 (+5.34) | +7.74 | +3.12 | 1123 → 583 |
| TrackTrack | 60.64 → 62.74 (+2.10) | +2.94 | +1.35 | 439 → 256 |
| U2MOT | +0.52 | — | — | 6731 → 6452 |

- Per sequence (Fig. 5, ±5 IDSW): the three heavy-ego-motion sequences (009, 016, 029) account for 501 of AdapTrack's 540 removed IDSW (93%).
- For TrackTrack they account for about 128 of 183 (about 70%; my sum of figure readings).
- CMC makes AdapTrack worse on 055 (131 → 142) and TrackTrack worse on 004 (22 → 29).
- With CMC, 009 is still the worst sequence for every tracker: average 276 IDSW, StrongSORT 701.
- The repo ships per-frame GMC homographies for all 7 test sequences. That gives a ready-made camera-motion-magnitude proxy to correlate with the CMC gain (not computed).

**JRDB (LiDAR, ego-motion removed by odometry; Fig. 5, ±2).**
- At 1.0 s without detections, same-ID continuation is:
  - GT-assisted: 86.8
  - SimpleTrack: 45.4
  - PedRefTrack: 37.0
  - AB3DMOT: 0
- At 2.0 s, GT-assisted keeps about 45 and PedRefTrack about 13.
- Re-identifying a track after a 1.5 s gap is easier than continuing through it: PedRefTrack recovers 69.8%.
- Close-neighbour confusion is a smaller effect: failure rises by 2.3–13.5 points as the nearest-neighbour distance falls from 0.7–0.8 m to 0.3–0.4 m.

**DSEC (lab).** The camera-motion ID-switch ceiling is +0.03 HOTA, and only 0.05–0.45% of boxes are silent. DSEC is not a hard case.

### 2.2 What fails, by component

| Component | Evidence | Size of the failure |
|---|---|---|
| **Detection (DetA)** | FEMOT event-only DetA 6.6–7.8 vs RGB+E 45.2. AE-UAV head-on mAP ≤ 23.86. NU-AIR RVT-B 0.36 vs YOLOv7 0.53. EventMAV tiny targets 39.7 mAP | Largest documented gap on event-only moving-camera data |
| **Localisation** | M2E-UAV RVT mAP50:95 / mAP50 = 0.3815 / 0.8186 (0.47). AE-UAV AP75 far below AP50 (no number). EventVOT small-target SR about 27.5 | Large for tiny targets (M2E mean box 22.91x11.90 px; AE-UAV median height 21 px) |
| **Association (AssA)** | FEMOT event-only AssA 32.3–40.1 vs RGB+E 53.8. DynUAV CMC gain is mostly AssA (+7.74 for AdapTrack, +2.94 for TrackTrack) | Measured as a camera-motion effect **only on RGB frames**. No event dataset isolates it |
| **Gap continuation** | JRDB 1.0 s: 45.4% best vs 86.8% GT-assisted (after ego-motion compensation) | A 41-point gap in continuation success. HOTA effect on events unknown |
| **Rate / window mismatch** | AE-UAV 60.05 → 41.16 SR; ESOT500 latency degrades accuracy by more than 50% (snippet) | Large, and separate from camera motion |

**Reading for the method question:**
- Camera motion has not yet been shown to cause a large, specific event-tracking failure.
- The best-supported pools are:
  - detection and localisation of small targets under ego-motion;
  - continuation through detection gaps;
  - association under heavy panning, where global CMC leaves residual damage (DynUAV 009).
- The headroom run must show which of these is large **within** camera-motion strata on event data.

---

## 3. Headroom measurement design

### 3.1 Primary host: FEMOT

FEMOT is the only event MOT set with camera-motion tags (39/100), HOTA baselines, TrackEval seqmaps and released det/ files. It needs the user's licence decision.

**Data and splits**
- Download the 3.68 GB image version (event frames + APS + labels).
- Score on val + test (10 + 20 = 30 sequences). This is a diagnostic, not a leaderboard entry.
- Train only on the 70 train sequences.
- After unzipping, look in `annotations/` for a per-sequence attribute file. It is not in the README.

**Detectors and trackers**
- First check whether FEMOTR or MeMOTR checkpoints are released. The inputs do not say.
- **Arm D0, released detections (CPU only):**
  - Feed the MOTChallenge det/ files to ByteTrack, OC-SORT and Hybrid-SORT.
  - Which detector produced det/ is unknown; record it after download.
- **Arm D1, event-only detector:**
  - YOLOX-S on the released 3-channel ON/OFF event frames, 3 seeds.
  - About 70K training frames at 346x260. Estimate about 8 GPU-hours per seed, 24 GPU-hours in total (my estimate).
  - The same trackers on top need no training.
- **Arm D2, RGB+E reference:** FEMOTR or MeMOTR inference if a checkpoint exists (about 2 GPU-hours, estimate).
  - If not, retraining a MeMOTR-class end-to-end tracker is the expensive optional step: about 50–100 GPU-hours (estimate).
- **Event-native detectors (RVT and similar)** need the raw 131 GB stream. Defer them until stage 1 shows a pool worth the download.
- **Precondition (my threshold):** read the association and coasting arms on event-only output only if the event-only detector reaches DetA ≥ 25.
  - At the published DetA of 6.6–7.8, association arms are swamped by missed detections, so the decomposition would just say "detection" again.
  - Below 25, report detection and localisation arms only.

**Decomposition arms.** All arms run on tracker output plus GT, on CPU under Slurm. Each is scored with TrackEval HOTA / DetA / AssA / LocA.

| Arm | Operation | Measures |
|---|---|---|
| A1 Perfect association | Hungarian-match predictions to GT per frame (IoU ≥ 0.5). Matched boxes take the GT ID; unmatched keep unique IDs | Association headroom |
| A2 Perfect detection | Feed GT boxes (score 1.0) into each tracker's own association | Association error with detection removed |
| A3 Gap coasting by length | Fill each tracker miss inside a GT track with the GT box, only for gaps of 1–2, 3–5, 6–15, 16–45 and >45 frames (one arm per bin). Convert frames to ms with `seqinfo.ini` frameRate. Paired realisable arm: constant-velocity coasting of the tracker's own box over the same gaps | Continuation headroom by gap length (the JRDB failure, on events) |
| A4 Localisation | Replace each matched predicted box with its GT box; keep IDs, false positives and misses | LocA headroom, split by object size |
| A5 False-positive removal | Delete predictions with no GT match. Split FPs into those on background that the global-motion fit explains (camera-motion-induced clutter) and the rest | DetPr headroom, and how much of it camera motion causes |
| A6 GT-free CMC | Warp Kalman predictions with a global affine/homography, BoT-SORT style. (a) Fit on APS frames (sparse flow): the existing baseline. (b) Fit frame-to-frame on event frames: the event-only version. (c) Raw-event contrast-maximisation fit: deferred, needs the raw stream | Realisable camera-motion compensation. FEMOT has no GT ego-motion, so there is no oracle CMC arm here (EVIMO2 supplies it) |

**Strata**
- **Camera-motion strength:** FEMOT has no IMU and no poses.
  - Proxy = magnitude of the per-frame global fit from A6(b): translation in px/frame at the image centre, plus rotation in deg/frame.
  - Split into terciles over all scored frames.
  - Validate the proxy against the CM tag (39/100 sequences) with a sequence-level AUC.
  - Also stratify by the CM and DB tags directly.
- **Object size:** box sqrt(wh) in bins <16, 16–32, 32–64 and >64 px (SO is tagged on 50/100 sequences).
- **Object speed:** GT centre displacement after removing the global fit, px/frame, terciles.
- **Attribute tags:** CM, DB, FM, SO, DS, FEE, HE, ECS.
- **Scoring:**
  - Sequence-level strata get full TrackEval HOTA.
  - Frame-level strata get HOTA restricted to stratum frames with full-sequence IDs kept.
  - Report 95% CIs from a 10,000-resample bootstrap over sequences.
- **Expected stratum size:** about 12 CM sequences among the 30 scored, if the 39% rate holds. That is my estimate, and the CIs will be wide.

### 3.2 Second host: EVIMO2

EVIMO2 is on disk and licence-clear. It is the only host with GT ego-motion, so it is the only one that gives an **oracle CMC arm**.

**Labels**
- Make boxes and track IDs from mask object IDs (connected components per ID), at the mask rate (60 Hz, lab).
- Build event frames over the matching window.
- There is no official MOT protocol, so the protocol is ours. It serves this measurement only, not a benchmark claim.

**Detector**
- Class-agnostic YOLOX-S on samsung_mono imo.
- Train leave-sequences-out over 4 folds of the 29 sequences, so every sequence is scored, with 3 seeds.
- About 1.5 GPU-hours per run, about 18 GPU-hours in total (estimate).
- Trackers: ByteTrack and OC-SORT.

**Arms**
- A1–A5 as on FEMOT.
- A6 as a ladder:
  - (a) oracle CMC from Vicon camera pose (rotation homography, plus depth for translation);
  - (b) IMU-only CMC (the event cameras carry IMUs, per lab notes);
  - (c) event global-motion fit;
  - (d) no CMC.
- Read (a) − (d) as the camera-motion ceiling, and (c) / (a) as the realisable fraction.
- Add a stop-and-go arm: identity-through-silence while movers are stopped (they move only 35–47% of the time), in the spirit of A3.

**Strata**
- **Camera rotation from Vicon,** with bins at the census quartiles: <2.1, 2.1–18.6 and >18.6 deg/s.
- **Mover residual speed:** overall median 195 px/s (278 px/s on eval).
- **Moving vs stopped.**
- **Event count per mover:** few-event movers below about 2,000 events per window are a stated failure.

**Limits**
- Few simultaneous objects, table-top items, no classes.
- About 31 s of eval per camera.
- The three cameras see the same scenes, so they do not count as independent samples.

### 3.3 Zero-GPU probe to run first

The VisEvent CM gap can be computed today on Slurm CPU from files already on disk: GT, the CM list and CRSOT's per-sequence results.
- Compare SR/PR on CM (136) vs non-CM (184), and on CM with FM (47).
- Run the same probe on COESOT: CM 91, CM with FM 33.

This is a SOT, RGB+E tracker, 346x260 result. It indicates whether camera motion with fast motion is hard; it cannot measure association.

### 3.4 Bars for "this pool is worth a method"

A pool is one stratum and one failure arm, for example "top motion tercile × A3 gaps of 6–15 frames". It qualifies only if it passes all three bars below:

1. **Ceiling.** The oracle arm adds ≥ 3.0 HOTA within the stratum, with the bootstrap 95% CI lower bound above 1.5.
   - A pool below 1.5 HOTA is dead.
   - Precedents for dead pools: DSEC camera-motion IDSW at +0.03 HOTA; the 1 Mpx hold ceiling at +0.66 mAP.
2. **Specific to moving cameras.** The pool's in-stratum headroom beats the same arm in the low-motion tercile (or in the non-CM sequences) by ≥ 1.0 HOTA. Otherwise it is a generic tracker gap, not a moving-camera one.
3. **Not solved, and reachable.** After the best existing GT-free fix (A6(a) APS GMC, Kalman coasting, ByteTrack low-score recovery), either condition holds:
   - **R:** a simple GT-free probe (A6(b) event CMC, or coasting in the compensated frame) gains ≥ +1.5 HOTA in the stratum, with the CI lower bound above 0; or
   - **F:** the remaining gap is ≥ 1/3 of the oracle ceiling, and the probe recovers some of it.
   - The DynUAV pattern is the reference case: global CMC gives +5.34 for a weak tracker but only +2.10 for a strong one. That is why the bar is applied after the strongest existing fix.

**What each outcome would mean:**
- If only A4 (localisation) or the detection side passes, the method target is small-target detection under ego-motion. That target is supported by M2E-UAV and AE-UAV.
- If A3 passes in the high-motion tercile, the target is continuation through gaps.
- If A6 on EVIMO2 shows a large oracle-to-event-fit gap, the target is ego-motion estimation from events for tracking.

### 3.5 Cost

All estimates below are mine, not from a source. Everything runs on Slurm, on the allowed A5000/A6000/A4000/L40S pool.

| Item | Compute | Disk |
|---|---|---|
| FEMOT download and unzip | — | 3.68 GB zip (unpacked size not stated) |
| FEMOT D0 + all CPU arms + global-motion fit | about 60 CPU core-hours | small |
| FEMOT D1 YOLOX-S event-only, 3 seeds | about 24 GPU-hours | small |
| FEMOT D2 inference (if a checkpoint exists) | about 2 GPU-hours | — |
| FEMOT D2 retrain (only if no checkpoint) | about 50–100 GPU-hours | — |
| EVIMO2 box/ID extraction + arms | about 30 CPU core-hours | on disk already |
| EVIMO2 YOLOX-S, 4 folds × 3 seeds | about 18 GPU-hours | small |
| VisEvent / COESOT SOT probe | under 5 CPU core-hours | on disk already |
| **Total** | **about 45 GPU-hours + about 100 CPU core-hours; up to about 145 GPU-hours with the D2 retrain** | about 4 GB new |

---

## 4. Actions needed from the user

1. **FEMOT licence:** decide whether to download the 3.68 GB public image version, given that no dataset licence is stated (or email the authors for a licence, per-sequence attribute tags, checkpoints and raw tracker outputs).
2. **GPU hours:** approve about 45 GPU-hours (FEMOT YOLOX-S + EVIMO2 folds), plus about 100 more only if FEMOTR/MeMOTR must be retrained.
3. **FEMOT raw events (131 GB, over the 60 GB cap):** approve later, only if stage 1 passes a pool and an event-native detector or raw-event CMC is needed.
4. **M2E-UAV (optional):** create a Baidu account and download the 21.4 GB set (code `incr`, captcha) if a drone-IMU detection side study is wanted. It has no licence.
5. **E-MOTION pilot (optional):** approve one sequence above the cap (drone_slow_1, 33.4 GB; or transl_fast_1, 32.0 GB) for a controlled slow/normal/fast ego-motion dose-response.
6. **EventVOT val.zip (optional):** fetch it (4.34 GB) through the Dropbox web UI, which agents cannot do.
7. **AE-UAV:** no action now. Watch github.com/MSP-xEN/AE-UAV for the release.
8. **DSEC-MOTS / DSEC-MOT access:** not recommended. DSEC is already measured as mild (+0.03 HOTA).

No forms were filled and no terms were accepted. The only download still running is PEDRo (PID 2982743, log `/fs/nexus-projects/DVS_Encodings/hard_mc/PEDRo/download.log`).
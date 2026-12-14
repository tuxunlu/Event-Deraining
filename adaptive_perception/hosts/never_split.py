"""Cause split of never-detected objects (NOVELTY_GAIN.md, Part 3, step 5: decides cell D).  Measurement only, on
labels, the stored census and stored detections (CPU, no model, no events).

    cd adaptive_perception/hosts   (the shared checkout; this file lives in the event-extent-check worktree)
    sbatch -J never_tespec --mem=32G --time=4:00:00 cpu_job.sbatch \
        ../../.claude/worktrees/event-extent-check/adaptive_perception/hosts/never_split.py --dataset onempx \
        --run onempx_tespec --out measure/gates2/never_onempx_tespec.json
    (the same with --run onempx_rvtb;  smoke: --limit 4.  eTraM also runs: RVT_DATA=rvt_etram ... --dataset etram,
     without the parts that need the per-box event count, which only the 1 Mpx census stores)

Boxes, hit rule and miss classes are those of first_detection_ledger.py / onempx_misses.py: evaluated GT boxes, a hit
is a same-class detection with confidence >= 0.3 at IoU >= 0.5 (greedy, hold_oracle.match_idx); a missed box is
NEVER-DETECTED when its track has no hit at all up to that time (hold_oracle.recoverable, class 2).  COCO mAP is
rvt_eval.coco_map.  Coordinates are those of the model input (1 Mpx: 640x360).

(a) Strata of the never-detected boxes.  Per stratum: evaluated boxes, never-detected boxes, share of the never-
    detected pool (per-sequence bootstrap), never-detected rate, and the mAP ceiling with the GT box inserted for the
    never-detected boxes of that stratum only (ledger oracle d: the run's median true-positive confidence; a same-
    class detection already on the box under 0.3 gets its confidence raised instead; "all" reproduces the ledger).
      size           the dataset's size bins, sqrt(w * h)
      class
      track length   number of labels of the track in the sequence's label file (before the evaluation filter)
      truncation     the box touches the frame edge (within 1 px, plus the bottom/right clamp of the labels); the
                     8 px border of onempx_misses.py is counted apart (reference check on the full split)
      crowding       loose:  IoU > 0 with another label of the frame, or its centre closer than one box size
                             (sqrt(w * h) of this box)
                     strict: IoU >= 0.2 with another label, or >= 30% of the box covered by the union of the other
                             labels (the definition of the lane-head proposal, raw.json "first_gate")
                     det:    IoU > 0 with another evaluated GT box that is HIT in this frame
                     Other labels = every stored label of the frame, also the ones the evaluation filter drops.
      event level    census excess bins of the ledger (silent < 0.02, faint < 0.10, visible)
      stored counts  n50 <= 1 / 2-4 / >= 5.  n50 = clipped counts of the stored model input in the box in the 50 ms
                     window (1 Mpx census only).  The stored input keeps one sensor pixel in four (nearest
                     downsampling), so n50 <= 1 stands for "< 5 sensor events" and n50 < 5 for about < 20
      evidence       the ledger's "evidence-limited" at level 0.9 (n50 under the level at which same-size boxes that
                     are not never-detected reach recall 0.9; isotonic fit, fl.dose_fit); 1 Mpx only
      track age      time since the track's first evaluated label
      track          detected later / never detected
      size filter    the box is matched by a stored detection >= 0.3 that the evaluation size filter removes (the
                     match is redone against every stored detection): an evaluation artefact, not a detector miss
(b) Lane-head crowd tests, bars fixed in NOVELTY_GAIN.md Part 3 (none is moved here):
      step 1  crowd share of never-detected boxes >= 30%, and odds ratio >= 2 against detected (hit) boxes; the
              odds ratio is given crude and Mantel-Haenszel over class x size bin ("same class and size")
      step 2  among the overlapping pairs (never-detected box, the other label with the largest intersection): the
              relative image velocity |v1 - v2| >= 1 px per 50 ms in >= 50% of pairs.  Velocity = least-squares slope
              of the track centre over +-250 ms, >= 3 labels (onempx_ceiling.speeds); pairs with an unknown velocity
              are counted apart.  Label jitter adds to |v1 - v2|, so this share is biased upwards.
      step 3  >= 50% of the overlapped misses have a stored detection >= 0.1 matched to the OTHER box of the pair
              (greedy match of every stored label against every stored detection >= 0.1, IoU 0.5, same class)
      pool    boxes passing all three >= 2% of the evaluated test boxes
    Reported for two crowd definitions (loose / strict above) and two populations: every never-detected box, and the
    proposal's own population (enough events = not evidence-limited at 0.9, and no stored same-class box at
    IoU >= 0.5 at any confidence, among every stored detection before the size filter).  The proposal's wording is
    strict crowding on its own population with the class x size odds ratio; the task brief's wording is loose
    crowding on every never-detected box with the crude odds ratio, steps 2-3 and the pool on the pairs that overlap
    (IoU > 0).  Both verdicts are printed, each with both odds ratios.  The proposal's population is also given under
    the other treatments of size bins that have no 0.9 level (fallback level / not enough) and the other "no stored
    box" rules (one-to-one; the first version's sub-0.3, size-filtered rule).
(c) Realistic-box ceiling.  Every never-detected box gets a detector-quality box: the GT box with the centre offset
    and log size ratio of a randomly drawn HIT of the same size bin (drawn from the run's own hits, fixed seed; the
    IoU to the GT box is exactly that hit's IoU, so always >= 0.5), at the median confidence of first hits (the
    detection matched at each track's first hit).  Raise-or-add as the ledger.  Matched false positives: per class,
    boxes of the same confidence are added in the frames of the new true positives, away from every GT box
    (IoU < 0.1), until that class's precision at 0.3 equals the base precision.  Arms:
      gt_all (ledger d), gt_cfirst (GT box, first-hit confidence), jit (no false positives), jit_fp (HEADLINE),
      jitfirst_fp (errors drawn from first hits only), jit_fp_csamp (confidence drawn from the first-hit
      confidences instead of their median), jitkeep_fp (a jittered box that the evaluation size filter would drop is
      redrawn; in jit_fp it is lost, as a real detection would be) - the last three are sensitivity arms.  mAP change
      with a paired per-sequence bootstrap, against the +1.5 mAP bar.  Hits localise better than misses would: this
      is still an upper bound.
(d) Free rival (NMS at IoU 0.65).  The script measures the largest same-class IoU between stored detections of a
    frame.  If it is at the stored NMS threshold the detections are post-NMS and the rival CANNOT be run from the
    stored files (it needs a pre-NMS dump, GPU).  It then reports only the bound: never-detected boxes whose GT
    box overlaps a same-class HIT GT box at IoU > 0.45, and never-detected boxes with ANOTHER object's same-class
    stored detection >= 0.3 (one matched to another label) at IoU > 0.45 to their GT box (the box that would
    suppress a correct detection; IoU <= 0.65 is the part an NMS at 0.65 could free).  Detections matched to no
    label at IoU 0.45-0.5 are localisation near-misses and are counted apart.
(e) Label-validity proxy: share of never-detected boxes whose track is <= 2 labels long or which hold < 5 events in
    the 50 ms window (n50 <= 1 in the stored input, see "stored counts"; the n50 < 5 row is kept); the same share
    among hits for comparison.  Also the count the residual-spectrum gate reads: never-detected small pedestrians
    that are valid (track > 2 labels, n50 > 1) and event-sufficient, as a share of test boxes (bar 2%), under each
    treatment of the size bins without a 0.9 level; the script says when the verdict depends on the treatment.

Everything here uses GT identity: shares are observational and the ceilings are upper bounds, not a method."""
from __future__ import annotations

import argparse
import glob
import json
import multiprocessing as mp
import os
import sys
import time
from typing import Dict, List, Optional, Tuple

import numpy as np

SHARED_HOSTS = "/fs/nexus-scratch/tuxunlu/git/event-based-deraining/adaptive_perception/hosts"   # ledger, loaders
for p_ in (SHARED_HOSTS, os.path.dirname(os.path.abspath(__file__))):
    if p_ not in sys.path:
        sys.path.insert(0, p_)
import first_detection_ledger as fl  # noqa: E402

RUNS, TAU = fl.RUNS, fl.TAU
AGE_EDGES, AGE_NAMES = (0.5, 2, 5, 15), ("<0.5s", "0.5-2s", "2-5s", "5-15s", ">=15s")
LEN_EDGES, LEN_NAMES = (2, 3, 6, 11, 31), ("1 label", "2 labels", "3-5", "6-10", "11-30", ">30")
SHORT_TRACK = 2
# The stored 1 Mpx input (event_representations_ds2_nearest.h5) is built at 1280x720 and downsampled by nearest-exact
# at 0.5 (RVT scripts/genx/preprocess_dataset.py): one sensor pixel in four is kept, bins clipped at 10.  n50 is the sum
# of that input over the box, so about a quarter of the sensor events.  "< 5 events in the 50 ms window" is therefore
# n50 <= 1 (5 / 4 = 1.25); n50 < 5 (about < 20 sensor events) is kept as a second row.
N50_KEEP = 4                      # sensor pixels per stored pixel
N50_FEW, N50_MIN = 1, 5           # headline: n50 <= N50_FEW;  second row: n50 < N50_MIN
EDGE_TOUCH, BORDER_PX = 1.0, 8
CROWD_IOU, CROWD_COVER = 0.2, 0.3
DV_MIN, VEL_WIN_US, BIN_US = 1.0, 250_000, 50_000
OTHER_CONF = 0.1
NMS_STORED, NMS_RIVAL = 0.45, 0.65
DUP_IOU = 0.8
EV_LEVEL = "0.9"
EPS = float(np.spacing(1))
BARS = {"crowd_share": 0.30, "odds_ratio": 2.0, "pairs_separable": 0.50, "other_box_detected": 0.50,
        "pool_share_of_test_boxes": 0.02, "realistic_ceiling_mAP_points": 1.5, "spectrum_gate_share_of_test_boxes": 0.02}


# ============================================================================ helpers
def by_time(t: np.ndarray) -> List[Tuple[int, np.ndarray]]:
    o = np.argsort(t, kind="stable")
    return [(int(t[o[a]]), o[a:b]) for a, b in fl.groups(t[o])]


def velocities(g: np.ndarray) -> np.ndarray:
    """(n, 2) box-centre velocity in px per 50 ms: least-squares slope over +-250 ms, >= 3 labels (the rule of
    onempx_ceiling.speeds, which keeps only the magnitude); nan otherwise."""
    v = np.full((len(g), 2), np.nan)
    cx, cy = g["x"] + g["w"] / 2.0, g["y"] + g["h"] / 2.0
    order = np.lexsort((g["t"], g["track_id"]))
    for a, b in fl.groups(g["track_id"][order]):
        idx = order[a:b]
        tt = g["t"][idx].astype(np.float64)
        lo = np.searchsorted(tt, tt - VEL_WIN_US, "left"); hi = np.searchsorted(tt, tt + VEL_WIN_US, "right")
        for j, i in enumerate(idx):
            if hi[j] - lo[j] >= 3:
                s = idx[lo[j]:hi[j]]
                t0 = tt[lo[j]:hi[j]] - tt[lo[j]:hi[j]].mean()
                den = (t0 * t0).sum()
                if den > 0:
                    v[i, 0] = (t0 * (cx[s] - cx[s].mean())).sum() / den * BIN_US
                    v[i, 1] = (t0 * (cy[s] - cy[s].mean())).sum() / den * BIN_US
    return v


def union_cover(b: np.ndarray, O: np.ndarray) -> float:
    """Fraction of box b (x0, y0, x1, y1) covered by the union of the boxes O (k, 4)."""
    x0 = np.clip(O[:, 0], b[0], b[2]); x1 = np.clip(O[:, 2], b[0], b[2])
    y0 = np.clip(O[:, 1], b[1], b[3]); y1 = np.clip(O[:, 3], b[1], b[3])
    ok = (x1 > x0) & (y1 > y0)
    if not ok.any():
        return 0.0
    x0, x1, y0, y1 = x0[ok], x1[ok], y0[ok], y1[ok]
    xs, ys = np.unique(np.concatenate([x0, x1])), np.unique(np.concatenate([y0, y1]))
    mx, my = (xs[:-1] + xs[1:]) / 2, (ys[:-1] + ys[1:]) / 2
    inx = (x0[:, None] <= mx[None]) & (x1[:, None] >= mx[None])          # (k, nx)
    iny = (y0[:, None] <= my[None]) & (y1[:, None] >= my[None])          # (k, ny)
    grid = (iny[:, :, None] & inx[:, None, :]).any(0)                    # (ny, nx)
    return float((grid * np.diff(ys)[:, None] * np.diff(xs)[None]).sum() / max((b[2] - b[0]) * (b[3] - b[1]), 1e-12))


def crowd_feats(ho, ga: np.ndarray, m: np.ndarray, hit_all: np.ndarray) -> Dict[str, np.ndarray]:
    """Per label row (meaningful for the evaluated ones), against the other labels of the same frame:
    iou (largest IoU), cover (fraction covered by the union of the others), dmin (nearest centre in units of this
    box's size), p_ov (row of the label with the largest intersection, -1), p_near (row of the nearest centre, -1),
    iou_same (largest IoU with a label of the same class), iou_hit / iou_same_hit (largest IoU with an evaluated label
    that is hit / hit and of the same class)."""
    n = len(ga)
    B = ho.xyxy(ga)
    area = (B[:, 2] - B[:, 0]) * (B[:, 3] - B[:, 1])
    cx, cy = (B[:, 0] + B[:, 2]) / 2, (B[:, 1] + B[:, 3]) / 2
    size = np.sqrt(np.maximum(area, 1e-12))
    cls = ga["class_id"].astype(np.int64)
    F = {"iou": np.zeros(n), "cover": np.zeros(n), "dmin": np.full(n, np.inf), "p_ov": np.full(n, -1, np.int64),
         "p_near": np.full(n, -1, np.int64), "iou_same": np.zeros(n), "iou_hit": np.zeros(n), "iou_same_hit": np.zeros(n)}
    for _, idx in by_time(ga["t"]):
        if len(idx) < 2 or not m[idx].any():
            continue
        b, a = B[idx], area[idx]
        ix = np.clip(np.minimum(b[:, None, 2], b[None, :, 2]) - np.maximum(b[:, None, 0], b[None, :, 0]), 0, None)
        iy = np.clip(np.minimum(b[:, None, 3], b[None, :, 3]) - np.maximum(b[:, None, 1], b[None, :, 1]), 0, None)
        inter = ix * iy
        np.fill_diagonal(inter, 0)
        iou = inter / np.maximum(a[:, None] + a[None] - inter, 1e-12)
        cov = inter / np.maximum(a[:, None], 1e-12)
        d = np.hypot(cx[idx][:, None] - cx[idx][None], cy[idx][:, None] - cy[idx][None])
        np.fill_diagonal(d, np.inf)
        F["iou"][idx] = iou.max(1)
        F["p_ov"][idx] = np.where(inter.max(1) > 0, idx[inter.argmax(1)], -1)
        cu = cov.max(1)
        for r in np.nonzero((cu < CROWD_COVER) & ((cov > 0).sum(1) >= 2) & (cov.sum(1) >= CROWD_COVER))[0]:
            cu[r] = union_cover(b[r], b[cov[r] > 0])
        F["cover"][idx] = cu
        F["dmin"][idx] = d.min(1) / size[idx]
        F["p_near"][idx] = idx[d.argmin(1)]
        hm = hit_all[idx]
        same = cls[idx][:, None] == cls[idx][None]
        F["iou_same"][idx] = (iou * same).max(1)
        if hm.any():
            F["iou_hit"][idx] = (iou * hm[None]).max(1)
            F["iou_same_hit"][idx] = (iou * (hm[None] & same)).max(1)
    return F


def best_same_det(ho, gt: np.ndarray, dt: np.ndarray, tau: float, sel: Optional[np.ndarray] = None) -> np.ndarray:
    """Per GT box: the largest IoU with a same-class detection >= tau of its frame (0: none); sel: boolean mask over dt
    of the detections to look at.  For a missed box such a detection belongs to something else (or is loose)."""
    out = np.zeros(len(gt))
    keep = dt["class_confidence"] >= tau
    if sel is not None:
        keep = keep & sel
    d = dt[keep]
    o = np.argsort(d["t"], kind="stable")
    st = d["t"][o]
    gb, db = ho.xyxy(gt), ho.xyxy(d)
    for t, gi in by_time(gt["t"]):
        c = o[np.searchsorted(st, t, "left"):np.searchsorted(st, t, "right")]
        if len(c):
            iou = ho.box_iou(gb[gi], db[c])
            iou[gt["class_id"][gi][:, None] != d["class_id"][c][None]] = 0
            out[gi] = iou.max(1)
    return out


def nms_stats(ho, raw: np.ndarray) -> Tuple[float, float, int, int]:
    """Stored detections of one sequence: largest same-class and cross-class IoU inside a frame, number of same-class
    pairs over the stored NMS threshold, number of frames."""
    box = ho.xyxy(raw)
    cls = raw["class_id"].astype(np.int64)
    same_max, cross_max, over, frames = 0.0, 0.0, 0, 0
    for _, idx in by_time(raw["t"]):
        frames += 1
        if len(idx) < 2:
            continue
        iou = np.triu(ho.box_iou(box[idx], box[idx]), 1)
        same = cls[idx][:, None] == cls[idx][None]
        s_ = iou[same]
        if s_.size:
            same_max = max(same_max, float(s_.max()))
            over += int((s_ > NMS_STORED + 1e-3).sum())
        c_ = iou[~same]
        if c_.size:
            cross_max = max(cross_max, float(c_.max()))
    return same_max, cross_max, over, frames


def ci_str(c, nd: int = 3) -> str:
    if c is None or any(v is None or not np.isfinite(v) for v in c):
        return "[n/a]"
    return f"[{c[0]:.{nd}f}, {c[1]:.{nd}f}]"


def f_(v, nd: int = 3) -> str:
    return "n/a" if v is None or not np.isfinite(v) else f"{v:.{nd}f}"


# ============================================================================ exact AP from COCO's per-image matches
def compact(ev, keys: List, seq_index: Dict[str, int], n_seq: int) -> Dict:
    """COCOeval (evaluated) -> per category: score, (T, N) true-positive flags and sequence of every detection, GT
    boxes per sequence.  Area range "all", maxDets 100: what AP / AP50 / AP75 use."""
    p = ev.params
    I, A, T = len(p.imgIds), len(p.areaRng), len(p.iouThrs)
    img_seq = np.array([seq_index[k[0]] for k in keys], np.int64)
    cats = []
    for k in range(len(p.catIds)):
        sc, tp, sq = [], [], []
        npig = np.zeros(n_seq)
        for e in ev.evalImgs[k * A * I:k * A * I + I]:
            if e is None:
                continue
            ii = int(e["image_id"]) - 1
            npig[img_seq[ii]] += int(np.count_nonzero(np.asarray(e["gtIgnore"]) == 0))
            n = len(e["dtScores"])
            if n:
                sc.append(np.asarray(e["dtScores"], np.float64))
                tp.append((np.asarray(e["dtMatches"]) > 0) & ~np.asarray(e["dtIgnore"], bool))
                sq.append(np.full(n, img_seq[ii], np.int64))
        o = np.argsort(-np.concatenate(sc), kind="mergesort") if sc else np.zeros(0, np.int64)
        cats.append({"tp": np.ascontiguousarray(np.concatenate(tp, 1)[:, o]) if tp else np.zeros((T, 0), bool),
                     "seq": np.concatenate(sq)[o] if sq else np.zeros(0, np.int64), "npig": npig})
    return {"cats": cats, "rec": np.asarray(p.recThrs, np.float64), "iou": np.asarray(p.iouThrs, np.float64)}


def _ap_cat(tp_s: np.ndarray, wd: Optional[np.ndarray], npig: float, rec: np.ndarray) -> np.ndarray:
    """COCOeval.accumulate for one category: (T,) AP from detections in score order, optional integer weights."""
    T, N = tp_s.shape
    if N == 0:
        return np.zeros(T)
    if wd is None:
        tpc = np.cumsum(tp_s, axis=1, dtype=np.float64)
        tot = np.arange(1, N + 1, dtype=np.float64)
    else:
        tpc = np.cumsum(tp_s * wd[None, :], axis=1, dtype=np.float64)
        tot = np.cumsum(wd, dtype=np.float64)
    pr = tpc / (tot[None, :] + EPS)
    pr = np.maximum.accumulate(pr[:, ::-1], axis=1)[:, ::-1]
    rc = tpc / npig
    out = np.zeros(T)
    for t in range(T):
        inds = np.searchsorted(rc[t], rec, side="left")
        out[t] = pr[t, inds[inds < N]].sum() / len(rec)
    return out


def ap3(C: Dict, w: Optional[np.ndarray] = None) -> np.ndarray:
    """(mAP, AP50, AP75); w: per-sequence integer weights (bootstrap multiplicities)."""
    aps = []
    for c in C["cats"]:
        npig = float(c["npig"].sum() if w is None else (c["npig"] * w).sum())
        if npig > 0:
            aps.append(_ap_cat(c["tp"], None if w is None else w[c["seq"]], npig, C["rec"]))
    if not aps:
        return np.full(3, np.nan)
    a = np.mean(aps, 0)
    return np.array([a.mean(), a[int(np.argmin(np.abs(C["iou"] - 0.5)))], a[int(np.argmin(np.abs(C["iou"] - 0.75)))]])


# ============================================================================ arms (COCO)
_CTX: Dict = {}


def arm_dets(arm: Dict, s: str) -> Tuple[np.ndarray, int, int]:
    p = _CTX["P"][s]
    if arm["kind"] == "dets":
        return arm["dets"][s], 0, 0
    items = arm["items"].get(s) if arm["kind"] == "items" else None
    if not items:
        return p["dtf"], 0, 0
    return fl.apply_oracle(_CTX["ho"], p["gte"], p["dtf"], items, TAU)


def run_arm(name: str) -> Dict:
    t0 = time.time()
    arm, seqs, Wm = _CTX["arms"][name], _CTX["seqs"], _CTX["Wm"]
    per, na, nr = {}, 0, 0
    for s in seqs:
        d, a_, r_ = arm_dets(arm, s)
        per[s] = {"gt": _CTX["P"][s]["ga"], "dt": d}
        na += a_; nr += r_
    out, ev, keys = _CTX["re"].coco_map(per, return_eval=True)
    del per
    r = {"name": name, **fl.summarize(out), "added": na, "raised": nr, "boot": None, "fast_minus_coco": None}
    if arm.get("boot") and ev is not None:
        C = compact(ev, keys, {s: i for i, s in enumerate(seqs)}, len(seqs))
        del ev
        r["fast_minus_coco"] = float(ap3(C)[0] - out["AP"])
        if Wm is not None:
            r["boot"] = np.stack([ap3(C, w) for w in Wm])
    r["seconds"] = time.time() - t0
    return r


# ============================================================================ realistic boxes
def jitter_box(g, e: np.ndarray) -> Tuple[float, float, float, float]:
    gw, gh = float(g["w"]), float(g["h"])
    w, h = gw * float(np.exp(e[2])), gh * float(np.exp(e[3]))
    cx, cy = float(g["x"]) + gw / 2 + float(e[0]) * gw, float(g["y"]) + gh / 2 + float(e[1]) * gh
    return cx - w / 2, cy - h / 2, w, h


def prec_counts(ho, gte: np.ndarray, d: np.ndarray, n_cls: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(match index per GT box, true positives per class, false positives per class) at 0.3 in the scored frames
    (frames with an evaluated GT box; COCO scores no other frame)."""
    mi = ho.match_idx(gte, d, TAU)
    hi = (d["class_confidence"] >= TAU) & np.isin(d["t"], np.unique(gte["t"]))
    tp = np.bincount(gte["class_id"][mi >= 0].astype(np.int64), minlength=n_cls)
    return mi, tp, np.bincount(d["class_id"][hi].astype(np.int64), minlength=n_cls) - tp


def realistic(ds, P: Dict, seqs: List[str], pools: List[np.ndarray], conf, seed: int, base_tp: np.ndarray,
              base_fp: np.ndarray, gt_box: bool = False, keep: bool = False) -> Tuple[Dict, Dict, Dict]:
    """Never-detected boxes inserted with a jittered GT box (raise-or-add); then per-class matched false positives.
    conf: a float, or an array of confidences to draw from.  Returns (dets without FPs, dets with FPs, info)."""
    ho, re_ = ds.ho, ds.re
    n_cls = len(ds.classes)
    rj, rf = np.random.default_rng(seed + 1), np.random.default_rng(seed + 2)
    D0: Dict[str, np.ndarray] = {}
    tp1, fp1 = np.zeros(n_cls, np.int64), np.zeros(n_cls, np.int64)
    anchors: List[List[Tuple[int, int, float, float, float]]] = [[] for _ in range(n_cls)]   # (seq, GT row, w, h, conf)
    ious, n_items, n_add, n_raise, n_filt = [], 0, 0, 0, 0
    for si, s in enumerate(seqs):
        p = P[s]
        gte = p["gte"]
        items = []
        for i in np.nonzero(p["why"] == 2)[0]:
            c = float(conf) if np.isscalar(conf) else float(conf[rj.integers(len(conf))])
            if gt_box:
                bx = (float(gte["x"][i]), float(gte["y"][i]), float(gte["w"][i]), float(gte["h"][i]))
            else:
                pool = pools[int(p["szb"][i])]
                for _ in range(20 if keep else 1):                 # keep: redraw a box the size filter would drop
                    bx = jitter_box(gte[i], pool[rj.integers(len(pool))])
                    if bx[2] >= re_.MIN_SIDE and bx[3] >= re_.MIN_SIDE and bx[2] ** 2 + bx[3] ** 2 >= re_.MIN_DIAG ** 2:
                        break
                ious.append(fl_iou(ho, gte[i], bx))
            items.append((int(i), bx, c))
        d, na, nr = fl.apply_oracle(ho, gte, p["dtf"], items, TAU)
        d0 = re_.prophesee_filter(d)
        n_items += len(items); n_add += na; n_raise += nr; n_filt += len(d) - len(d0)
        mi1, tp, fp = prec_counts(ho, gte, d0, n_cls)
        tp1 += tp; fp1 += fp
        for i, _, _ in items:
            if mi1[i] >= 0:
                j = mi1[i]
                anchors[int(gte["class_id"][i])].append((si, i, float(d0["w"][j]), float(d0["h"][j]), float(d0["class_confidence"][j])))
        D0[s] = d0
    need = np.zeros(n_cls, np.int64)
    extra: Dict[str, List[np.ndarray]] = {s: [] for s in seqs}
    unplaced = 0
    frame_cache: Dict[str, Dict[int, np.ndarray]] = {}
    for c in range(n_cls):
        if base_tp[c] <= 0 or not anchors[c]:
            continue
        need[c] = max(int(round(tp1[c] * base_fp[c] / base_tp[c])) - int(fp1[c]), 0)
        for k in rf.integers(0, len(anchors[c]), need[c]):
            si, i, w, h, cf = anchors[c][int(k)]
            s = seqs[si]
            gte = P[s]["gte"]
            if s not in frame_cache:
                gb = ho.xyxy(gte)
                frame_cache[s] = {t: gb[idx] for t, idx in by_time(gte["t"])}
            fr = frame_cache[s]
            ts = [int(gte["t"][i])] + [int(t) for t in rf.choice(np.fromiter(fr.keys(), np.int64), 5)]
            w, h = min(w, ds.W), min(h, ds.H)
            placed = None
            for t in ts:
                for _ in range(40):
                    x, y = rf.uniform(0, ds.W - w), rf.uniform(0, ds.H - h)
                    if ho.box_iou(np.array([[x, y, x + w, y + h]]), fr[t]).max() < 0.1:
                        placed = (t, x, y)
                        break
                if placed:
                    break
            if placed is None:
                unplaced += 1
                continue
            e = np.zeros(1, D0[s].dtype)
            e["t"], e["x"], e["y"], e["w"], e["h"] = placed[0], placed[1], placed[2], w, h
            e["class_id"], e["class_confidence"] = c, cf
            extra[s].append(e)
    D1: Dict[str, np.ndarray] = {}
    tp2, fp2 = np.zeros(n_cls, np.int64), np.zeros(n_cls, np.int64)
    for s in seqs:
        D1[s] = np.sort(np.concatenate([D0[s]] + extra[s]), order="t", kind="stable") if extra[s] else D0[s]
        _, tp, fp = prec_counts(ho, P[s]["gte"], D1[s], n_cls)
        tp2 += tp; fp2 += fp
    ious = np.array(ious)

    def prec(tp, fp):
        return [fl.ratio(a, a + b) for a, b in zip(tp, fp)] + [fl.ratio(tp.sum(), tp.sum() + fp.sum())]
    info = {"boxes_given": n_items, "added": n_add, "raised": n_raise, "inserted_boxes_dropped_by_the_size_filter": n_filt,
            "new_true_positives": int(tp1.sum() - base_tp.sum()), "false_positives_added": int(sum(len(v) for v in extra.values())),
            "false_positives_wanted_by_class": need.tolist(), "false_positives_not_placed": unplaced,
            "precision_by_class_then_all": {"base": prec(base_tp, base_fp), "inserted": prec(tp1, fp1), "with_fp": prec(tp2, fp2)},
            "jitter_iou": None if not len(ious) else {"min": float(ious.min()), "median": float(np.median(ious)),
                                                      "share_ge_0.75": float((ious >= 0.75).mean())}}
    return D0, D1, info


def fl_iou(ho, g, bx) -> float:
    return float(ho.box_iou(np.array([[g["x"], g["y"], g["x"] + g["w"], g["y"] + g["h"]]], np.float64),
                            np.array([[bx[0], bx[1], bx[0] + bx[2], bx[1] + bx[3]]]))[0, 0])


# ============================================================================ main
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=("etram", "onempx"))
    ap.add_argument("--run", required=True)
    ap.add_argument("--split", default="test")
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int, default=0, help="first N sequences only (smoke)")
    ap.add_argument("--no-map", action="store_true", help="counts and crowd tests only (no COCO scoring)")
    ap.add_argument("--n-boot", type=int, default=1000, help="sequence resamples for the mAP intervals")
    ap.add_argument("--workers", type=int, default=min(3, int(os.environ.get("SLURM_CPUS_PER_TASK", "1"))),
                    help="COCO arms scored in parallel (each a few G on the full 1 Mpx split)")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    t0 = time.time()
    ds = fl.Etram(a.run, a.split) if a.dataset == "etram" else fl.OneMpx(a.run, a.split)
    ho, re_ = ds.ho, ds.re
    all_seqs = ds.seqs()
    seqs = all_seqs[:a.limit] if a.limit else all_seqs
    S, full = len(seqs), len(seqs) == len(all_seqs)
    n_cls, n_sz = len(ds.classes), len(ds.size_names)
    out_path = a.out if os.path.isabs(a.out) else os.path.join(RUNS, a.out)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    smoke = "" if full else " (SMOKE: --limit, no number here is a result)"
    print(f"{a.dataset} {a.run} {a.split}: {S}/{len(all_seqs)} sequences{smoke}, grid {ds.W}x{ds.H}, out {out_path}", flush=True)
    rng = np.random.default_rng(a.seed)
    Wm = None
    if S >= 2 and a.n_boot > 0:
        Wm = np.stack([np.bincount(r, minlength=S) for r in rng.integers(0, S, (a.n_boot, S))]).astype(np.int64)

    # ------------------------------------------------------------------ pass 1: matching and per-box features
    P: Dict[str, Dict] = {}
    cols = ("seq", "cls", "size", "gbin", "n50", "why", "hit", "ever", "age", "tl", "tl_eval", "trunc", "border8", "iou",
            "cover", "dmin", "iou_same", "iou_hit", "iou_same_hit", "has_ov", "has_lo", "dv_ov", "dv_lo", "o01_ov", "o01_lo",
            "ohit_ov", "oeval_ov", "subconf", "speed", "det_iou", "rawhit", "rawany", "raw11", "det_iou_other", "det_iou_unm")
    BX: Dict[str, List[np.ndarray]] = {k: [] for k in cols}
    err: List[np.ndarray] = []                    # (hits, 6): dx, dy, lw, lh, size bin, is the track's first hit
    tp_conf, first_conf = [], []
    nms = {"same_max": 0.0, "cross_max": 0.0, "pairs_over": 0, "frames": 0, "stored": 0}
    vel_bad = 0
    for si, s in enumerate(seqs):
        L = ds.load(s)
        ga, m, dtf = L["ga"], L["m"], L["dtf"]
        gte = ga[m]
        n = len(gte)
        rows = np.nonzero(m)[0]
        mi = ho.match_idx(gte, dtf, TAU)
        hit = mi >= 0
        _, why = ho.recoverable(gte, hit, np.ones(n, bool))
        ever = np.zeros(n, bool); first = np.full(n, -1, np.int64); age = np.zeros(n); tl_eval = np.zeros(n, np.int64)
        order = np.lexsort((gte["t"], gte["track_id"]))
        for p, q in fl.groups(gte["track_id"][order]):
            idx = order[p:q]
            age[idx] = (gte["t"][idx] - gte["t"][idx[0]]) / 1e6
            tl_eval[idx] = len(idx)
            if hit[idx].any():
                ever[idx] = True
                first[idx] = idx[int(np.argmax(hit[idx]))]
        _, inv, cnt = np.unique(ga["track_id"], return_inverse=True, return_counts=True)
        tl = cnt[inv][m]
        raw = ds.z[s + "__dt"]
        o01 = ho.match_idx(ga, raw, OTHER_CONF) >= 0                 # every stored label, every stored detection
        hit_all = np.zeros(len(ga), bool); hit_all[rows[hit]] = True
        # detections >= 0.3 that belong to an object: matched to an evaluated box, or to any stored label
        owned = np.zeros(len(dtf), bool); owned[mi[hit]] = True
        mall = ho.match_idx(ga, dtf, TAU)
        owned[mall[mall >= 0]] = True
        F = crowd_feats(ho, ga, m, hit_all)
        vel = velocities(ga)
        if a.dataset == "onempx":                                      # the magnitude must be the ledger's speed
            sp = np.hypot(vel[:, 0], vel[:, 1])
            fin = np.isfinite(L["speed"])
            vel_bad += int((fin != np.isfinite(sp)).sum()) + int((np.abs(sp[fin] - L["speed"][fin]) > 1e-6).sum())
        pov, pne = F["p_ov"][m], F["p_near"][m]
        plo = np.where(pov >= 0, pov, np.where(F["dmin"][m] < 1.0, pne, -1))

        def pair(pidx: np.ndarray, what: str) -> np.ndarray:
            ok = pidx >= 0
            j = np.where(ok, pidx, 0)
            if what == "dv":
                d = np.hypot(vel[rows, 0] - vel[j, 0], vel[rows, 1] - vel[j, 1])
                return np.where(ok, d, np.nan)
            src = {"o01": o01, "hit": hit_all, "eval": m}[what]
            return ok & src[j]
        x0, y0, x1, y1 = gte["x"], gte["y"], gte["x"] + gte["w"], gte["y"] + gte["h"]
        trunc = (x0 <= EDGE_TOUCH) | (y0 <= EDGE_TOUCH) | (x1 >= ds.W - 1 - EDGE_TOUCH) | (y1 >= ds.H - 1 - EDGE_TOUCH)
        border8 = (x0 <= BORDER_PX) | (y0 <= BORDER_PX) | (x1 >= ds.W - BORDER_PX) | (y1 >= ds.H - BORDER_PX)
        size = np.sqrt(gte["w"].astype(np.float64) * gte["h"])
        szb = np.digitize(size, ds.size_edges)
        h = np.nonzero(hit)[0]
        if len(h):
            d_, g_ = dtf[mi[h]], gte[h]
            gw, gh = g_["w"].astype(np.float64), g_["h"].astype(np.float64)
            err.append(np.stack([((d_["x"] + d_["w"] / 2.0) - (g_["x"] + gw / 2)) / gw, ((d_["y"] + d_["h"] / 2.0) - (g_["y"] + gh / 2)) / gh,
                                 np.log(d_["w"] / gw), np.log(d_["h"] / gh), szb[h].astype(np.float64),
                                 (first[h] == h).astype(np.float64)], 1))
            tp_conf.append(dtf["class_confidence"][mi[h]])
            first_conf.append(dtf["class_confidence"][mi[h[first[h] == h]]])
        sm, cm, ov, fr = nms_stats(ho, raw)
        nms["same_max"] = max(nms["same_max"], sm); nms["cross_max"] = max(nms["cross_max"], cm)
        nms["pairs_over"] += ov; nms["frames"] += fr; nms["stored"] += len(raw)
        vals = {"seq": np.full(n, si, np.int64), "cls": gte["class_id"].astype(np.int64), "size": size,
                "gbin": L["gbin"][m].astype(np.int64),
                "n50": L["n50"][m].astype(np.int64) if L["n50"] is not None else np.full(n, -1, np.int64),
                "why": why.astype(np.int64), "hit": hit, "ever": ever, "age": age, "tl": tl.astype(np.int64), "tl_eval": tl_eval,
                "trunc": trunc, "border8": border8, "iou": F["iou"][m], "cover": F["cover"][m], "dmin": F["dmin"][m],
                "iou_same": F["iou_same"][m], "iou_hit": F["iou_hit"][m], "iou_same_hit": F["iou_same_hit"][m],
                "has_ov": pov >= 0, "has_lo": plo >= 0, "det_iou": best_same_det(ho, gte, dtf, TAU),
                "rawhit": ho.match_idx(gte, raw, TAU) >= 0,
                "rawany": best_same_det(ho, gte, raw, 0.0),              # every stored detection, any confidence, unfiltered
                "raw11": (ho.match_idx(ga, raw, 0.0) >= 0)[m],            # the same one-to-one (greedy over every label)
                "det_iou_other": best_same_det(ho, gte, dtf, TAU, owned),  # for a MISSED box: another object's detection
                "det_iou_unm": best_same_det(ho, gte, dtf, TAU, ~owned),   # a detection matched to no label
                "dv_ov": pair(pov, "dv"), "dv_lo": pair(plo, "dv"), "o01_ov": pair(pov, "o01"), "o01_lo": pair(plo, "o01"),
                "ohit_ov": pair(pov, "hit"), "oeval_ov": pair(pov, "eval"),
                "subconf": fl.sub_conf(ho, gte, dtf, np.nonzero(~hit)[0], TAU), "speed": L["speed"][m].astype(np.float64)}
        for k in cols:
            BX[k].append(vals[k])
        P[s] = {"ga": ga, "gte": gte, "dtf": dtf, "why": why, "szb": szb}
        if si % 10 == 9 or si + 1 == S:
            print(f"pass 1 {si + 1}/{S} sequences {time.time() - t0:.0f} s", flush=True)
    X = {k: np.concatenate(v) for k, v in BX.items()}
    off = np.cumsum([0] + [len(P[s]["gte"]) for s in seqs])
    N = len(X["why"])
    nev, hitm = X["why"] == 2, X["hit"]
    n_nev = int(nev.sum())
    szb = np.digitize(X["size"], ds.size_edges)
    has_n50 = bool((X["n50"] >= 0).all())
    err = np.concatenate(err) if err else np.zeros((0, 6))
    tp_conf = np.concatenate(tp_conf) if tp_conf else np.zeros(0)
    first_conf = np.concatenate(first_conf) if first_conf else np.zeros(0)
    med_tp = float(np.median(tp_conf)) if len(tp_conf) else TAU
    med_first = float(np.median(first_conf)) if len(first_conf) else TAU
    floor = float(min((float(P[s]["dtf"]["class_confidence"].min()) for s in seqs if len(P[s]["dtf"])), default=float("nan")))
    res: Dict = {"dataset": a.dataset, "run": a.run, "split": a.split, "sequences": S, "full_split": full, "smoke_limit": a.limit,
                 "seq_names": seqs, "tau": TAU, "bars": BARS, "stored_conf_floor": floor,
                 "base": {"boxes": N, "hit": int(hitm.sum()), "recall": fl.ratio(hitm.sum(), N), "never": n_nev,
                          "never_share_of_boxes": fl.ratio(n_nev, N), "never_later_detected": int((nev & X["ever"]).sum()),
                          "never_track_never_detected": int((nev & ~X["ever"]).sum()), "hold": int((X["why"] == 1).sum()),
                          "moved": int((X["why"] == 3).sum()), "median_tp_confidence": med_tp,
                          "median_first_hit_confidence": med_first, "first_hits": int(len(first_conf))}}
    b = res["base"]
    print(f"base: {N} evaluated boxes, recall {b['recall']:.3f}; never-detected {n_nev} ({100 * n_nev / max(N, 1):.1f}% of boxes) = "
          f"{b['never_later_detected']} track detected later + {b['never_track_never_detected']} track never detected; hold {b['hold']} "
          f"moved {b['moved']}; median TP confidence {med_tp:.3f}, median first-hit confidence {med_first:.3f} "
          f"({len(first_conf)} first hits); stored confidence floor {floor:.4f}", flush=True)
    if a.dataset == "onempx":
        print(f"CHECK velocity magnitude equals the ledger's speed: {'ok' if vel_bad == 0 else f'{vel_bad} MISMATCHES'}", flush=True)

    def seq_ci(colsl: List[np.ndarray], fn) -> List[float]:
        return fl.boot(fl.seq_counts(X["seq"], S, colsl), fn, rng)

    # ------------------------------------------------------------------ event sufficiency (ledger L3, level 0.9)
    # Size bins whose fitted recall never reaches 0.9 have no level.  Three treatments, all reported:
    #   default   such a bin counts as enough events (the first version of this script)
    #   fallback  it uses the highest level it does reach (0.8, else 0.7); no level at all: enough
    #   strict    it counts as NOT enough (the ledger's "limited or no level")
    ev_lim, ev_nolevel, ev_lim_fb = np.zeros(N, bool), np.zeros(N, bool), np.zeros(N, bool)
    if has_n50:
        fb = np.digitize(X["size"], ds.fit_edges)
        fits = {}
        for k in range(len(ds.fit_edges) + 1):
            mk = (fb == k) & ~nev
            f = fl.dose_fit(X["n50"][mk].astype(np.float64), hitm[mk])
            lv = None if f is None else f["level_e50"][EV_LEVEL]
            used, used_lv = lv, EV_LEVEL
            if f is not None and lv is None:
                for alt in sorted((L for L in f["level_e50"] if float(L) < float(EV_LEVEL)), key=float, reverse=True):
                    if f["level_e50"][alt] is not None:
                        used, used_lv = f["level_e50"][alt], alt
                        break
            fits[str(k)] = None if f is None else {"n": f["n"], "max_fit": f["max_fit"], "level_e50": lv, "levels": f["level_e50"],
                                                   "fallback_level": used_lv if lv is None and used is not None else None,
                                                   "fallback_e50": used if lv is None else None,
                                                   "never_boxes": int((nev & (fb == k)).sum())}
            if lv is None:
                ev_nolevel |= fb == k
                if used is not None:
                    ev_lim_fb |= (fb == k) & (X["n50"] < used)
            else:
                ev_lim |= (fb == k) & (X["n50"] < lv)
        res["evidence"] = {"level": EV_LEVEL, "fit_size_edges": list(ds.fit_edges), "fits": fits,
                           "never_evidence_limited": int((nev & ev_lim).sum()), "never_in_bins_without_level": int((nev & ev_nolevel).sum()),
                           "never_limited_at_the_fallback_level": int((nev & ev_lim_fb).sum())}
        ev_ok = ~ev_lim
        ev_treat = {"default (no-level bins count as enough)": ev_ok,
                    "fallback (no-level bins use the highest level they reach)": ~ev_lim & ~ev_lim_fb,
                    "strict (no-level bins count as not enough)": ~ev_lim & ~ev_nolevel}
        ev_note = "not evidence-limited at the ledger's 0.9 level (size bins that never reach 0.9 count as enough: 'default' treatment)"
        print(f"evidence (ledger L3, level {EV_LEVEL}): never-detected evidence-limited {int((nev & ev_lim).sum())} "
              f"({(nev & ev_lim).sum() / max(n_nev, 1):.3f}); in size bins that never reach the level {int((nev & ev_nolevel).sum())}, of "
              f"which under the bin's fallback level {int((nev & ev_lim_fb).sum())}", flush=True)
        for k, f in fits.items():
            if f is not None:
                print(f"  fit bin {k}: n {f['n']} max fitted recall {f['max_fit']:.3f} levels {f['levels']} never-detected {f['never_boxes']}", flush=True)
    else:
        ev_ok = X["gbin"] > 0
        ev_treat = {"substitute (census bin not silent)": ev_ok}
        ev_note = "census bin not silent (no per-box event count is stored for this dataset: SUBSTITUTE for the ledger's level)"
        print("evidence: no per-box event count stored; 'enough events' = census bin not silent (substitute)", flush=True)
    # "no stored box": no stored same-class detection at IoU >= 0.5 at ANY confidence, among every stored detection (before
    # the evaluation size filter and the top-100 cap).  nobox_11 is the same one-to-one; nobox_led is the first version
    # (ledger's sub_conf: only detections under 0.3 that survive the size filter), kept for comparison.
    nobox = X["rawany"] < 0.5
    nobox_11 = ~X["raw11"]
    nobox_led = X["subconf"] < 0
    res["no_stored_box"] = {"definition": "no stored same-class detection at IoU >= 0.5 at any confidence (every stored detection)",
                            "never": int((nev & nobox).sum()), "never_one_to_one": int((nev & nobox_11).sum()),
                            "never_ledger_style_sub_conf": int((nev & nobox_led).sum()),
                            "never_ledger_style_but_has_a_stored_box": int((nev & nobox_led & ~nobox).sum()),
                            "never_matched_by_a_stored_detection_ge_0.3_under_the_size_filter": int((nev & X["rawhit"]).sum())}
    print(f"no stored box (any confidence, unfiltered): {int((nev & nobox).sum())} of {n_nev} never-detected; one-to-one "
          f"{int((nev & nobox_11).sum())}; ledger-style (sub-0.3, size-filtered) {int((nev & nobox_led).sum())}, of which "
          f"{int((nev & nobox_led & ~nobox).sum())} do have a stored box", flush=True)
    few = (X["n50"] <= N50_FEW) if has_n50 else np.zeros(N, bool)          # about < 5 sensor events
    few5 = (X["n50"] < N50_MIN) if has_n50 else np.zeros(N, bool)          # < 5 stored counts, about < 20 sensor events

    # ------------------------------------------------------------------ (a) strata
    crowd_lo = (X["iou"] > 0) | (X["dmin"] < 1.0)
    crowd_st = (X["iou"] >= CROWD_IOU) | (X["cover"] >= CROWD_COVER)
    crowd_det = X["iou_hit"] > 0
    sizefilt = ~hitm & X["rawhit"]          # a stored detection >= 0.3 matches the box, but the evaluation filter drops it
    lenb = np.digitize(X["tl"], LEN_EDGES)
    ageb = np.digitize(X["age"], AGE_EDGES)
    invalid = (X["tl"] <= SHORT_TRACK) | few
    G: List[Tuple[str, List[Tuple[str, np.ndarray]]]] = [
        ("all", [("all", np.ones(N, bool))]),
        ("track", [("detected later", X["ever"]), ("never detected", ~X["ever"])]),
        ("size", [(nm, szb == k) for k, nm in enumerate(ds.size_names)]),
        ("class", [(nm, X["cls"] == k) for k, nm in enumerate(ds.classes)]),
        ("track length", [(nm, lenb == k) for k, nm in enumerate(LEN_NAMES)]),
        ("truncation", [("touches the frame edge", X["trunc"]), ("inside", ~X["trunc"])]),
        ("border 8 px", [("border", X["border8"]), ("interior", ~X["border8"])]),
        ("crowd loose", [("crowded", crowd_lo), ("alone", ~crowd_lo)]),
        ("crowd strict", [("crowded", crowd_st), ("alone", ~crowd_st)]),
        ("overlapped by a detected object", [("yes", crowd_det), ("no", ~crowd_det)]),
        ("detection under the size filter", [("yes", sizefilt), ("no", ~sizefilt)]),
        ("event level", [(nm, X["gbin"] == k) for k, nm in enumerate(fl.BINS)]),
        ("track age", [(nm, ageb == k) for k, nm in enumerate(AGE_NAMES)])]
    if has_n50:
        G += [("stored counts in the box", [(f"<= {N50_FEW} (about < 5 sensor events)", few),
                                            (f"{N50_FEW + 1}-{N50_MIN - 1} (about 5-20 sensor events)", few5 & ~few),
                                            (f">= {N50_MIN}", ~few5)]),
              ("evidence", [("limited at 0.9", ev_lim), ("no 0.9 level, under the fallback level", ev_lim_fb),
                            ("no 0.9 level, over the fallback level", ev_nolevel & ~ev_lim_fb), ("not limited", ~ev_lim & ~ev_nolevel)]),
              ("label validity proxy", [(f"track <= {SHORT_TRACK} labels or <= {N50_FEW} stored count", invalid), ("neither", ~invalid)])]
    no_ceiling = {"border 8 px"}                                       # counted for the reference check only
    strata: Dict[str, Dict[str, Dict]] = {}
    masks: Dict[str, np.ndarray] = {}
    for g, lst in G:
        strata[g] = {}
        for nm, mk in lst:
            k = int((nev & mk).sum())
            strata[g][nm] = {"boxes": int(mk.sum()), "share_of_boxes": fl.ratio(mk.sum(), N), "never": k,
                             "share_of_never": fl.ratio(k, n_nev), "share_of_never_ci95": seq_ci([nev & mk, nev], lambda t: t[0] / t[1]),
                             "never_rate": fl.ratio(k, mk.sum()), "recall": fl.ratio(hitm[mk].sum(), mk.sum())}
            if k and g not in no_ceiling:
                masks[f"gt|{g}|{nm}"] = mk
    res["strata"] = strata
    res["definitions"] = {"enough_events": ev_note, "crowd_loose": "IoU > 0 with another label of the frame, or centre closer than one box size",
                          "crowd_strict": f"IoU >= {CROWD_IOU} with another label, or >= {CROWD_COVER} of the box covered by the other labels",
                          "truncation": f"box within {EDGE_TOUCH} px of the frame edge (labels are clamped to W - 1, H - 1 at full resolution)",
                          "track_length": "labels of the track in the sequence's label file, before the evaluation filter"}

    # ------------------------------------------------------------------ (b) lane-head crowd tests
    strat = X["cls"] * n_sz + szb
    K = n_cls * n_sz

    def odds(t: np.ndarray) -> float:
        return (t[0] * t[3]) / (t[1] * t[2]) if t[1] * t[2] > 0 else float("nan")

    def mh(t: np.ndarray) -> float:
        T = t.reshape(K, 4)
        n_ = T.sum(1)
        ok = n_ > 0
        den = (T[ok, 1] * T[ok, 2] / n_[ok]).sum()
        return float((T[ok, 0] * T[ok, 3] / n_[ok]).sum() / den) if den > 0 else float("nan")

    def lane(pop: np.ndarray, crowd: np.ndarray, kind: str) -> Dict:
        has, dv, o01 = X[f"has_{kind}"], X[f"dv_{kind}"], X[f"o01_{kind}"]
        four = [pop & crowd, pop & ~crowd, hitm & crowd, hitm & ~crowd]
        C4 = fl.seq_counts(X["seq"], S, four)
        code = np.select(four, [0, 1, 2, 3], -1)
        M = np.zeros((S, K * 4))
        ok = code >= 0
        np.add.at(M, (X["seq"][ok], strat[ok] * 4 + code[ok]), 1)
        pairs = pop & crowd & has
        known = pairs & np.isfinite(dv)
        sep = known & (dv >= DV_MIN)
        s3 = pairs & o01
        pool = sep & o01
        n_pop = int(pop.sum())
        o = {"population": n_pop, "population_share_of_test_boxes": fl.ratio(n_pop, N),
             "step1_crowd_share": fl.ratio(four[0].sum(), n_pop), "step1_crowd_share_ci95": fl.boot(C4, lambda t: t[0] / (t[0] + t[1]), rng),
             "crowd_share_of_detected": fl.ratio(four[2].sum(), hitm.sum()),
             "odds_ratio": odds(C4.sum(0)), "odds_ratio_ci95": fl.boot(C4, odds, rng),
             "odds_ratio_mh_class_size": mh(M.sum(0)), "odds_ratio_mh_ci95": fl.boot(M, mh, rng),
             "pairs": int(pairs.sum()), "pairs_velocity_known": int(known.sum()),
             "step2_separable_share_of_known": fl.ratio(sep.sum(), known.sum()),
             "step2_ci95": seq_ci([sep, known], lambda t: t[0] / t[1]),
             "step2_separable_share_of_all_pairs": fl.ratio(sep.sum(), pairs.sum()),
             "relative_speed_px_per_50ms": fl.quant(dv[known]),
             "step3_other_box_detected_share": fl.ratio(s3.sum(), pairs.sum()),
             "step3_ci95": seq_ci([s3, pairs], lambda t: t[0] / t[1]),
             "pool": int(pool.sum()), "pool_share_of_test_boxes": fl.ratio(pool.sum(), N),
             "pool_ci95": seq_ci([pool, np.ones(N, bool)], lambda t: t[0] / t[1]),
             "crowded_never_share_of_test_boxes": fl.ratio(four[0].sum(), N)}
        o["pass"] = {"step1_share": bool((o["step1_crowd_share"] or 0) >= BARS["crowd_share"]),
                     "step1_odds_ratio_mh": bool(np.nan_to_num(o["odds_ratio_mh_class_size"]) >= BARS["odds_ratio"]),
                     "step1_odds_ratio_crude": bool(np.nan_to_num(o["odds_ratio"]) >= BARS["odds_ratio"]),
                     "step2": bool((o["step2_separable_share_of_known"] or 0) >= BARS["pairs_separable"]),
                     "step3": bool((o["step3_other_box_detected_share"] or 0) >= BARS["other_box_detected"]),
                     "pool": bool((o["pool_share_of_test_boxes"] or 0) >= BARS["pool_share_of_test_boxes"])}
        rest = bool(o["pass"]["step1_share"] and o["pass"]["step2"] and o["pass"]["step3"] and o["pass"]["pool"])
        o["lane_head_open_mh"] = bool(rest and o["pass"]["step1_odds_ratio_mh"])
        o["lane_head_open_crude"] = bool(rest and o["pass"]["step1_odds_ratio_crude"])
        o["lane_head_open"] = o["lane_head_open_mh"]               # kept: the Mantel-Haenszel version
        o["_pool_mask"] = pool
        return o
    PRE, BRIEF = "enough events, no stored box | strict", "all never-detected | loose, overlapping pairs"
    pops = {"all never-detected": nev, "enough events, no stored box": nev & ev_ok & nobox}
    # "loose": pairs = the overlapping label, else the nearest centre (first version).  "loose, overlapping pairs": step 1
    # on loose crowding, steps 2-3 and the pool on the pairs that overlap (IoU > 0), as the task brief words them.
    crowds = {"loose": (crowd_lo, "lo"), "loose, overlapping pairs": (crowd_lo, "ov"), "strict": (crowd_st, "ov"),
              "overlap IoU>0": (X["iou"] > 0, "ov")}
    todo = [(pn, pm, cn, cm_, kind) for pn, pm in pops.items() for cn, (cm_, kind) in crowds.items()]
    # sensitivity of the pre-stated population (strict crowding only): the no-level treatment and the "no stored box" rule
    sens = {}
    for tn, tm in list(ev_treat.items())[1:]:
        sens[f"enough events [{tn.split(' (')[0]}], no stored box"] = nev & tm & nobox
    sens["enough events, no stored box one-to-one"] = nev & ev_ok & nobox_11
    sens["enough events, no box (first version: sub-0.3, size-filtered)"] = nev & ev_ok & nobox_led
    todo += [(pn, pm, "strict", crowd_st, "ov") for pn, pm in sens.items()]
    lane_res: Dict[str, Dict] = {}
    print(f"\n(b) lane-head crowd tests{smoke}.  Bars: crowd share >= {BARS['crowd_share']}, odds ratio >= {BARS['odds_ratio']}, pairs "
          f">= {DV_MIN} px/50 ms >= {BARS['pairs_separable']}, other box detected (>= {OTHER_CONF}) >= {BARS['other_box_detected']}, "
          f"pool >= {BARS['pool_share_of_test_boxes']} of test boxes ({int(round(BARS['pool_share_of_test_boxes'] * N))})", flush=True)
    print(f"{'population | crowding':72s} {'n':>6s} {'crowd':>6s} {'CI':>16s} {'of hits':>7s} {'OR':>5s} {'CI (crude)':>14s} {'OR MH':>5s} "
          f"{'CI (MH)':>14s} {'pairs':>6s} {'known':>6s} {'sep':>5s} {'CI':>16s} {'other':>5s} {'CI':>16s} {'pool':>6s} {'% test':>6s} "
          f"{'CI %':>14s} open(MH/crude)", flush=True)
    for pn, pm, cn, cm_, kind in todo:
        o = lane(pm, cm_, kind)
        key = f"{pn} | {cn}"
        if key == PRE:
            masks["gt|lane pool|proposal population, strict, all three steps"] = o["_pool_mask"]
        if key == BRIEF:
            masks["gt|lane pool|all never-detected, loose, all three steps"] = o["_pool_mask"]
        o.pop("_pool_mask")
        lane_res[key] = o
        print(f"{key:72s} {o['population']:6d} {f_(o['step1_crowd_share']):>6s} {ci_str(o['step1_crowd_share_ci95']):>16s} "
              f"{f_(o['crowd_share_of_detected']):>7s} {f_(o['odds_ratio'], 2):>5s} {ci_str(o['odds_ratio_ci95'], 2):>14s} "
              f"{f_(o['odds_ratio_mh_class_size'], 2):>5s} "
              f"{ci_str(o['odds_ratio_mh_ci95'], 2):>14s} {o['pairs']:6d} {o['pairs_velocity_known']:6d} "
              f"{f_(o['step2_separable_share_of_known']):>5s} {ci_str(o['step2_ci95']):>16s} {f_(o['step3_other_box_detected_share']):>5s} "
              f"{ci_str(o['step3_ci95']):>16s} {o['pool']:6d} {100 * (o['pool_share_of_test_boxes'] or 0):6.2f} "
              f"{ci_str([100 * v for v in o['pool_ci95']], 2):>14s} "
              f"{'yes' if o['lane_head_open_mh'] else 'no'}/{'yes' if o['lane_head_open_crude'] else 'no'}", flush=True)
    res["lane_head"] = {"tests": lane_res, "pre_stated": PRE, "task_brief": BRIEF,
                        "populations": {**{k: int(v.sum()) for k, v in pops.items()}, **{k: int(v.sum()) for k, v in sens.items()}},
                        "sensitivity_rows_of_the_pre_stated_population": [f"{k} | strict" for k in sens]}
    opens = {k: lane_res[k]["lane_head_open_mh"] or lane_res[k]["lane_head_open_crude"] for k in [PRE] + [f"{k} | strict" for k in sens]}
    res["lane_head"]["pre_stated_verdict_depends_on_definitions"] = bool(len(set(opens.values())) > 1)
    ovn = nev & X["has_ov"]
    res["lane_head"]["overlapped_never"] = {
        "n": int(ovn.sum()), "share_of_never": fl.ratio(ovn.sum(), n_nev), "other_box_evaluated": fl.ratio((ovn & X["oeval_ov"]).sum(), ovn.sum()),
        "other_box_hit_at_0.3": fl.ratio((ovn & X["ohit_ov"]).sum(), ovn.sum()),
        "other_box_detection_ge_0.1": fl.ratio((ovn & X["o01_ov"]).sum(), ovn.sum()),
        "overlapped_by_a_detected_object": {"never": fl.ratio((nev & crowd_det).sum(), n_nev), "hits": fl.ratio((hitm & crowd_det).sum(), hitm.sum())}}
    q = res["lane_head"]["overlapped_never"]
    print(f"overlapped never-detected boxes (IoU > 0 with another label): {q['n']} ({f_(q['share_of_never'])} of never); the other box is "
          f"evaluated {f_(q['other_box_evaluated'])}, hit at 0.3 {f_(q['other_box_hit_at_0.3'])}, has a detection >= {OTHER_CONF} "
          f"{f_(q['other_box_detection_ge_0.1'])}; overlapped by a DETECTED object: never {f_(q['overlapped_by_a_detected_object']['never'])} "
          f"vs hits {f_(q['overlapped_by_a_detected_object']['hits'])}", flush=True)

    # ------------------------------------------------------------------ (e) label validity, spectrum-gate count
    short = X["tl"] <= SHORT_TRACK
    dup = X["iou"] >= DUP_IOU

    def lv(mk: np.ndarray, pop: np.ndarray, with_ci: bool = True) -> Dict:
        o = {"n": int((pop & mk).sum()), "share": fl.ratio((pop & mk).sum(), pop.sum()), "share_among_hits": fl.ratio((hitm & mk).sum(), hitm.sum())}
        if with_ci:
            o["ci95"] = seq_ci([pop & mk, pop], lambda t: t[0] / t[1])
        return o
    val = {"track_le_2_labels": lv(short, nev), "track_le_2_evaluated_labels": lv(X["tl_eval"] <= SHORT_TRACK, nev),
           "near_duplicate_label_iou_ge_0.8": lv(dup, nev)}
    if has_n50:
        invalid5 = short | few5
        val.update({"le_1_stored_count (about < 5 sensor events; HEADLINE)": lv(few, nev),
                    "lt_5_stored_counts (about < 20 sensor events)": lv(few5, nev), "zero_stored_counts": lv(X["n50"] == 0, nev),
                    "short_or_le_1_stored_count (HEADLINE)": lv(invalid, nev),
                    "short_or_le_1, track never detected": lv(invalid, nev & ~X["ever"]),
                    "short_or_le_1, track detected later": lv(invalid, nev & X["ever"]),
                    "short_or_lt_5_stored_counts": lv(invalid5, nev),
                    "note": f"n50 sums the stored model input, which keeps one sensor pixel in {N50_KEEP} (nearest downsampling) and clips "
                            f"bins at 10: n50 <= {N50_FEW} stands for < 5 sensor events; an exact count needs the raw events"})
    else:
        val["note"] = "no per-box event count stored for this dataset: the '< 5 events' half of the proxy is not measured"
    res["label_validity"] = val
    print(f"\n(e) label-validity proxy{smoke} (share of never-detected boxes [per-sequence CI]; the same share among hits)", flush=True)
    for k, o in val.items():
        if isinstance(o, dict):
            print(f"  {k:56s} {o['n']:7d}  {f_(o['share'])} {ci_str(o.get('ci95'))}   hits {f_(o['share_among_hits'])}", flush=True)
    if has_n50:
        print(f"  note: {val['note']}", flush=True)
    if "pedestrian" in ds.classes:
        small_edge = 32.0 if a.dataset == "onempx" else float(ds.size_edges[0])
        ped = (X["cls"] == ds.classes.index("pedestrian")) & (X["size"] < small_edge)
        bar = BARS["spectrum_gate_share_of_test_boxes"]

        def spec(valid: np.ndarray, evm: np.ndarray) -> Dict:
            mk = nev & ped & valid & evm
            return {"n": int(mk.sum()), "share_of_test_boxes": fl.ratio(mk.sum(), N),
                    "ci95": seq_ci([mk, np.ones(N, bool)], lambda t: t[0] / t[1]), "also_no_stored_box": int((mk & nobox).sum()),
                    "runs": bool(mk.sum() / max(N, 1) >= bar)}
        variants = {}
        for vn, vm in ([(f"valid: track > {SHORT_TRACK} labels and > {N50_FEW} stored count", ~short & ~few),
                        (f"valid: track > {SHORT_TRACK} labels and >= {N50_MIN} stored counts", ~short & ~few5)] if has_n50
                       else [(f"valid: track > {SHORT_TRACK} labels", ~short)]):
            for tn, tm in ev_treat.items():
                variants[f"{vn} | enough events: {tn}"] = spec(vm, tm)
        head = spec(~short & ~few, ev_ok)
        runs_set = {v["runs"] for v in variants.values()}
        res["spectrum_gate"] = {"definition": f"never-detected pedestrians under {small_edge:g} px, track > {SHORT_TRACK} labels, > {N50_FEW} "
                                              f"stored count (when stored), {ev_note}",
                                **head, "bar": bar, "variants": variants,
                                "depends_on_the_no_level_treatment_or_validity_rule": bool(len(runs_set) > 1),
                                "small_pedestrians_never": int((nev & ped).sum()), "small_pedestrian_boxes": int(ped.sum()),
                                "small_pedestrians_never_share_of_test_boxes": fl.ratio((nev & ped).sum(), N)}
        o = res["spectrum_gate"]
        print(f"  residual-spectrum gate (bar {100 * bar:g}% of test boxes = {int(round(bar * N))}): never-detected small pedestrians "
              f"{o['small_pedestrians_never']} = {100 * o['small_pedestrians_never_share_of_test_boxes']:.2f}% of test boxes; valid and "
              f"event-sufficient:", flush=True)
        for vn, v in variants.items():
            print(f"    {vn:118s} {v['n']:6d} = {100 * v['share_of_test_boxes']:.2f}% {ci_str([100 * x for x in v['ci95']], 2)} "
                  f"-> {'runs' if v['runs'] else 'does not run'}", flush=True)
        print(f"    -> {'DEPENDS on the treatment (variants disagree)' if len(runs_set) > 1 else 'the same verdict under every variant'}", flush=True)

    # ------------------------------------------------------------------ (d) free rival
    post = nms["same_max"] <= NMS_STORED + 0.01
    bound = nev & (X["iou_same_hit"] > NMS_STORED)
    res["nms_rival"] = {"stored_detections": nms["stored"], "frames": nms["frames"], "max_same_class_iou_in_a_frame": nms["same_max"],
                        "max_cross_class_iou_in_a_frame": nms["cross_max"], "same_class_pairs_over_0.45": nms["pairs_over"],
                        "stored_are_post_nms": bool(post), "rival_run": False,
                        "verdict": ("stored detections are post-NMS at IoU 0.45 (class-aware): NMS at 0.65 or Soft-NMS cannot be re-run from "
                                    "the stored files; it needs a pre-NMS dump (GPU)") if post else
                                   ("stored detections hold same-class pairs over IoU 0.45, but they are the output of the host's own "
                                    "post-processing; a re-run at 0.65 is not implemented here"),
                        "bound_never_with_same_class_hit_gt_iou_gt_0.45": int(bound.sum()),
                        "bound_share_of_never": fl.ratio(bound.sum(), n_nev), "bound_share_of_test_boxes": fl.ratio(bound.sum(), N),
                        "of_which_iou_le_0.65": int((bound & (X["iou_same_hit"] <= NMS_RIVAL)).sum()),
                        "all_misses_with_same_class_hit_gt_iou_gt_0.45": int((~hitm & (X["iou_same_hit"] > NMS_STORED)).sum())}
    o = res["nms_rival"]
    # the labels themselves: same-class label pairs over the NMS threshold; and the detection an NMS would compare a
    # correct box with: a same-class detection >= 0.3 that belongs to ANOTHER label (matched to it), at IoU > 0.45 to the
    # never-detected GT box.  A detection matched to no label at IoU 0.45-0.5 is a badly localised detection of the
    # object itself, not a suppressor: counted apart as a localisation near-miss.
    dbound = nev & (X["det_iou_other"] > NMS_STORED)
    nearm = nev & (X["det_iou_unm"] > NMS_STORED)
    o.update({"labels_max_same_class_iou": float(X["iou_same"].max()) if N else None,
              "boxes_with_same_class_label_iou_gt_0.45": int((X["iou_same"] > NMS_STORED).sum()),
              "never_with_same_class_label_iou_gt_0.45": int((nev & (X["iou_same"] > NMS_STORED)).sum()),
              "det_bound_never_with_another_objects_detection_iou_gt_0.45": int(dbound.sum()),
              "det_bound_share_of_never": fl.ratio(dbound.sum(), n_nev), "det_bound_share_of_test_boxes": fl.ratio(dbound.sum(), N),
              "det_bound_of_which_iou_le_0.65": int((dbound & (X["det_iou_other"] <= NMS_RIVAL)).sum()),
              "det_bound_ci95_share_of_never": seq_ci([dbound, nev], lambda t: t[0] / t[1]),
              "localisation_near_miss_unmatched_detection_iou_0.45_0.5": int(nearm.sum()),
              "localisation_near_miss_share_of_never": fl.ratio(nearm.sum(), n_nev),
              "first_version_any_same_class_detection_iou_gt_0.45": int((nev & (X["det_iou"] > NMS_STORED)).sum())})
    print(f"\n(d) free rival{smoke}: {o['stored_detections']} stored detections in {o['frames']} frames; largest same-class IoU inside a "
          f"frame {o['max_same_class_iou_in_a_frame']:.3f} (cross-class {o['max_cross_class_iou_in_a_frame']:.3f}); same-class pairs over "
          f"0.45: {o['same_class_pairs_over_0.45']}\n    -> {o['verdict']}\n    bound from the labels: never-detected boxes whose GT box "
          f"overlaps a same-class HIT GT box at IoU > 0.45: {o['bound_never_with_same_class_hit_gt_iou_gt_0.45']} "
          f"({f_(o['bound_share_of_never'])} of never, {100 * (o['bound_share_of_test_boxes'] or 0):.2f}% of test boxes), of which IoU <= "
          f"0.65: {o['of_which_iou_le_0.65']}; all misses: {o['all_misses_with_same_class_hit_gt_iou_gt_0.45']}; the labels' largest "
          f"same-class IoU is {f_(o['labels_max_same_class_iou'])} ({o['boxes_with_same_class_label_iou_gt_0.45']} evaluated boxes over 0.45)\n"
          f"    bound from the detections: never-detected boxes with ANOTHER object's same-class detection >= {TAU} at IoU > 0.45 to "
          f"their GT box (the box a correct detection would be suppressed by): {o['det_bound_never_with_another_objects_detection_iou_gt_0.45']} "
          f"({f_(o['det_bound_share_of_never'])} of never {ci_str(o['det_bound_ci95_share_of_never'])}, "
          f"{100 * (o['det_bound_share_of_test_boxes'] or 0):.2f}% of test boxes), of which IoU <= 0.65 (the part NMS 0.65 could free): "
          f"{o['det_bound_of_which_iou_le_0.65']}; localisation near-misses (a detection matched to no label at IoU 0.45-0.5): "
          f"{o['localisation_near_miss_unmatched_detection_iou_0.45_0.5']} ({f_(o['localisation_near_miss_share_of_never'])} of never); "
          f"first version (any same-class detection): {o['first_version_any_same_class_detection_iou_gt_0.45']}", flush=True)

    def dump() -> None:
        with open(out_path, "w") as f:
            json.dump(fl.clean(res), f, indent=1)
    dump()


    def print_strata(head: str) -> None:
        print(f"\n(a) strata of the never-detected boxes{smoke}: {head}", flush=True)
        print(f"{'group':32s} {'stratum':44s} {'boxes':>7s} {'never':>6s} {'of never':>8s} {'CI':>16s} {'rate':>6s} {'mAP':>6s} {'d mAP':>6s} "
              f"{'d AP50':>6s} {'added':>6s} {'raised':>6s}", flush=True)
        for g, lst in G:
            for nm, _ in lst:
                o = strata[g][nm]
                c = o.get("ceiling")
                print(f"{g:32s} {nm:44s} {o['boxes']:7d} {o['never']:6d} {f_(o['share_of_never']):>8s} {ci_str(o['share_of_never_ci95']):>16s} "
                      f"{f_(o['never_rate']):>6s} " + (f"{100 * c['AP']:6.2f} {c['delta_mAP_points']:+6.2f} {c['delta_AP50_points']:+6.2f} "
                                                       f"{c['added']:6d} {c['raised']:6d}" if c else f"{'-':>6s}"), flush=True)
    if a.no_map:
        print_strata("counts only (--no-map)")

    # ------------------------------------------------------------------ arms
    arms: Dict[str, Dict] = {"base": {"kind": "base", "boot": True}}
    if not a.no_map:
        for name, mk in masks.items():
            items = {}
            for si, s in enumerate(seqs):
                p = P[s]
                sel = np.nonzero((p["why"] == 2) & mk[off[si]:off[si + 1]])[0]
                if len(sel):
                    g = p["gte"]
                    items[s] = [(int(i), (float(g["x"][i]), float(g["y"][i]), float(g["w"][i]), float(g["h"][i])), med_tp) for i in sel]
            arms[name] = {"kind": "items", "items": items, "boot": name == "gt|all|all", "given": int((nev & mk).sum())}
        # realistic boxes
        base_tp, base_fp = np.zeros(n_cls, np.int64), np.zeros(n_cls, np.int64)
        for s in seqs:
            _, tp, fp = prec_counts(ho, P[s]["gte"], P[s]["dtf"], n_cls)
            base_tp += tp; base_fp += fp
        assert int(base_tp.sum()) == int(hitm.sum())

        def pools_of(sel: np.ndarray) -> Tuple[List[np.ndarray], List[int]]:
            out, cnt = [], []
            for k in range(n_sz):
                e = err[sel & (err[:, 4] == k), :4]
                cnt.append(int(len(e)))
                out.append(e if len(e) >= 50 else err[sel, :4])              # too few hits in the bin: every size
            return out, cnt
        pool_all, cnt_all = pools_of(np.ones(len(err), bool))
        pool_first, cnt_first = pools_of(err[:, 5] > 0)
        real: Dict[str, Dict] = {"error_pool_hits_by_size_bin": dict(zip(ds.size_names, cnt_all)),
                                 "error_pool_first_hits_by_size_bin": dict(zip(ds.size_names, cnt_first)),
                                 "confidence": med_first, "base_tp_by_class": base_tp.tolist(), "base_fp_by_class": base_fp.tolist(),
                                 "arms": {}}
        specs = [("gt_cfirst", None, med_first, True, False), ("jit", pool_all, med_first, False, True),
                 ("jitfirst", pool_first, med_first, False, True), ("jit_csamp", pool_all, first_conf, False, True),
                 ("jitkeep", pool_all, med_first, False, True)]
        for nm, pool, conf, gtb, keep_fp in specs:
            if not len(err) or n_nev == 0:
                continue
            D0, D1, info = realistic(ds, P, seqs, pool or pool_all, conf, a.seed, base_tp, base_fp, gt_box=gtb, keep=nm == "jitkeep")
            if nm in ("gt_cfirst", "jit"):
                arms[nm] = {"kind": "dets", "dets": D0, "boot": True}
            if keep_fp:
                arms[{"jit": "jit_fp", "jitfirst": "jitfirst_fp", "jit_csamp": "jit_fp_csamp", "jitkeep": "jitkeep_fp"}[nm]] = \
                    {"kind": "dets", "dets": D1, "boot": True}
            real["arms"][nm] = info
            pr = info["precision_by_class_then_all"]
            print(f"realistic {nm:10s}: given {info['boxes_given']} (added {info['added']}, raised {info['raised']}, dropped by the size "
                  f"filter {info['inserted_boxes_dropped_by_the_size_filter']}), new TP {info['new_true_positives']}, FPs added "
                  f"{info['false_positives_added']} (not placed {info['false_positives_not_placed']}); precision@0.3 all: base "
                  f"{f_(pr['base'][-1], 4)} inserted {f_(pr['inserted'][-1], 4)} with FPs {f_(pr['with_fp'][-1], 4)}; by class with FPs "
                  + " ".join(f"{f_(x, 4)}/{f_(y, 4)}" for x, y in zip(pr["with_fp"][:-1], pr["base"][:-1]))
                  + ("" if info["jitter_iou"] is None else f"; jitter IoU min {info['jitter_iou']['min']:.3f} median "
                     f"{info['jitter_iou']['median']:.3f}") + f" | {time.time() - t0:.0f} s", flush=True)
        res["realistic"] = real
        dump()

        # ------------------------------------------------------------------ COCO
        _CTX.update({"P": P, "seqs": seqs, "re": re_, "ho": ho, "Wm": Wm, "arms": arms})
        names = list(arms)
        R: Dict[str, Dict] = {}
        print(f"\nscoring {len(names)} arms with COCO, {a.workers} at a time, {0 if Wm is None else len(Wm)} sequence resamples on the "
              f"headline arms | {time.time() - t0:.0f} s", flush=True)
        if a.workers > 1:
            with mp.get_context("fork").Pool(a.workers, maxtasksperchild=1) as pool_:
                for r in pool_.imap_unordered(run_arm, names):
                    R[r["name"]] = r
                    print(f"  scored {r['name'][:60]:60s} mAP {100 * r['AP']:.2f} in {r['seconds']:.0f} s | {time.time() - t0:.0f} s", flush=True)
        else:
            for nm in names:
                R[nm] = run_arm(nm)
                print(f"  scored {nm[:60]:60s} mAP {100 * R[nm]['AP']:.2f} in {R[nm]['seconds']:.0f} s | {time.time() - t0:.0f} s", flush=True)
        base = R["base"]
        worst = max(abs(r["fast_minus_coco"]) for r in R.values() if r["fast_minus_coco"] is not None)
        res["fast_ap_max_abs_error"] = worst

        def delta(nm: str) -> Dict:
            r = R[nm]
            o = {"AP": r["AP"], "AP50": r["AP50"], "AP75": r["AP75"], "AP_by_class": r["AP_by_class"],
                 "delta_mAP_points": 100 * (r["AP"] - base["AP"]), "delta_AP50_points": 100 * (r["AP50"] - base["AP50"]),
                 "delta_AP75_points": 100 * (r["AP75"] - base["AP75"]),
                 "delta_by_class_points": {c: 100 * (r["AP_by_class"][c] - base["AP_by_class"][c]) for c in r["AP_by_class"]},
                 "added": r["added"], "raised": r["raised"]}
            if r["boot"] is not None and base["boot"] is not None:
                d = 100 * (r["boot"] - base["boot"])
                o["delta_mAP_ci95"] = [float(np.nanpercentile(d[:, 0], 2.5)), float(np.nanpercentile(d[:, 0], 97.5))]
                o["delta_AP50_ci95"] = [float(np.nanpercentile(d[:, 1], 2.5)), float(np.nanpercentile(d[:, 1], 97.5))]
            return o
        res["map_base"] = {"AP": base["AP"], "AP50": base["AP50"], "AP75": base["AP75"], "AP_by_class": base["AP_by_class"]}
        for g, lst in G:
            for nm, _ in lst:
                if f"gt|{g}|{nm}" in R:
                    strata[g][nm]["ceiling"] = delta(f"gt|{g}|{nm}")
        print_strata(f"base mAP {100 * base['AP']:.2f} AP50 {100 * base['AP50']:.2f}; ceilings insert the GT box at confidence "
                     f"{med_tp:.3f} for the never-detected boxes of the stratum only")
        res["lane_head"]["pool_ceilings_gt_box"] = {}
        for key in R:
            if key.startswith("gt|lane pool|"):
                o = delta(key)
                res["lane_head"]["pool_ceilings_gt_box"][key.split("|", 2)[2]] = {"boxes": arms[key]["given"], **o}
                print(f"{'lane pool (GT box ceiling)':32s} {key.split('|', 2)[2]:44s} {'':7s} {arms[key]['given']:6d} "
                      f"{f_(arms[key]['given'] / max(n_nev, 1)):>8s} {'':16s} {'':6s} {100 * o['AP']:6.2f} {o['delta_mAP_points']:+6.2f} "
                      f"{o['delta_AP50_points']:+6.2f} {o['added']:6d} {o['raised']:6d}", flush=True)
        print(f"\n(c) realistic-box ceiling{smoke}: all {n_nev} never-detected boxes, bar +{BARS['realistic_ceiling_mAP_points']} mAP", flush=True)
        print(f"{'arm':14s} {'mAP':>6s} {'d mAP':>6s} {'95% CI':>16s} {'d AP50':>6s} {'d AP75':>6s}  " + "  ".join(f"d {c}" for c in ds.classes), flush=True)
        heads = [("gt|all|all", "gt_all"), ("gt_cfirst", "gt_cfirst"), ("jit", "jit"), ("jit_fp", "jit_fp"),
                 ("jitfirst_fp", "jitfirst_fp"), ("jit_fp_csamp", "jit_fp_csamp"), ("jitkeep_fp", "jitkeep_fp")]
        res["realistic"]["map"] = {}
        for key, nm in heads:
            if key not in R:
                continue
            o = delta(key)
            res["realistic"]["map"][nm] = o
            print(f"{nm:14s} {100 * o['AP']:6.2f} {o['delta_mAP_points']:+6.2f} {ci_str(o.get('delta_mAP_ci95'), 2):>16s} "
                  f"{o['delta_AP50_points']:+6.2f} {o['delta_AP75_points']:+6.2f}  "
                  + "  ".join(f"{o['delta_by_class_points'][c]:+.2f}" for c in ds.classes), flush=True)
        print(f"fast AP from COCO's matches vs pycocotools: largest difference {worst:.2e}", flush=True)
        if "jit_fp" in res["realistic"]["map"]:
            o = res["realistic"]["map"]["jit_fp"]
            res["realistic"]["verdict"] = {"delta_mAP_points": o["delta_mAP_points"], "ci95": o.get("delta_mAP_ci95"),
                                           "bar": BARS["realistic_ceiling_mAP_points"],
                                           "under_bar_closes_cell_D": bool(o["delta_mAP_points"] < BARS["realistic_ceiling_mAP_points"])}

    # ------------------------------------------------------------------ reference checks (read only)
    refs = []
    for f in sorted(glob.glob(os.path.join(RUNS, "measure/d5/ledger_*.json")) + glob.glob(os.path.join(RUNS, "measure/d5_smoke/*.json"))):
        try:
            r = json.load(open(f))
        except (OSError, ValueError):
            continue
        if r.get("run") != a.run or r.get("split") != a.split or r.get("seq_names") != seqs:
            continue
        pairs = [("boxes", N, r["base"]["boxes"]), ("never", n_nev, r["base"]["miss_never"]),
                 ("never_later", res["base"]["never_later_detected"], r["base"]["never_later_detected"])]
        if "evidence" in res and "L3_L4" in r:
            pairs.append(("evidence_limited_0.9", res["evidence"]["never_evidence_limited"], r["L3_L4"]["levels"]["0.9"]["never"]["evidence_limited"]))
        d = r.get("L2", {}).get("variants", {})
        if "map_base" in res and "AP" in d.get("base", {}):
            pairs.append(("base mAP", round(100 * res["map_base"]["AP"], 3), round(100 * d["base"]["AP"], 3)))
            c = strata["all"]["all"].get("ceiling")
            if c and "AP" in d.get("d_gt_all_never", {}):
                pairs.append(("GT-insert mAP (ledger d)", round(100 * c["AP"], 3), round(100 * d["d_gt_all_never"]["AP"], 3)))
                pairs.append(("GT-insert added", c["added"], d["d_gt_all_never"]["added"]))
        for k, got, want in pairs:
            ok = got == want
            refs.append({"file": os.path.relpath(f, RUNS), "what": k, "got": got, "expected": want, "ok": bool(ok)})
            print(f"REF {os.path.basename(f)} {k}: {got} expected {want} -> {'ok' if ok else 'MISMATCH'}", flush=True)
    if full and a.dataset == "onempx":
        for f in sorted(glob.glob(os.path.join(RUNS, "measure/onempx/misses_*.json"))):
            try:
                r = json.load(open(f))
            except (OSError, ValueError):
                continue
            if r.get("run") == a.run and r.get("split") == a.split:
                c = r["cells"]["border"]
                o = strata["border 8 px"]["border"]
                ok = (o["boxes"], o["never"]) == (c["n"], c["never"])
                refs.append({"file": os.path.relpath(f, RUNS), "what": "border 8 px (boxes, never)", "got": [o["boxes"], o["never"]],
                             "expected": [c["n"], c["never"]], "ok": bool(ok)})
                print(f"REF {os.path.basename(f)} border 8 px boxes / never: {o['boxes']} / {o['never']} expected {c['n']} / {c['never']} -> "
                      f"{'ok' if ok else 'MISMATCH'}", flush=True)
    if not refs:
        print("REF: no stored result with the same run and sequence list to compare with", flush=True)
    res["reference_checks"] = refs

    # ------------------------------------------------------------------ gates
    pre, brief = lane_res[res["lane_head"]["pre_stated"]], lane_res[res["lane_head"]["task_brief"]]

    def gate_row(o: Dict) -> Dict:
        return {"population": o["population"], "crowd_share": o["step1_crowd_share"], "crowd_share_of_detected": o["crowd_share_of_detected"],
                "odds_ratio_crude": o["odds_ratio"], "odds_ratio_mh": o["odds_ratio_mh_class_size"],
                "pairs_separable": o["step2_separable_share_of_known"], "other_box_detected": o["step3_other_box_detected_share"],
                "pool": o["pool"], "pool_share_of_test_boxes": o["pool_share_of_test_boxes"], "pass": o["pass"],
                "open_with_mh_odds_ratio": o["lane_head_open_mh"], "open_with_crude_odds_ratio": o["lane_head_open_crude"]}
    sp = res.get("spectrum_gate")
    gates = {"smoke": not full,
             "lane_head_pre_stated (strict crowding; enough events, no stored box at any confidence; MH odds ratio)": gate_row(pre),
             "lane_head_task_brief (loose crowding on all never-detected; steps 2-3 and pool on overlapping pairs; crude odds ratio)":
                 gate_row(brief),
             "lane_head_pre_stated_sensitivity": {k: gate_row(lane_res[k]) for k in res["lane_head"]["sensitivity_rows_of_the_pre_stated_population"]},
             "lane_head_pre_stated_verdict_depends_on_definitions": res["lane_head"]["pre_stated_verdict_depends_on_definitions"],
             "realistic_ceiling": res.get("realistic", {}).get("verdict"),
             "spectrum_gate": None if sp is None else {
                 "share_of_test_boxes": sp["share_of_test_boxes"], "ci95": sp["ci95"], "bar": sp["bar"], "runs": sp["runs"],
                 "variants": {k: [v["share_of_test_boxes"], v["runs"]] for k, v in sp["variants"].items()},
                 "depends_on_the_no_level_treatment_or_validity_rule": sp["depends_on_the_no_level_treatment_or_validity_rule"]},
             "nms_rival_run": False}
    res["gates"] = gates
    print(f"\nGATES{' (SMOKE, not a verdict)' if not full else ''}", flush=True)
    for k, v in gates.items():
        print(f"  {k}: {json.dumps(fl.clean(v))}", flush=True)
    dump()
    print(f"wrote {out_path} | {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()

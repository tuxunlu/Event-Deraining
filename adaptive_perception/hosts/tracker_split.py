"""Perfect-tracker ceiling split (NOVELTY_GAIN.md, Part 3, step 2: decides cell C and ECPC step 0).  Measurement only,
on stored detections (CPU, through Slurm; submit from the shared hosts dir):

    RVT_DATA=rvt_etram sbatch --parsable -J trk_split_lstm --mem=32G --time=4:00:00 cpu_job.sbatch \
        ../../.claude/worktrees/event-extent-check/adaptive_perception/hosts/tracker_split.py --dataset etram \
        --run etram_lstm_s0 --out measure/gates2/tracker_split_etram_lstm_s0.json
    (same with --run etram_tespec_s0; smoke: --limit 3; reference numbers only: --ref-only)
    1 Mpx (parts a-d only, no RVT_DATA): --dataset onempx --run onempx_tespec

Boxes, hit rule and miss classes as first_detection_ledger.py / etram_map_ceiling.py: a GT box is hit by a same-class
detection with confidence >= 0.3 at IoU >= 0.5 (hold_oracle.match_idx). A missed box whose track was hit earlier is
    hold    the object has not moved since the last hit (IoU(GT then, GT now) >= 0.5), or
    moved   it has moved since (hold_oracle.recoverable classes 1 and 3).

(a) Ceiling arms (hold_oracle.oracle; a same-class box the detector already has on the object under 0.3 gets its
    confidence raised instead of a duplicate; GT identity and GT motion are used: upper bounds, not methods):
        track          every hold + moved box, last matched detection box carried with the GT motion ("detmove";
                       the earlier +3.09 on etram_lstm_s0)
        hold_last      hold boxes only, the last matched detection box where it was ("det"; the earlier +1.46)
        hold_carried   hold boxes only, carried box
        moved          moved boxes only, carried box
    Parts: mAP is not additive, so each part is given alone (arm - base) and as what the other part leaves
    (track - other arm). "moved part = track - hold_last" is the definition behind the report's whole moved part; it
    is an upper bound on the moved part, because it also holds the gain of carrying the hold boxes with the GT
    motion (hold_carried - hold_last). Consistent split: hold = hold_carried - base, moved = track - hold_carried.
    Fixed bar (NOVELTY_GAIN.md Part 3 step 2): kill cell C if the moved part outside test_day_005 / test_day_007 is
    under +1.5 mAP. The bar is read on the bar row; the two other definitions are printed next to it, and
    bar["robust"] says whether all three fall on the same side.
(b) The same per sequence; totals without --heavy (eTraM: test_day_005, test_day_007), without the two sequences with
    the most recovered hold boxes, without the two with the most recovered moved boxes (recovered = hits at IoU 0.5
    under hold_last / moved); share of each part's boxes, and of its recovered boxes, in the top 2 and top 5 sequences.
(c) Time since the last hit for the boxes of each part.
(d) GT-free floor: ByteTrack-style tracker on the stored detections. Tracks start on detections >= 0.3 and are
    continued by them (IoU >= 0.3 with the constant-velocity prediction, Hungarian), then by detections in [0.1, 0.3)
    (IoU >= 0.5). A confirmed track (>= --min-hits high matches) keeps its last high confidence x decay^k for up to
    max_age steps after its last high match (k = steps since then; step = label frame): a low-matched detection is
    raised to it, an unmatched track emits its box predicted at gain x velocity. Grid velocity gain (0 = the box stays,
    1 = constant velocity) x max_age x decay; best by mAP, overall and per gain (picked on the test set, so the floor
    is on the generous side). Precision of the re-emitted boxes = share that recover a missed GT box, given at any
    confidence and, as the matching convention asks, for boxes with confidence >= 0.3 only.
(f) Moved stratum (NOVELTY_GAIN.md Part 3 step 2, LATR line): on the moved part's boxes, the last matched detection
    box left where it was, against the same box carried with a causal velocity (from the track's earlier matched
    detections) and carried with the GT motion. Same boxes and confidences in every arm.
(e) Event-gated hold (etram_hold.py, mode event; eTraM only): the hold is re-run with a tag per raised / emitted box
    (checked equal to etram_hold.held_conf), and every box the evaluation sees is put in one class, in this order:
        correct            IoU >= 0.5 with a same-class GT box no live detection (>= 0.3) hit, one per GT box
        duplicate          IoU >= 0.5 with a same-class GT box already hit by a live detection or by a held box
        false_from_birth   the track never matched a GT box (none of its detections was the match of a GT box)
        stale_left         the track matched GT earlier; that GT track has no box at this time
        stale_moved        that GT track has a box at this time, IoU < 0.5 with the held box
        unscored           label frame without an evaluated GT box (the evaluation drops such frames)
    Delete-class mAP: the hold with one class removed (emitted boxes dropped, raised confidences restored).

mAP is the dataset's own COCO evaluation (rvt_eval.coco_map), run once per arm; subsets of sequences, per-sequence
values and the per-sequence bootstrap (95%, paired: the same sequence draws for every arm) are re-accumulated from the
per-image matches of that one evaluation, as COCOeval.accumulate does."""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np

SHARED_HOSTS = "/fs/nexus-scratch/tuxunlu/git/event-based-deraining/adaptive_perception/hosts"   # ledger, loaders
for p_ in (SHARED_HOSTS, os.path.dirname(os.path.abspath(__file__))):
    if p_ not in sys.path:
        sys.path.insert(0, p_)
import first_detection_ledger as fl  # noqa: E402

RUNS, TAU = fl.RUNS, fl.TAU
LOW = 0.1                                   # lowest confidence the tracker reads (eTraM detections are stored from 0.1)
IOU_HI, IOU_LO = 0.3, 0.5                   # tracker association gates (as etram_hold.py / rescore_gate.py)
GAP_EDGES, GAP_NAMES = (1, 3, 10, 30), ("<1s", "1-3s", "3-10s", "10-30s", ">30s")
HEAVY = {"etram": ("test_day_005", "test_day_007"), "onempx": ()}
BAR_MOVED = 1.5                             # NOVELTY_GAIN.md Part 3 step 2, fixed
REC_THR = np.linspace(0.0, 1.0, 101)
CODES = ("correct", "duplicate", "false_from_birth", "stale_left", "stale_moved", "unscored")
ITEM = np.dtype([("t", "<i8"), ("x", "<f4"), ("y", "<f4"), ("w", "<f4"), ("h", "<f4"), ("class_id", "<u4"),
                 ("conf", "<f8"), ("ever", "?"), ("gtid", "<i8"), ("k", "<i4")])
REF = {"etram_lstm_s0": {"ceiling": "measure/etram_gate/map_ceiling_track_lstm.json",
                         "hold": "measure/etram_gate/holdevent_lstm_rel0.10.json"},
       "etram_tespec_s0": {"ceiling": "measure/etram_gate/map_ceiling_tespec.json", "hold": None}}
PARTS = (("hold part alone, last box", "hold_last", "base"),
         ("hold part alone, carried box", "hold_carried", "base"),
         ("moved part alone, carried box", "moved", "base"),
         ("moved part = track - hold_last", "track", "hold_last"),
         ("moved part = track - hold_carried", "track", "hold_carried"),
         ("hold part = track - moved", "track", "moved"),
         ("track = both parts", "track", "base"))
# The bar row is the definition behind the report's "whole moved part" number. It is an UPPER BOUND on the moved part:
# track carries the hold boxes with the GT motion and hold_last leaves them where they were, so the difference also
# holds (hold_carried - hold_last). The consistent split is hold = hold_carried - base, moved = track - hold_carried.
BAR_ROW = "moved part = track - hold_last"
MOVED_ROWS = ("moved part = track - hold_last", "moved part = track - hold_carried", "moved part alone, carried box")
VEL_WINDOWS = (0.25, 0.5, 1.0)              # (f) causal velocity: seconds of earlier hits it is read from


# ============================================================================ AP re-accumulation
class Parts:
    """The per-image matches of one COCO evaluation, sorted by score once, with the sequence of every detection:
    AP for any weighting of the sequences (subset, single sequence, bootstrap draw) without matching again."""

    def __init__(self, ev, keys: List[Tuple[str, int]], seqs: List[str]) -> None:
        self.S = len(seqs)
        self.cls: List[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
        if ev is None:
            return
        p = ev.params
        I0, A0, maxd, T = len(ev._paramsEval.imgIds), len(p.areaRng), p.maxDets[-1], len(p.iouThrs)
        assert I0 == len(keys), (I0, len(keys))
        sidx = {s: i for i, s in enumerate(seqs)}
        for k in range(len(p.catIds)):
            sc, M, IG, sq = [], [], [], []
            npig = np.zeros(self.S)
            for i, (n, _) in enumerate(keys):
                e = ev.evalImgs[k * A0 * I0 + i]                      # area range 0 = all
                if e is None:
                    continue
                si = sidx[n]
                npig[si] += np.count_nonzero(np.asarray(e["gtIgnore"]) == 0)
                nd = min(len(e["dtScores"]), maxd)
                if nd == 0:
                    continue
                sc.append(np.asarray(e["dtScores"][:nd], np.float64))
                M.append(np.asarray(e["dtMatches"])[:, :nd] > 0)
                IG.append(np.asarray(e["dtIgnore"])[:, :nd].astype(bool))
                sq.append(np.full(nd, si, np.int32))
            if sc:
                s_ = np.concatenate(sc)
                o = np.argsort(-s_, kind="mergesort")
                m_, g_ = np.concatenate(M, 1)[:, o], np.concatenate(IG, 1)[:, o]
                self.cls.append((m_ & ~g_, ~m_ & ~g_, np.concatenate(sq)[o], npig))
            else:
                self.cls.append((np.zeros((T, 0), bool), np.zeros((T, 0), bool), np.zeros(0, np.int32), npig))

    def ap(self, w: Optional[np.ndarray] = None) -> np.ndarray:
        """(AP 0.5:0.95, AP50, AP75), mean over the classes that have GT, for sequence weights w (None: all)."""
        vals = []
        for tp, fp, sq, npig in self.cls:
            n = float(npig.sum() if w is None else (npig * w).sum())
            if n == 0:
                vals.append((np.nan, np.nan, np.nan))
                continue
            wd = None
            if w is not None:                                         # detections of sequences with weight 0 drop out
                wd = w[sq]
                nz = np.nonzero(wd)[0]
                tp, fp, wd = tp[:, nz], fp[:, nz], wd[nz]
            prec = np.zeros((tp.shape[0], len(REC_THR)))
            if tp.shape[1]:
                for t in range(tp.shape[0]):
                    a = np.cumsum(tp[t] if wd is None else tp[t] * wd, dtype=np.float64)
                    b = np.cumsum(fp[t] if wd is None else fp[t] * wd, dtype=np.float64)
                    pr = a / (a + b + np.spacing(1))
                    pr = np.maximum.accumulate(pr[::-1])[::-1]
                    ii = np.searchsorted(a / n, REC_THR, side="left")
                    ok = ii < len(pr)
                    prec[t, ok] = pr[ii[ok]]
            vals.append((prec.mean(), prec[0].mean(), prec[5].mean()))
        if not vals or all(np.isnan(v[0]) for v in vals):
            return np.full(3, np.nan)
        return np.nanmean(np.array(vals), 0)


def pf_mask(re_, b: np.ndarray) -> np.ndarray:
    """rvt_eval.prophesee_filter as a mask."""
    d2 = b["w"].astype(np.float64) ** 2 + b["h"].astype(np.float64) ** 2
    return (b["t"] > re_.SKIP_US) & (d2 >= re_.MIN_DIAG ** 2) & (b["w"] >= re_.MIN_SIDE) & (b["h"] >= re_.MIN_SIDE)


def ci(v: np.ndarray) -> List[float]:
    v = v[np.isfinite(v)]
    return [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))] if len(v) else [float("nan"), float("nan")]


def fci(c, scale: float = 1.0, nd: int = 2) -> str:
    if c is None or not np.all(np.isfinite(c)):
        return "[n/a]"
    return f"[{scale * c[0]:+.{nd}f}, {scale * c[1]:+.{nd}f}]"


# ============================================================================ re-emitted boxes: classes
def classify(ho, gte: np.ndarray, base_hit: np.ndarray, it: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Class code (index into CODES) per re-emitted box `it` (ITEM); order of the rules as in the module docstring.
    Second array: for stale_left boxes, True when the GT track has no later box either (the object is gone for good;
    False = the track is labelled again later, a gap in the labels or a passing occlusion)."""
    code = np.full(len(it), 5, np.int8)
    ended = np.zeros(len(it), bool)
    if len(it) == 0 or len(gte) == 0:
        return code, ended
    t_end: Dict[int, int] = {}
    for g, t in zip(gte["track_id"].tolist(), gte["t"].tolist()):
        if t > t_end.get(g, -1):
            t_end[g] = t
    gb, ib = ho.xyxy(gte), ho.xyxy(it)
    go = np.argsort(gte["t"], kind="stable")
    gts = gte["t"][go]
    io = np.argsort(it["t"], kind="stable")
    for a, b in fl.groups(it["t"][io]):
        ii = io[a:b]
        t = it["t"][ii[0]]
        gi = go[np.searchsorted(gts, t, "left"):np.searchsorted(gts, t, "right")]
        if len(gi) == 0:
            continue
        ii = ii[np.argsort(-it["conf"][ii], kind="stable")]
        iou = ho.box_iou(ib[ii], gb[gi])
        ok = (it["class_id"][ii][:, None] == gte["class_id"][gi][None]) & (iou >= 0.5)
        taken = base_hit[gi].copy()
        tids = set(gte["track_id"][gi].tolist())
        for r, j in enumerate(ii):
            free = ok[r] & ~taken
            if free.any():
                taken[int(np.argmax(np.where(free, iou[r], -1)))] = True
                code[j] = 0
            elif ok[r].any():
                code[j] = 1
            elif not it["ever"][j]:
                code[j] = 2
            elif int(it["gtid"][j]) in tids:
                code[j] = 4
            else:
                code[j] = 3
                ended[j] = t > t_end.get(int(it["gtid"][j]), -1)
    return code, ended


def det_to_gt(ho, gte: np.ndarray, d: np.ndarray, n: int, index: Optional[np.ndarray] = None) -> np.ndarray:
    """Per detection (of an array of length n): the evaluated GT box it is the match of (greedy by confidence over
    every detection >= LOW at IoU >= 0.5, same class; for detections >= 0.3 this is the hit rule), -1 = none.
    index: positions of d's rows in the length-n array."""
    out = np.full(n, -1, np.int64)
    mi = ho.match_idx(gte, d, LOW)
    g = np.nonzero(mi >= 0)[0]
    out[mi[g] if index is None else index[mi[g]]] = g
    return out


# ============================================================================ (f) carry with a causal velocity
def oracle_cv(ho, gt: np.ndarray, dtf: np.ndarray, mi: np.ndarray, rec: List[Tuple[int, int]], mask: np.ndarray,
              tau: float, win_s: Optional[float]) -> Tuple[np.ndarray, int, int]:
    """hold_oracle.oracle(kind="det") with the added box shifted by a causal constant velocity: the velocity is the
    centre displacement of the track's matched detections between the earliest hit within win_s seconds before the
    last hit and the last hit (no earlier hit in the window, or win_s None: velocity 0 = the fixed box). Size fixed.
    The raise rule (a detection under tau already on the object) is the oracle's own, the same in every arm."""
    d = dtf.copy()
    o = np.argsort(dtf["t"], kind="stable")
    st = dtf["t"][o]
    gbox, dbox = ho.xyxy(gt), ho.xyxy(dtf)
    dcx, dcy = (dbox[:, 0] + dbox[:, 2]) / 2, (dbox[:, 1] + dbox[:, 3]) / 2
    hits: Dict[int, Tuple[np.ndarray, np.ndarray]] = {}
    if win_s is not None:
        h = np.nonzero(mi >= 0)[0]
        h = h[np.lexsort((gt["t"][h], gt["track_id"][h]))]
        tid = gt["track_id"][h]
        cut = np.concatenate([[0], np.nonzero(np.diff(tid))[0] + 1, [len(h)]]) if len(h) else np.zeros(1, np.int64)
        for a_, b_ in zip(cut[:-1], cut[1:]):
            hits[int(tid[a_])] = (gt["t"][h[a_:b_]], h[a_:b_])
    used = np.zeros(len(dtf), bool)
    extra = []
    n_raise = 0
    for i, last in rec:
        if not mask[i]:
            continue
        src = dtf[mi[last]]
        t = gt["t"][i]
        c = o[np.searchsorted(st, t, "left"):np.searchsorted(st, t, "right")]
        c = c[(dtf["class_id"][c] == gt["class_id"][i]) & (dtf["class_confidence"][c] < tau) & ~used[c]]
        if len(c):
            iou = ho.box_iou(dbox[c], gbox[i:i + 1])[:, 0]
            if iou.max() >= 0.5:
                j = c[int(np.argmax(iou))]
                d["class_confidence"][j] = src["class_confidence"]
                used[j] = True
                n_raise += 1
                continue
        dx = dy = 0.0
        if win_s is not None:
            ht, hi_ = hits[int(gt["track_id"][last])]
            t1 = int(gt["t"][last])
            p_ = int(hi_[np.searchsorted(ht, t1 - int(win_s * 1e6), "left")])
            t0_ = int(gt["t"][p_])
            if p_ != last and t0_ < t1:
                k = (int(t) - t1) / (t1 - t0_)
                dx, dy = (dcx[mi[last]] - dcx[mi[p_]]) * k, (dcy[mi[last]] - dcy[mi[p_]]) * k
        e = np.zeros(1, dtf.dtype)
        e["x"], e["y"], e["w"], e["h"] = src["x"] + dx, src["y"] + dy, src["w"], src["h"]
        e["t"], e["class_id"], e["class_confidence"] = t, gt["class_id"][i], src["class_confidence"]
        extra.append(e)
    out = np.concatenate([d] + extra) if extra else d
    return np.sort(out, order="t", kind="stable"), len(extra), n_raise


# ============================================================================ (d) constant-velocity tracker
def cv_tracker(ho, lsa, dtf: np.ndarray, frames: np.ndarray, dgt: np.ndarray, gt_tid: np.ndarray, max_age: int,
               min_hits: int, W: int, H: int, gain: float = 1.0, tentative_age: int = 2
               ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """ByteTrack-style tracker with constant-velocity coasting (module docstring, d). GT enters only as a tag
    (ever / gtid of the track), never as a decision. Returns
        raised   ITEM per low-matched detection of a confirmed track within max_age (conf = the track's last high
                 confidence, k = steps since its last high match), and r_idx, its index into dtf
        emitted  ITEM per coasted box (same conf and k).
    gain scales the velocity in the prediction (0 = the box stays where it was; 1 = constant velocity; the velocity is
    a running mean, weight 0.5, of one-step centre differences). A track with fewer than min_hits high matches is
    dropped after tentative_age missed steps (ByteTrack drops unconfirmed tracks at once)."""
    box = ho.xyxy(dtf)
    conf = dtf["class_confidence"].astype(np.float64)
    cls = dtf["class_id"].astype(np.int64)
    use = conf >= LOW
    R: List[tuple] = []
    R_idx: List[int] = []
    E: List[tuple] = []
    for c in np.unique(cls[use]).tolist():
        ic = np.nonzero(use & (cls == c))[0]
        o = ic[np.argsort(dtf["t"][ic], kind="stable")]
        tt = dtf["t"][o]
        T_box, T_vel, T_t, T_conf = np.zeros((0, 4)), np.zeros((0, 2)), np.zeros(0), np.zeros(0)
        T_hits, T_age, T_k, T_nu = (np.zeros(0, np.int64) for _ in range(4))
        T_ever, T_gid = np.zeros(0, bool), np.zeros(0, np.int64)
        lo_all, hi_all = np.searchsorted(tt, frames, "left"), np.searchsorted(tt, frames, "right")
        for f, t in enumerate(frames):
            idx = o[lo_all[f]:hi_all[f]]
            n = len(T_t)
            if n == 0 and len(idx) == 0:
                continue
            ts = t / 1e6
            pred = T_box + gain * np.tile(T_vel, 2) * (ts - T_t)[:, None]
            cf = conf[idx]
            hi, lo = idx[cf >= TAU], idx[cf < TAU]
            matched = np.zeros(n, bool)
            used_hi = np.zeros(len(hi), bool)

            def update(i: int, j: int, high: bool) -> None:
                b = box[j]
                dt_ = ts - T_t[i]
                if dt_ > 0:
                    v = ((b[:2] + b[2:]) / 2 - (T_box[i, :2] + T_box[i, 2:]) / 2) / dt_
                    T_vel[i] = v if T_nu[i] == 0 else 0.5 * T_vel[i] + 0.5 * v
                    T_nu[i] += 1
                T_box[i], T_t[i], T_age[i] = b, ts, 0
                if high:
                    T_k[i], T_conf[i] = 0, conf[j]
                    T_hits[i] += 1
                else:
                    T_k[i] += 1

            def note(i: int, j: int) -> None:
                if dgt[j] >= 0:
                    T_ever[i], T_gid[i] = True, gt_tid[dgt[j]]

            if n and len(hi):
                iou = ho.box_iou(pred, box[hi])
                for i, j in zip(*lsa(-iou)):
                    if iou[i, j] >= IOU_HI:
                        matched[i] = used_hi[j] = True
                        update(i, hi[j], True)
                        note(i, hi[j])
            rem = np.nonzero(~matched)[0]
            if len(rem) and len(lo):
                iou = ho.box_iou(pred[rem], box[lo])
                for a_, j in zip(*lsa(-iou)):
                    if iou[a_, j] >= IOU_LO:
                        i = rem[a_]
                        matched[i] = True
                        update(i, lo[j], False)
                        if T_hits[i] >= min_hits and T_k[i] <= max_age:
                            b = box[lo[j]]
                            R.append((t, b[0], b[1], b[2] - b[0], b[3] - b[1], c, T_conf[i], T_ever[i], T_gid[i], T_k[i]))
                            R_idx.append(int(lo[j]))
                        note(i, lo[j])
            alive = np.ones(n, bool)
            for i in np.nonzero(~matched)[0]:
                T_age[i] += 1
                T_k[i] += 1
                b = pred[i]
                if (T_age[i] > max_age or (T_hits[i] < min_hits and T_age[i] > tentative_age)
                        or not (0 <= (b[0] + b[2]) / 2 <= W and 0 <= (b[1] + b[3]) / 2 <= H)):
                    alive[i] = False               # coasted out, unconfirmed and missed, or predicted out of the frame
                    continue
                if T_hits[i] >= min_hits and T_k[i] <= max_age:
                    E.append((t, b[0], b[1], b[2] - b[0], b[3] - b[1], c, T_conf[i], T_ever[i], T_gid[i], T_k[i]))
            new = hi[~used_hi]
            m = len(new)
            T_box = np.concatenate([T_box[alive], box[new]])
            T_vel = np.concatenate([T_vel[alive], np.zeros((m, 2))])
            T_t = np.concatenate([T_t[alive], np.full(m, ts)])
            T_conf = np.concatenate([T_conf[alive], conf[new]])
            T_hits = np.concatenate([T_hits[alive], np.ones(m, np.int64)])
            T_age = np.concatenate([T_age[alive], np.zeros(m, np.int64)])
            T_k = np.concatenate([T_k[alive], np.zeros(m, np.int64)])
            T_nu = np.concatenate([T_nu[alive], np.zeros(m, np.int64)])
            T_ever = np.concatenate([T_ever[alive], dgt[new] >= 0])
            g_new = np.full(m, -1, np.int64)
            if len(gt_tid):                                            # a sequence without evaluated GT: no tags
                g_new = np.where(dgt[new] >= 0, gt_tid[np.maximum(dgt[new], 0)], -1)
            T_gid = np.concatenate([T_gid[alive], g_new])
    return np.array(R, ITEM), np.array(R_idx, np.int64), np.array(E, ITEM)


# ============================================================================ (e) etram_hold.held_conf with tags
def held_conf_tagged(eh, dt: np.ndarray, tau: float, A: int, decay: float, gate, dgt: np.ndarray, gt_tid: np.ndarray):
    """etram_hold.held_conf (motion off), statement for statement, plus a tag per raised detection and per emitted
    box: whether the track ever matched GT and the GT track of its last match. Returns (r_item, r_idx, e_item,
    n_emitted_raw): raised detections whose confidence changed (conf = the new one), their index into dt, and the
    emitted boxes."""
    sg, rm = eh.sg, eh.rm
    d = dt.copy()
    ts = np.unique(dt["t"])
    R: List[tuple] = []
    R_idx: List[int] = []
    E: List[tuple] = []

    def note(tr: Dict, k: int) -> None:
        if dgt[k] >= 0:
            tr["ever"], tr["gid"] = True, int(gt_tid[dgt[k]])

    for c in np.unique(dt["class_id"]).tolist():
        ic = np.nonzero(dt["class_id"] == c)[0]
        dc = dt[ic]
        tracks: List[Dict] = []
        for t in ts:
            fi = ic[dc["t"] == t]
            conf = dt["class_confidence"][fi]
            hi_i, lo_i = fi[conf >= tau], fi[(conf >= sg.LOW_CONF) & (conf < tau)]
            dh, dlo = rm.xyxy(dt[hi_i]), rm.xyxy(dt[lo_i])
            pred = np.array([tr["box"] for tr in tracks]).reshape(-1, 4)
            mt, md = set(), set()
            s1 = sg.iou(pred, dh)
            if s1.size:
                r, cc = eh.linear_sum_assignment(-s1)
                for i, j in zip(r, cc):
                    if s1[i, j] >= 0.3:
                        mt.add(i); md.add(j)
                        tr = tracks[i]
                        tr["box"], tr["age"], tr["age_h"], tr["hits"] = dh[j], 0, 0, tr["hits"] + 1
                        tr["rel"] = False
                        tr["conf"] = float(dt["class_confidence"][hi_i[j]])
                        note(tr, hi_i[j])
            rem = [i for i in range(len(tracks)) if i not in mt]
            if rem and dlo.shape[0]:
                s2 = sg.iou(pred[rem], dlo)
                r, cc = eh.linear_sum_assignment(-s2)
                for a_, j in zip(r, cc):
                    if s2[a_, j] >= 0.5:
                        i = rem[a_]; mt.add(i)
                        tr = tracks[i]
                        tr["box"], tr["age"], tr["age_h"] = dlo[j], 0, tr["age_h"] + 1
                        if gate is not None and not tr.get("rel") and gate.active(int(t), tr["box"]):
                            tr["rel"] = True              # events in the box: the object is moving / changing
                        if tr["hits"] >= eh.MIN_HITS and tr["age_h"] <= A and not tr.get("rel"):
                            k = lo_i[j]
                            new = max(d["class_confidence"][k], tr["conf"] * decay ** tr["age_h"])
                            if new > d["class_confidence"][k]:
                                b = dlo[j]
                                R.append((int(t), b[0], b[1], b[2] - b[0], b[3] - b[1], c, float(new), tr["ever"],
                                          tr["gid"], tr["age_h"]))
                                R_idx.append(int(k))
                            d["class_confidence"][k] = new
                        note(tr, lo_i[j])
            for i, tr in enumerate(tracks):
                if i not in mt:
                    tr["age"] += 1; tr["age_h"] += 1
                    if gate is not None and not tr.get("rel") and gate.active(int(t), tr["box"]):
                        tr["rel"] = True
                    b = tr["box"]
                    if tr["hits"] >= eh.MIN_HITS and tr["age_h"] <= A and not tr.get("rel"):
                        E.append((int(t), b[0], b[1], b[2] - b[0], b[3] - b[1], c, tr["conf"] * decay ** tr["age_h"],
                                  tr["ever"], tr["gid"], tr["age_h"]))
            for j in range(dh.shape[0]):
                if j not in md:
                    tr = {"box": dh[j], "age": 0, "age_h": 0, "hits": 1, "vel": np.zeros(2), "n_upd": 0,
                          "conf": float(dt["class_confidence"][hi_i[j]]), "ever": False, "gid": -1}
                    note(tr, hi_i[j])
                    tracks.append(tr)
            tracks = [tr for tr in tracks if tr["age"] <= max(A, 1) and tr["age_h"] <= max(A, 1) + 200]
    return np.array(R, ITEM), np.array(R_idx, np.int64), np.array(E, ITEM)


def assemble(B: np.ndarray, r_item: np.ndarray, r_idx: np.ndarray, r_keep: np.ndarray, e_item: np.ndarray,
             e_keep: np.ndarray) -> np.ndarray:
    """Base detections B with the kept raised confidences applied and the kept emitted boxes added, sorted by time."""
    d = B.copy()
    k = r_idx[r_keep]
    d["class_confidence"][k] = np.maximum(d["class_confidence"][k], r_item["conf"][r_keep].astype(d["class_confidence"].dtype))
    e = np.zeros(int(e_keep.sum()), B.dtype)
    for f in ("t", "x", "y", "w", "h", "class_id"):
        e[f] = e_item[f][e_keep]
    e["class_confidence"] = e_item["conf"][e_keep]
    return np.sort(np.concatenate([d, e]), order="t", kind="stable")


# ============================================================================ main
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=("etram", "onempx"))
    ap.add_argument("--run", required=True)
    ap.add_argument("--split", default="test")
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int, default=0, help="first N sequences (smoke)")
    ap.add_argument("--seqs", nargs="*", default=None)
    ap.add_argument("--heavy", nargs="*", default=None, help="sequences left out in the 'no_heavy' totals")
    ap.add_argument("--n-boot", type=int, default=300, help="sequence resamples for the mAP intervals")
    ap.add_argument("--max-age", nargs="+", type=int, default=[5, 10, 20, 60])
    ap.add_argument("--decay", nargs="+", type=float, default=[1.0, 0.98, 0.95, 0.9])
    ap.add_argument("--vel-gain", nargs="+", type=float, default=[0.0, 0.5, 1.0],
                    help="tracker: scale of the velocity in the prediction (0 = zero-velocity hold, 1 = constant velocity)")
    ap.add_argument("--min-hits", type=int, default=3)
    ap.add_argument("--hold-A", type=int, default=200, help="event-gated hold length in windows (200 = 10 s)")
    ap.add_argument("--hold-decay", type=float, default=1.0)
    ap.add_argument("--hold-rel", type=float, default=0.10, help="event gate: release at box excess >= rel")
    ap.add_argument("--verify", type=int, default=3, help="sequences on which the tagged hold is compared to etram_hold")
    ap.add_argument("--skip", nargs="*", default=[], choices=("tracker", "hold"))
    ap.add_argument("--ref-only", action="store_true", help="only the arms with an earlier reference number, no bootstrap")
    a = ap.parse_args()
    if a.ref_only:
        a.n_boot = 0
    t0 = time.time()
    ds = fl.Etram(a.run, a.split) if a.dataset == "etram" else fl.OneMpx(a.run, a.split)
    ho, re_ = ds.ho, ds.re
    import rvt_mot  # noqa: F401  (importing real through it puts real/pydeps, where scipy lives, on sys.path)
    from scipy.optimize import linear_sum_assignment as lsa
    seqs = ds.seqs()
    full_split = not (a.limit or a.seqs)
    if a.seqs:
        seqs = [s for s in seqs if s in set(a.seqs)]
    if a.limit:
        seqs = seqs[:a.limit]
    S = len(seqs)
    heavy = list(HEAVY[a.dataset]) if a.heavy is None else a.heavy
    out_path = a.out if os.path.isabs(a.out) else os.path.join(RUNS, a.out)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    print(f"{a.dataset} {a.run}: {S} sequences{'' if full_split else ' (NOT the full split)'}, out {out_path}", flush=True)
    rng = np.random.default_rng(0)
    res: Dict = {"dataset": a.dataset, "run": a.run, "sequences": S, "full_split": full_split, "seq_names": seqs,
                 "tau": TAU, "heavy": heavy, "n_boot": a.n_boot, "checks": []}

    def save() -> None:
        json.dump(fl.clean(res), open(out_path, "w"), indent=1)

    def check(name: str, got, want, tol: float) -> None:
        ok = bool(abs(got - want) <= tol)
        res["checks"].append({"name": name, "got": got, "reference": want, "ok": ok})
        print(f"CHECK {name}: got {got:.4f} reference {want:.4f} -> {'OK' if ok else 'MISMATCH'}", flush=True)

    ref_c = ref_h = None
    if a.run in REF and a.split == "test":
        pc, ph = (os.path.join(RUNS, p) if p else None for p in (REF[a.run]["ceiling"], REF[a.run]["hold"]))
        ref_c = json.load(open(pc)) if pc and os.path.exists(pc) else None
        ref_h = json.load(open(ph)) if ph and os.path.exists(ph) else None

    # ------------------------------------------------------------------ pass 1: hits, parts, gaps
    P: Dict[str, Dict] = {}
    n_box, n_hit0 = np.zeros(S), np.zeros(S)
    n_part = {"hold": np.zeros(S), "moved": np.zeros(S)}
    n_never = np.zeros(S)
    gap = {k: np.zeros((S, len(GAP_NAMES))) for k in ("hold", "moved")}
    for si, s in enumerate(seqs):
        L = ds.load(s)
        m = L["m"]
        gte, dtf, speed = L["ga"][m], L["dtf"], L["speed"][m]
        mi = ho.match_idx(gte, dtf, TAU)
        hit = mi >= 0
        rec, why = ho.recoverable(gte, hit, np.ones(len(gte), bool), need_still=False)
        stat = np.isfinite(speed) & (speed < fl.STAT_SPEED)
        P[s] = {"ga": L["ga"], "gte": gte, "dtf": dtf, "mi": mi, "hit": hit, "why": why, "rec": rec, "stat": stat}
        n_box[si], n_hit0[si], n_never[si] = len(gte), hit.sum(), (why == 2).sum()
        n_part["hold"][si], n_part["moved"][si] = (why == 1).sum(), (why == 3).sum()
        for i, last in rec:
            g = int(np.digitize((gte["t"][i] - gte["t"][last]) / 1e6, GAP_EDGES))
            gap["hold" if why[i] == 1 else "moved"][si, g] += 1
        if ref_c is not None and s in ref_c.get("recoverable_stationary_per_seq", {}):
            check(f"{s} hold boxes on stationary objects", float(((why == 1) & stat).sum()),
                  float(ref_c["recoverable_stationary_per_seq"][s]), 0)
        if si % 10 == 9 or si + 1 == S:
            print(f"pass {si + 1}/{S} sequences {time.time() - t0:.0f} s", flush=True)
    N = n_box.sum()
    print(f"evaluated GT boxes {int(N)}: hit {int(n_hit0.sum())} ({n_hit0.sum() / N:.3f}), missed hold "
          f"{int(n_part['hold'].sum())} ({n_part['hold'].sum() / N:.3f}), missed moved {int(n_part['moved'].sum())} "
          f"({n_part['moved'].sum() / N:.3f}), never detected {int(n_never.sum())} ({n_never.sum() / N:.3f})", flush=True)

    # ------------------------------------------------------------------ arms
    sidx = {s: i for i, s in enumerate(seqs)}
    SUB: Dict[str, np.ndarray] = {"all": np.arange(S)}        # the other subsets are set once the ceiling arms are scored
    excl: Dict[str, List[str]] = {}
    draws: Dict[str, np.ndarray] = {}
    ARMS: Dict[str, Dict] = {}

    def score(name: str, build: Callable[[str], np.ndarray], keep_hits: bool = False) -> Dict:
        per, hits, nh = {}, {}, np.zeros(S)
        for si, s in enumerate(seqs):
            d = build(s)
            per[s] = {"gt": P[s]["ga"], "dt": d}
            h = ho.match_idx(P[s]["gte"], d[pf_mask(re_, d)], TAU) >= 0
            nh[si] = h.sum()
            if keep_hits:
                hits[s] = h
        mm, ev, keys = re_.coco_map(per, return_eval=True)
        parts = Parts(ev, keys, seqs)
        v = parts.ap()
        if ev is not None:
            assert abs(v[0] - mm["AP"]) < 1e-6 and abs(v[1] - mm["AP50"]) < 1e-6, (name, v, mm["AP"], mm["AP50"])
        ARMS[name] = {"parts": parts, "nh": nh, "hits": hits, "ap": {"all": v}, "boot": {}, "by_class": mm["AP_by_class"]}
        if name == "base":
            t1 = time.time()
            parts.ap(np.bincount(np.random.default_rng(1).integers(0, S, S), minlength=S).astype(np.float64))
            print(f"  {sum(c[0].shape[1] for c in parts.cls)} scored detections; one bootstrap AP evaluation takes "
                  f"{time.time() - t1:.2f} s ({a.n_boot} resamples per arm and subset)", flush=True)
        b = ARMS.get("base", ARMS[name])["ap"]["all"]
        print(f"MAP {name:22s} mAP {100 * v[0]:.2f} ({100 * (v[0] - b[0]):+.2f}) AP50 {100 * v[1]:.2f} ({100 * (v[1] - b[1]):+.2f}) "
              f"AP75 {100 * v[2]:.2f} recall {nh.sum() / N:.3f} | {time.time() - t0:.0f} s", flush=True)
        return ARMS[name]

    def w_of(sub: str) -> np.ndarray:
        w = np.zeros(S)
        w[SUB[sub]] = 1
        return w

    def ap_of(arm: str, sub: str) -> np.ndarray:
        A_ = ARMS[arm]
        if sub not in A_["ap"]:
            A_["ap"][sub] = A_["parts"].ap(w_of(sub))
        return A_["ap"][sub]

    def boot_of(arm: str, sub: str) -> np.ndarray:
        A_ = ARMS[arm]
        if sub not in A_["boot"]:
            sel, out = SUB[sub], np.full((a.n_boot, 3), np.nan)
            if len(sel) >= 2:
                for b in range(a.n_boot):
                    out[b] = A_["parts"].ap(np.bincount(sel[draws[sub][b]], minlength=S).astype(np.float64))
            A_["boot"][sub] = out
        return A_["boot"][sub]

    def row(arm: str, sub: str, ref: str = "base", boot: bool = True) -> Dict:
        """Arm on a subset, and its change against `ref` (points for AP, fraction for recall) with intervals."""
        sel = SUB[sub]
        v, b = ap_of(arm, sub), ap_of(ref, sub)
        n = max(n_box[sel].sum(), 1)
        r = {"AP": v[0], "AP50": v[1], "AP75": v[2], "recall": ARMS[arm]["nh"][sel].sum() / n,
             "d_mAP": 100 * (v[0] - b[0]), "d_AP50": 100 * (v[1] - b[1]), "d_AP75": 100 * (v[2] - b[2]),
             "d_recall": (ARMS[arm]["nh"][sel].sum() - ARMS[ref]["nh"][sel].sum()) / n, "against": ref}
        if boot and a.n_boot and arm != ref:
            d = 100 * (boot_of(arm, sub) - boot_of(ref, sub))
            r["ci_d_mAP"], r["ci_d_AP50"] = ci(d[:, 0]), ci(d[:, 1])
            cnt = np.stack([n_box[sel], ARMS[arm]["nh"][sel] - ARMS[ref]["nh"][sel]], 1)
            r["ci_d_recall"] = fl.boot(cnt, lambda t: t[1] / t[0], rng)
        return r

    def line(label: str, r: Dict) -> str:
        return (f"  {label:46s} mAP {100 * r['AP']:6.2f} {r['d_mAP']:+6.2f} {fci(r.get('ci_d_mAP')):16s} AP50 {100 * r['AP50']:6.2f} "
                f"{r['d_AP50']:+6.2f} {fci(r.get('ci_d_AP50')):16s} recall {r['recall']:.3f} {r['d_recall']:+.3f} "
                f"{fci(r.get('ci_d_recall'), nd=3)}")

    def ora(kind: str, part: Optional[int]) -> Callable[[str], np.ndarray]:
        def build(s: str) -> np.ndarray:
            p = P[s]
            mask = np.ones(len(p["gte"]), bool) if part is None else p["why"] == part
            d, na, nr = ho.oracle(p["gte"], p["dtf"], p["mi"], p["rec"], mask, kind, TAU)
            acted[0] += na; acted[1] += nr
            return d
        return build

    cei: Dict = {"counts": {"boxes": int(N), "hit": int(n_hit0.sum()), "hold": int(n_part["hold"].sum()),
                            "moved": int(n_part["moved"].sum()), "never": int(n_never.sum())},
                 "added_raised": {}, "arms": {}, "parts": {}}
    res["ceiling"] = cei
    score("base", lambda s: P[s]["dtf"], keep_hits=True)
    arm_def = [("track", "detmove", None), ("hold_last", "det", 1), ("hold_carried", "detmove", 1), ("moved", "detmove", 3)]
    for name, kind, part in arm_def:
        acted = [0, 0]
        score(name, ora(kind, part), keep_hits=True)
        cei["added_raised"][name] = {"added": acted[0], "raised": acted[1]}
    if ref_c is not None and full_split:
        for mine, theirs in (("base", "base"), ("hold_last", "det_all"), ("track", "detmove_track")):
            v = ref_c["variants"][theirs]
            check(f"{mine} mAP (earlier {theirs})", 100 * ARMS[mine]["ap"]["all"][0], 100 * v["AP"], 0.005)
            check(f"{mine} AP50 (earlier {theirs})", 100 * ARMS[mine]["ap"]["all"][1], 100 * v["AP50"], 0.005)
            if mine != "base":
                check(f"{mine} boxes added (earlier {theirs})", float(cei["added_raised"][mine]["added"]), float(v["added"]), 0)
        d = 100 * (ARMS["track"]["ap"]["all"][0] - ARMS["base"]["ap"]["all"][0])
        check(f"track - base, mAP points (earlier perfect-tracker ceiling on {a.run})", d,
              100 * (ref_c["variants"]["detmove_track"]["AP"] - ref_c["variants"]["base"]["AP"]), 0.01)
    save()

    # realised: boxes of each part that become hits (IoU 0.5) under the arm that acts on them
    real = {"hold": np.zeros(S), "moved": np.zeros(S), "gap_hold": np.zeros((S, len(GAP_NAMES))),
            "gap_moved": np.zeros((S, len(GAP_NAMES)))}
    for si, s in enumerate(seqs):
        p = P[s]
        hh = ARMS["hold_last"]["hits"][s]
        hm = ARMS["moved"]["hits"][s]
        real["hold"][si], real["moved"][si] = hh[p["why"] == 1].sum(), hm[p["why"] == 3].sum()
        for i, last in p["rec"]:
            g = int(np.digitize((p["gte"]["t"][i] - p["gte"]["t"][last]) / 1e6, GAP_EDGES))
            if p["why"][i] == 1:
                real["gap_hold"][si, g] += hh[i]
            else:
                real["gap_moved"][si, g] += hm[i]

    # ------------------------------------------------------------------ subsets of sequences
    # "top two" = the two sequences with the most RECOVERED boxes of the part (boxes that become hits at IoU 0.5 under
    # hold_last / moved); the ranking by the boxes of the part (recovered or not) is stored next to it.
    top = {k: [seqs[i] for i in np.argsort(-real[k], kind="stable")[:5]] for k in n_part}
    top_cand = {k: [seqs[i] for i in np.argsort(-n_part[k], kind="stable")[:5]] for k in n_part}
    excl.update({"no_heavy": [h for h in heavy if h in sidx], "no_top2_hold": top["hold"][:2], "no_top2_moved": top["moved"][:2]})
    for k, ex in excl.items():
        sel = np.array([i for i, s in enumerate(seqs) if s not in ex], np.int64)
        if len(ex) and len(sel):
            SUB[k] = sel
    res["subsets"] = {k: {"excluded": excl.get(k, []), "sequences": int(len(v))} for k, v in SUB.items()}
    conc = {}
    for k in n_part:
        o, q = np.sort(n_part[k])[::-1], np.sort(real[k])[::-1]
        tot, totq = max(o.sum(), 1), max(q.sum(), 1)
        conc[k] = {"boxes": int(o.sum()), "top2": top_cand[k][:2], "top5": top_cand[k], "share_top2": float(o[:2].sum() / tot),
                   "share_top5": float(o[:5].sum() / tot), "sequences_with_any": int((o > 0).sum()),
                   "share_heavy": float(sum(n_part[k][sidx[h]] for h in heavy if h in sidx) / tot),
                   "realised": int(q.sum()), "realised_top2": top[k][:2], "realised_top5": top[k],
                   "realised_share_top2": float(q[:2].sum() / totq), "realised_share_top5": float(q[:5].sum() / totq),
                   "realised_share_heavy": float(sum(real[k][sidx[h]] for h in heavy if h in sidx) / totq),
                   "realised_sequences_with_any": int((q > 0).sum())}
    cei["concentration"] = conc
    draws.update({k: rng.integers(0, len(v), (a.n_boot, len(v))) for k, v in SUB.items()} if a.n_boot else {})

    # ------------------------------------------------------------------ (a) parts, by subset
    print(f"\n(a) CEILING SPLIT: value, change, 95% sequence-bootstrap interval of the change | {time.time() - t0:.0f} s", flush=True)
    for sub in SUB:
        ex = excl.get(sub, [])
        print(f" subset {sub} ({len(SUB[sub])} sequences{', without ' + ', '.join(ex) if ex else ''}): base mAP "
              f"{100 * ap_of('base', sub)[0]:.2f} AP50 {100 * ap_of('base', sub)[1]:.2f} recall "
              f"{n_hit0[SUB[sub]].sum() / max(n_box[SUB[sub]].sum(), 1):.3f}", flush=True)
        cei["arms"][sub] = {k: row(k, sub) for k in ARMS if k != "base"}
        cei["arms"][sub]["base"] = row("base", sub, boot=False)
        cei["parts"][sub] = {}
        for label, arm, ref in PARTS:
            if arm in ARMS and ref in ARMS:
                r = row(arm, sub, ref)
                cei["parts"][sub][label] = r
                print(line(label, r), flush=True)
        save()
    for k in ("hold", "moved"):
        c = conc[k]
        print(f" {k} boxes {c['boxes']} ({c['boxes'] / N:.3f} of evaluated boxes): top 2 sequences {c['share_top2']:.0%} "
              f"{c['top2']}, top 5 {c['share_top5']:.0%}, {'/'.join(heavy) if heavy else 'heavy'} {c['share_heavy']:.0%}, "
              f"{c['sequences_with_any']} sequences have any", flush=True)
        print(f" {k} boxes recovered (hits at IoU 0.5) {c['realised']}: top 2 sequences {c['realised_share_top2']:.0%} "
              f"{c['realised_top2']}, top 5 {c['realised_share_top5']:.0%}, {'/'.join(heavy) if heavy else 'heavy'} "
              f"{c['realised_share_heavy']:.0%}, {c['realised_sequences_with_any']} sequences have any", flush=True)
    sub_bar = "no_heavy" if "no_heavy" in SUB else None
    if sub_bar and BAR_ROW in cei["parts"][sub_bar]:
        alt = {lb: {"points": cei["parts"][sub_bar][lb]["d_mAP"], "ci": cei["parts"][sub_bar][lb].get("ci_d_mAP"),
                    "kill": bool(cei["parts"][sub_bar][lb]["d_mAP"] < BAR_MOVED)} for lb in MOVED_ROWS}
        x = cei["parts"][sub_bar][BAR_ROW]
        cei["bar"] = {"rule": f"kill cell C if the moved part outside {'/'.join(heavy)} is under +{BAR_MOVED} mAP",
                      "moved_part_no_heavy_points": x["d_mAP"], "ci": x.get("ci_d_mAP"), "definition": BAR_ROW,
                      "definition_note": "upper bound on the moved part: it also holds hold_carried - hold_last",
                      "all_definitions_no_heavy": alt, "kill_cell_C": bool(x["d_mAP"] < BAR_MOVED),
                      "robust": bool(len({v["kill"] for v in alt.values()}) == 1),
                      "is_verdict": bool(full_split and not a.ref_only), "ref_only": bool(a.ref_only),
                      "moved_part_all_sequences_points": cei["parts"]["all"][BAR_ROW]["d_mAP"],
                      "all_definitions_all_sequences": {lb: {"points": cei["parts"]["all"][lb]["d_mAP"],
                                                             "ci": cei["parts"]["all"][lb].get("ci_d_mAP")} for lb in MOVED_ROWS}}
        flag = "" if full_split and not a.ref_only else "(reference-only pass: full split, no interval) " if full_split \
            else "(smoke, not a verdict) "
        print(f" BAR {flag}moved part without {'/'.join(heavy)}, against the fixed +{BAR_MOVED} mAP:", flush=True)
        for lb in MOVED_ROWS:
            v = alt[lb]
            print(f"   {lb:38s} {v['points']:+.2f} {fci(v['ci'])} -> {'under the bar' if v['kill'] else 'at or over the bar'}"
                  + ("   <- bar row (upper bound on the moved part)" if lb == BAR_ROW else ""), flush=True)
        print(f"   -> {'KILL cell C' if x['d_mAP'] < BAR_MOVED else 'cell C survives this bar'}; the three definitions "
              f"{'agree' if cei['bar']['robust'] else 'DO NOT agree'}", flush=True)
    else:
        cei["bar"] = {"is_verdict": False, "note": "heavy sequences not in this run: bar not evaluated"}
        print(" BAR not evaluated (the heavy sequences are not in this run)", flush=True)
    save()

    # ------------------------------------------------------------------ (b) per sequence
    part_arm = {"hold": "hold_last", "moved": "moved" if "moved" in ARMS else None, "track": "track"}
    per_seq = {}
    for si, s in enumerate(seqs):
        w = np.zeros(S)
        w[si] = 1
        b = ARMS["base"]["parts"].ap(w)
        e = {"boxes": int(n_box[si]), "recall": n_hit0[si] / max(n_box[si], 1), "hold_boxes": int(n_part["hold"][si]),
             "moved_boxes": int(n_part["moved"][si]), "hold_realised": int(real["hold"][si]),
             "moved_realised": int(real["moved"][si]), "never": int(n_never[si]), "AP": b[0], "AP50": b[1]}
        for k, arm in part_arm.items():
            if arm:
                v = ARMS[arm]["parts"].ap(w)
                e[k] = {"d_mAP": 100 * (v[0] - b[0]), "d_AP50": 100 * (v[1] - b[1]),
                        "d_recall": (ARMS[arm]["nh"][si] - n_hit0[si]) / max(n_box[si], 1)}
        per_seq[s] = e
    cei["per_seq"] = per_seq
    show = sorted(seqs, key=lambda s: -(per_seq[s]["hold_boxes"] + per_seq[s]["moved_boxes"]))
    if S > 40:
        show = show[:25]
    print(f"\n(b) PER SEQUENCE{'' if S <= 40 else ' (top 25 by boxes of both parts; all in the JSON)'}: change of mAP / AP50 "
          f"(points) and recall, hold = hold_last, moved = moved alone | {time.time() - t0:.0f} s", flush=True)
    print(f"  {'sequence':18s} {'boxes':>7s} {'recall':>6s} {'mAP':>6s} | {'hold n':>6s} {'dmAP':>6s} {'dAP50':>6s} {'drec':>6s} | "
          f"{'moved n':>7s} {'dmAP':>6s} {'dAP50':>6s} {'drec':>6s} | {'track dmAP':>10s} {'dAP50':>6s} {'drec':>6s}", flush=True)

    def tri(e: Optional[Dict]) -> str:
        return f"{e['d_mAP']:+6.2f} {e['d_AP50']:+6.2f} {e['d_recall']:+6.3f}" if e else f"{'':6s} {'':6s} {'':6s}"
    for s in show:
        e = per_seq[s]
        print(f"  {s:18s} {e['boxes']:7d} {e['recall']:6.3f} {100 * e['AP']:6.2f} | {e['hold_boxes']:6d} {tri(e.get('hold'))} | "
              f"{e['moved_boxes']:7d} {tri(e.get('moved'))} | {'':3s}{tri(e.get('track'))}", flush=True)

    # ------------------------------------------------------------------ (c) time since the last hit
    print("\n(c) TIME SINCE THE LAST HIT, boxes of each part (share) and how many become hits at IoU 0.5", flush=True)
    cei["gap"] = {}
    for k in ("hold", "moved"):
        g, r = gap[k].sum(0), real["gap_" + k].sum(0)
        tot = max(g.sum(), 1)
        cei["gap"][k] = {n: {"boxes": int(v), "share": float(v / tot), "realised": int(q)} for n, v, q in zip(GAP_NAMES, g, r)}
        cei["gap"][k + "_no_heavy"] = None
        if "no_heavy" in SUB:
            gh = gap[k][SUB["no_heavy"]].sum(0)
            cei["gap"][k + "_no_heavy"] = {n: {"boxes": int(v), "share": float(v / max(gh.sum(), 1))} for n, v in zip(GAP_NAMES, gh)}
        print(f"  {k:6s} " + "  ".join(f"{n} {int(v)} ({v / tot:.0%}; hits {int(q)})" for n, v, q in zip(GAP_NAMES, g, r)), flush=True)
        if cei["gap"][k + "_no_heavy"]:
            print(f"  {k:6s} without {'/'.join(heavy)}: "
                  + "  ".join(f"{n} {v['boxes']} ({v['share']:.0%})" for n, v in cei["gap"][k + "_no_heavy"].items()), flush=True)
    save()

    # ------------------------------------------------------------------ (f) moved stratum: tube against fixed box
    # NOVELTY_GAIN.md Part 3 step 2, last line (LATR stratum). Boxes found, then moved, then lost (the moved part):
    # the last matched detection box left where it was (fixed), carried with a causal velocity (tube), and carried
    # with the GT motion (the oracle lift; the "moved" arm). Every arm acts on the same boxes with the same
    # confidences, so the number of re-emitted boxes is matched; false positives are not matched separately.
    if not a.ref_only:
        print(f"\n(f) MOVED STRATUM (found, moved, lost): fixed box vs causal-velocity carry vs GT-motion carry; hits at "
              f"IoU 0.5 on the stratum's boxes | {time.time() - t0:.0f} s", flush=True)
        arms_f = [("fixed", None)] + [(f"causal_{w:g}s", w) for w in VEL_WINDOWS]
        hit_f = {k: np.zeros(S) for k, _ in arms_f}
        tot_f = {k: np.zeros(S) for k, _ in arms_f}
        act_f = {k: 0 for k, _ in arms_f}
        gap_f = {k: np.zeros(len(GAP_NAMES)) for k, _ in arms_f}
        gap_o = np.zeros(len(GAP_NAMES))
        for si, s in enumerate(seqs):
            p = P[s]
            m3 = p["why"] == 3
            gbin = np.full(len(p["gte"]), -1, np.int64)
            for i, last in p["rec"]:
                gbin[i] = int(np.digitize((p["gte"]["t"][i] - p["gte"]["t"][last]) / 1e6, GAP_EDGES))
            gap_o += np.bincount(gbin[m3 & ARMS["moved"]["hits"][s]], minlength=len(GAP_NAMES))
            for k, w in arms_f:
                d, na, nr = oracle_cv(ho, p["gte"], p["dtf"], p["mi"], p["rec"], m3, TAU, w)
                if k == "fixed" and si < 3:
                    d0, _, _ = ho.oracle(p["gte"], p["dtf"], p["mi"], p["rec"], m3, "det", TAU)
                    same = bool(np.array_equal(d, d0))
                    res["checks"].append({"name": f"{s} oracle_cv at zero velocity equals hold_oracle.oracle(det)", "ok": same})
                    print(f"CHECK {s} oracle_cv at zero velocity equals hold_oracle.oracle(det) -> {'OK' if same else 'MISMATCH'}", flush=True)
                h = ho.match_idx(p["gte"], d[pf_mask(re_, d)], TAU) >= 0
                hit_f[k][si], tot_f[k][si] = h[m3].sum(), h.sum()
                act_f[k] += na + nr
                gap_f[k] += np.bincount(gbin[m3 & h], minlength=len(GAP_NAMES))
        nm = n_part["moved"]
        hit_f["oracle"] = np.array([ARMS["moved"]["hits"][s][P[s]["why"] == 3].sum() for s in seqs], np.float64)
        tot_f["oracle"] = ARMS["moved"]["nh"].copy()
        act_f["oracle"] = cei["added_raised"]["moved"]["added"] + cei["added_raised"]["moved"]["raised"]
        gap_f["oracle"] = gap_o
        best_c = max((k for k, w in arms_f if w is not None), key=lambda k: hit_f[k].sum())
        M_ = max(nm.sum(), 1)
        lat: Dict = {"stratum_boxes": int(nm.sum()), "stratum_share_of_boxes": float(nm.sum() / N), "arms": {},
                     "best_causal": best_c, "note": "re-emitted box count and confidences matched across arms; false "
                     "positives not matched separately; best causal window picked on the test set"}
        for k in hit_f:
            lat["arms"][k] = {"acted": int(act_f[k]), "stratum_hits": int(hit_f[k].sum()), "stratum_recall": float(hit_f[k].sum() / M_),
                              "all_hits_gained": int(tot_f[k].sum() - n_hit0.sum()),
                              "d_recall_all_boxes": float((tot_f[k].sum() - n_hit0.sum()) / N),
                              "wrong_boxes": int(act_f[k] - (tot_f[k].sum() - n_hit0.sum())),
                              "hits_by_gap": {n: int(v) for n, v in zip(GAP_NAMES, gap_f[k])}}
            print(f"  {k:12s} acted {act_f[k]:6d}  stratum hits {int(hit_f[k].sum()):6d}  stratum recall {hit_f[k].sum() / M_:.3f}  "
                  f"recall over all boxes {(tot_f[k].sum() - n_hit0.sum()) / N:+.4f}  not a hit {lat['arms'][k]['wrong_boxes']:6d}  | by gap "
                  + " ".join(f"{n} {int(v)}" for n, v in zip(GAP_NAMES, gap_f[k])), flush=True)

        def lift(x: str, y: str, sel: np.ndarray) -> Dict:
            cnt = np.stack([nm[sel], hit_f[x][sel] - hit_f[y][sel], n_box[sel], tot_f[x][sel] - tot_f[y][sel]], 1)
            return {"stratum": float(cnt[:, 1].sum() / max(cnt[:, 0].sum(), 1)),
                    "stratum_ci": fl.boot(cnt, lambda t: t[1] / max(t[0], 1), rng) if a.n_boot else None,
                    "all_boxes": float(cnt[:, 3].sum() / max(cnt[:, 2].sum(), 1)),
                    "all_boxes_ci": fl.boot(cnt, lambda t: t[3] / max(t[2], 1), rng) if a.n_boot else None}
        for sub in SUB:
            if sub not in ("all", "no_heavy"):
                continue
            sel = SUB[sub]
            tube, orc = lift(best_c, "fixed", sel), lift("oracle", "fixed", sel)
            cnt = np.stack([hit_f[best_c][sel] - hit_f["fixed"][sel], hit_f["oracle"][sel] - hit_f["fixed"][sel]], 1)
            kept = float(cnt[:, 0].sum() / cnt[:, 1].sum()) if cnt[:, 1].sum() else None
            kept_ci = fl.boot(cnt, lambda t: t[0] / t[1] if t[1] else np.nan, rng) if a.n_boot and cnt[:, 1].sum() else None
            lat[sub] = {"tube_minus_fixed": tube, "oracle_minus_fixed": orc, "causal_share_of_oracle_lift": kept,
                        "causal_share_ci": kept_ci, "stratum_share_of_boxes": float(nm[sel].sum() / max(n_box[sel].sum(), 1))}
            print(f"  {sub}: stratum = {lat[sub]['stratum_share_of_boxes']:.1%} of boxes; tube ({best_c}) - fixed: recall on the "
                  f"stratum {tube['stratum']:+.3f} {fci(tube['stratum_ci'], nd=3)}, over all boxes {tube['all_boxes']:+.4f} "
                  f"{fci(tube['all_boxes_ci'], nd=4)}; GT-motion carry - fixed: stratum {orc['stratum']:+.3f}, all boxes "
                  f"{orc['all_boxes']:+.4f}; causal velocity keeps {'n/a' if kept is None else f'{kept:.0%}'} of the oracle lift "
                  f"{fci(kept_ci)}", flush=True)
        cei["moved_stratum"] = lat
        save()

    # ------------------------------------------------------------------ re-emitted boxes: shared bookkeeping
    def tally(tag: Dict[str, Dict]) -> Dict:
        """tag[s] = {"r_item", "r_code", "e_item", "e_code"} -> counts by class and kind, precision, mean confidence."""
        out = {"emitted": {c: 0 for c in CODES}, "raised": {c: 0 for c in CODES}, "conf_sum": {c: 0.0 for c in CODES},
               "emitted_at_tau": {c: 0 for c in CODES}, "raised_at_tau": {c: 0 for c in CODES},
               "no_effect": 0, "stale_left_track_ended": 0}
        for v in tag.values():
            for kind in ("emitted", "raised"):
                code, it = v[kind[0] + "_code"], v[kind[0] + "_item"]
                out["no_effect"] += int((code < 0).sum())
                out["stale_left_track_ended"] += int(v[kind[0] + "_end"].sum())
                live = it["conf"] >= TAU
                for ci_, c in enumerate(CODES):
                    out[kind][c] += int((code == ci_).sum())
                    out[kind + "_at_tau"][c] += int(((code == ci_) & live).sum())
                    out["conf_sum"][c] += float(it["conf"][code == ci_].sum())
        both = {c: out["emitted"][c] + out["raised"][c] for c in CODES}
        out["both"] = both
        out["both_at_tau"] = {c: out["emitted_at_tau"][c] + out["raised_at_tau"][c] for c in CODES}
        cs = out.pop("conf_sum")
        out["mean_conf"] = {c: (cs[c] / both[c] if both[c] else None) for c in CODES}
        # precision_* counts a box at any confidence; precision_*_at_tau keeps the matching convention of the recall
        # (boxes with confidence >= 0.3 only), the one to set against recall or against another method's precision
        for kind in ("emitted", "raised", "both"):
            for sfx in ("", "_at_tau"):
                sc_ = sum(out[kind + sfx][c] for c in CODES if c != "unscored")
                out[f"precision_{kind}{sfx}"] = out[kind + sfx]["correct"] / sc_ if sc_ else None
                out[f"scored_{kind}{sfx}"] = sc_
        return out

    def tag_seq(s: str, r_item: np.ndarray, r_ok: np.ndarray, e_item: np.ndarray) -> Dict:
        """Class per raised / emitted box of one sequence (-1: no effect on the evaluation: its filter drops the box,
        or the raise did not change the confidence)."""
        p = P[s]
        e_ok = pf_mask(re_, e_item) if len(e_item) else np.zeros(0, bool)
        it = np.concatenate([e_item[e_ok], r_item[r_ok]])
        code, end = classify(ho, p["gte"], p["hit"], it)
        ne = int(e_ok.sum())
        e_code, r_code = np.full(len(e_item), -1, np.int8), np.full(len(r_item), -1, np.int8)
        e_end, r_end = np.zeros(len(e_item), bool), np.zeros(len(r_item), bool)
        e_code[e_ok], r_code[r_ok], e_end[e_ok], r_end[r_ok] = code[:ne], code[ne:], end[:ne], end[ne:]
        return {"r_item": r_item, "r_code": r_code, "e_item": e_item, "e_code": e_code, "e_end": e_end, "r_end": r_end}

    def pfmt(v: Optional[float]) -> str:
        return "  n/a" if v is None else f"{v:5.3f}"

    # ------------------------------------------------------------------ (d) GT-free floor
    if "tracker" not in a.skip and not a.ref_only:
        print(f"\n(d) GT-FREE FLOOR: tracker re-emission (min_hits {a.min_hits}, IoU gates {IOU_HI} / {IOU_LO}, low detections "
              f"from {LOW}); grid velocity gain {a.vel_gain} x max_age {a.max_age} x decay {a.decay}; gain 0 = the box "
              f"stays where it was, gain 1 = constant velocity", flush=True)
        trk: Dict = {"min_hits": a.min_hits, "iou_high": IOU_HI, "iou_low": IOU_LO, "low_conf": LOW, "configs": {},
                     "note": "config picked on the test set; velocity = running mean of one-step centre differences; "
                             "detections under the evaluation's size filter are not tracked"}
        res["tracker"] = trk
        dgt_all = {s: det_to_gt(ho, P[s]["gte"], P[s]["dtf"], len(P[s]["dtf"])) for s in seqs}
        run_best: Dict[str, str] = {}
        for gain, A in [(g, A_) for g in a.vel_gain for A_ in a.max_age]:
            raw = {}
            for s in seqs:
                p = P[s]
                dtf, gte = p["dtf"], p["gte"]
                frames = np.unique(np.concatenate([gte["t"], dtf["t"]]))
                raw[s] = cv_tracker(ho, lsa, dtf, frames, dgt_all[s], gte["track_id"].astype(np.int64), A, a.min_hits,
                                    ds.W, ds.H, gain)
            print(f"  tracker gain {gain:g} max_age {A}: {sum(len(v[2]) for v in raw.values())} emitted, "
                  f"{sum(len(v[0]) for v in raw.values())} low-matched | {time.time() - t0:.0f} s", flush=True)
            for dec in a.decay:
                name = f"trk_g{gain:g}_A{A}_d{dec:g}"
                tag, dets = {}, {}
                for s in seqs:
                    r_item, r_idx, e_item = (v.copy() for v in raw[s])
                    r_item["conf"] *= dec ** r_item["k"]
                    e_item["conf"] *= dec ** e_item["k"]
                    B = P[s]["dtf"]
                    r_ok = r_item["conf"] > B["class_confidence"][r_idx]             # the raise changes the confidence
                    tag[s] = tag_seq(s, r_item, r_ok, e_item)
                    dets[s] = assemble(B, r_item, r_idx, r_ok, e_item, np.ones(len(e_item), bool))
                score(name, lambda s: dets[s])
                tl = tally(tag)
                e = {"gain": gain, "max_age": A, "decay": dec, **row(name, "all", boot=False), "tally": tl}
                for sub in SUB:
                    if sub != "all":
                        e[sub] = row(name, sub, boot=False)
                trk["configs"][name] = e
                gk, prev = f"{gain:g}", run_best.get(f"{gain:g}")
                if prev is None or e["AP"] > trk["configs"][prev]["AP"]:   # keep the per-detection matches of the best
                    if prev is not None:                                    # config of each gain only (memory)
                        ARMS[prev]["parts"] = None
                    run_best[gk] = name
                else:
                    ARMS[name]["parts"] = None
                del dets
                save()
        if trk["configs"]:
            cfg = trk["configs"]
            best = max(cfg, key=lambda k: cfg[k]["AP"])
            best_g = {f"{g:g}": max((k for k in cfg if cfg[k]["gain"] == g), key=lambda k: cfg[k]["AP"]) for g in a.vel_gain}
            print(f"  precision = share of the scored re-emitted boxes (emitted + raised) that recover a missed GT box; "
                  f"'>= {TAU}' counts only boxes with confidence >= {TAU} (the matching convention of the recall), 'any' every box",
                  flush=True)
            print(f"  {'config':20s} {'mAP':>6s} {'d':>6s} {'AP50':>6s} {'d':>6s} {'recall':>6s} {'d':>6s} | {'emitted':>8s} {'raised':>7s} "
                  f"| n>={TAU} prec>={TAU} prec any | correct dupl. false-birth stale-left stale-moved unscored (>= {TAU})"
                  + (" | d mAP no_heavy" if "no_heavy" in SUB else ""), flush=True)
            for k, e in cfg.items():
                tl = e["tally"]
                mark = "  <- best" if k == best else "  <- best at this gain" if k in best_g.values() else ""
                print(f"  {k:20s} {100 * e['AP']:6.2f} {e['d_mAP']:+6.2f} {100 * e['AP50']:6.2f} {e['d_AP50']:+6.2f} {e['recall']:6.3f} "
                      f"{e['d_recall']:+6.3f} | {sum(tl['emitted'].values()):8d} {sum(tl['raised'].values()):7d} | "
                      f"{tl['scored_both_at_tau']:6d} {pfmt(tl['precision_both_at_tau'])} {pfmt(tl['precision_both'])} | "
                      + " ".join(f"{tl['both_at_tau'][c]:7d}" for c in CODES)
                      + (f" | {e['no_heavy']['d_mAP']:+6.2f}" if "no_heavy" in SUB else "") + mark, flush=True)
            trk["best"] = {"config": best}
            for sub in SUB:
                trk["best"][sub] = row(best, sub)
                print(line(f"best {best}, {sub}", trk["best"][sub]), flush=True)
            trk["best_per_gain"] = {}
            for g, k in best_g.items():
                trk["best_per_gain"][g] = {"config": k, **{sub: row(k, sub) for sub in SUB if sub in ("all", "no_heavy")}}
                for sub in trk["best_per_gain"][g]:
                    if sub != "config":
                        print(line(f"best at gain {g}: {k}, {sub}", trk["best_per_gain"][g][sub]), flush=True)
            cd = cei["arms"]["all"]["track"]["d_mAP"]
            trk["best"]["share_of_track_ceiling"] = trk["best"]["all"]["d_mAP"] / cd if cd else None
            tb = cfg[best]["tally"]
            print(f"  best floor {trk['best']['all']['d_mAP']:+.2f} mAP of the track ceiling {cd:+.2f} "
                  f"({(trk['best']['share_of_track_ceiling'] or 0):.0%}); precision of its re-emitted boxes at >= {TAU}: "
                  f"{pfmt(tb['precision_both_at_tau'])} ({tb['both_at_tau']['correct']} of {tb['scored_both_at_tau']}); "
                  f"at any confidence {pfmt(tb['precision_both'])}", flush=True)
            assert set(best_g.values()) == set(run_best.values()), (best_g, run_best)
        save()

    # ------------------------------------------------------------------ (e) event-gated hold
    if "hold" not in a.skip and a.dataset == "etram":
        import etram_hold as eh
        A, dec, rel = a.hold_A, a.hold_decay, a.hold_rel
        key = f"event_A{A}_d{dec}_rel{rel}"
        print(f"\n(e) EVENT-GATED HOLD {key} (etram_hold.py mode event), re-emitted boxes by class", flush=True)
        H_: Dict[str, Dict] = {}
        n_held = 0
        for si, s in enumerate(seqs):
            p = P[s]
            dt = ds.z[s + "__dt"]
            keep = pf_mask(re_, dt)
            assert len(p["dtf"]) == int(keep.sum()) or a.dataset != "etram", s
            dgt = det_to_gt(ho, p["gte"], dt[keep], len(dt), np.nonzero(keep)[0])
            r_item, r_idx, e_item = held_conf_tagged(eh, dt, TAU, A, dec, eh.EventGate(s, rel), dgt,
                                                     p["gte"]["track_id"].astype(np.int64))
            n_held += len(e_item)
            allr, alle = np.ones(len(r_item), bool), np.ones(len(e_item), bool)
            if si < a.verify:
                d0, h0 = eh.held_conf(dt, TAU, A, dec, eh.EventGate(s, rel))
                same = np.array_equal(assemble(dt, r_item, r_idx, allr, e_item, alle),
                                      np.sort(np.concatenate([d0, h0]), order="t", kind="stable"))
                res["checks"].append({"name": f"{s} tagged hold equals etram_hold.held_conf", "ok": bool(same)})
                print(f"CHECK {s} tagged hold equals etram_hold.held_conf ({len(h0)} emitted, "
                      f"{int((d0['class_confidence'] != dt['class_confidence']).sum())} raised) -> {'OK' if same else 'MISMATCH'}", flush=True)
            H_[s] = {"dt": dt, "r_idx": r_idx, **tag_seq(s, r_item, keep[r_idx] if len(r_idx) else np.zeros(0, bool), e_item)}
            if si % 10 == 9 or si + 1 == S:
                print(f"hold {si + 1}/{S} sequences {time.time() - t0:.0f} s", flush=True)

        def hold_arm(drop: Tuple[int, ...]) -> Callable[[str], np.ndarray]:
            def build(s: str) -> np.ndarray:
                h = H_[s]
                return assemble(h["dt"], h["r_item"], h["r_idx"], ~np.isin(h["r_code"], drop), h["e_item"], ~np.isin(h["e_code"], drop))
            return build
        hold: Dict = {"A": A, "decay": dec, "rel": rel, "emitted_before_filter": n_held, "arms": {}}
        res["event_hold"] = hold
        hold["tally"] = tl = tally(H_)
        defs = [("hold", ())]
        if not a.ref_only:
            defs += [("hold - false_from_birth", (2,)), ("hold - stale (left + moved)", (3, 4)), ("hold - stale_left", (3,)),
                     ("hold - stale_moved", (4,)), ("hold - duplicate", (1,)), ("hold - all three wrong classes", (1, 2, 3, 4)),
                     ("hold - correct", (0,))]
        for name, drop in defs:
            score(name, hold_arm(drop))
        if ref_h is not None and full_split and key in ref_h:
            check(f"event-gated hold mAP (earlier {key})", 100 * ARMS["hold"]["ap"]["all"][0], 100 * ref_h[key]["mAP"], 0.005)
            check(f"event-gated hold emitted boxes (earlier {key})", float(n_held), float(ref_h[key]["n_held"]), 0)
            check("event-gated hold - base, mAP points (earlier about -1.0)",
                  100 * (ARMS["hold"]["ap"]["all"][0] - ARMS["base"]["ap"]["all"][0]),
                  100 * (ref_h[key]["mAP"] - ref_c["variants"]["base"]["AP"]) if ref_c else -1.0, 0.01)
        print(f"  {'class':18s} {'emitted':>8s} {'raised':>7s} {'both':>7s} {'share':>6s} {'mean conf':>9s}", flush=True)
        tot = max(sum(tl["both"].values()), 1)
        for c in CODES:
            mc = tl["mean_conf"][c]
            print(f"  {c:18s} {tl['emitted'][c]:8d} {tl['raised'][c]:7d} {tl['both'][c]:7d} {tl['both'][c] / tot:6.1%} "
                  f"{'n/a' if mc is None else f'{mc:.3f}':>9s}", flush=True)
        print(f"  stale_left boxes whose GT track never returns: {tl['stale_left_track_ended']} of {tl['both']['stale_left']}; "
              f"dropped by the evaluation filter (size, first 0.5 s): {tl['no_effect']}; precision of the scored re-emitted "
              f"boxes {pfmt(tl['precision_both'])} (emitted {pfmt(tl['precision_emitted'])}, raised {pfmt(tl['precision_raised'])}); "
              f"counting boxes with confidence >= {TAU} only: {pfmt(tl['precision_both_at_tau'])} "
              f"({tl['both_at_tau']['correct']} of {tl['scored_both_at_tau']})", flush=True)
        print("  arm: value, change against base, interval; then the change against the full hold (what deleting the class returns)", flush=True)
        for sub in SUB:
            hold["arms"][sub] = {}
            print(f" subset {sub}", flush=True)
            bt = sub in ("all", "no_heavy")                           # intervals on these two subsets only (cost)
            for name, _ in defs:
                r = row(name, sub, boot=bt)
                if name != "hold":
                    back = row(name, sub, "hold", boot=bt)
                    r["returned_vs_hold"] = {k: back[k] for k in back if k.startswith(("d_", "ci_"))}
                hold["arms"][sub][name] = r
                print(line(name, r) + (f" | vs hold {r['returned_vs_hold']['d_mAP']:+.2f} "
                                       f"{fci(r['returned_vs_hold'].get('ci_d_mAP'))}" if name != "hold" else ""), flush=True)
            save()
    elif "hold" not in a.skip:
        print("\n(e) event-gated hold: skipped, etram_hold.py and its event gate read the eTraM count cache only", flush=True)
        res["event_hold"] = {"skipped": "eTraM only"}
    bad = [c["name"] for c in res["checks"] if not c["ok"]]
    print(f"\nCHECKS {len(res['checks']) - len(bad)}/{len(res['checks'])} OK" + (f"; MISMATCH: {bad}" if bad else ""), flush=True)
    save()
    print(f"wrote {out_path} | {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()

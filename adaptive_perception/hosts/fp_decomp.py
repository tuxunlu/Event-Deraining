"""False-positive decomposition and scope-nested rank oracles (NOVELTY_GAIN.md, Part 3, step 1: decides cell A and
CRS).  Measurement only, on stored detections (CPU, no model).

    cd adaptive_perception/hosts   (the shared checkout; this file lives in the event-extent-check worktree)
    sbatch -J fp_tespec --mem=32G --time=4:00:00 cpu_job.sbatch \
        ../../.claude/worktrees/event-extent-check/adaptive_perception/hosts/fp_decomp.py --dataset onempx \
        --run onempx_tespec --out measure/gates2/fp_onempx_tespec.json
    (eTraM: RVT_DATA=rvt_etram ... --dataset etram --run etram_tespec_s0;  smoke: --limit 3 / --limit 4)

Matching as first_detection_ledger.py / rescore_gate.py: evaluated GT boxes of the dataset, confidence 0.3, IoU 0.5,
same class, greedy by confidence (hold_oracle.match_idx).  COCO mAP is rvt_eval.coco_map (the dataset's filters,
frames without an evaluated GT box are not scored).  "FP" = a stored detection with confidence >= 0.3 that is not
matched, in a scored frame.  Detections in frames COCO does not score are counted apart (they cannot change mAP).

(a) FP classes, one per FP, first rule that holds (the IoU >= 0.5 rules come before the looser ones):
    duplicate     IoU >= 0.5 with a matched evaluated GT box: a same-class box (then necessarily matched by a
                  detection of higher confidence), or an other-class box that a detection of its own class matched
                  (NMS is per class, so this is a second box on a detected object; the membership table splits the two)
    wrong_class   IoU >= 0.5 with an evaluated GT box of another class that no detection matched (class confusion:
                  costs a FN and a FP); comes before the cross-class duplicate
    filtered_gt   IoU >= 0.5 with a label the evaluation filter removed.  1 Mpx: stored labels that fail the size
                  filter (diag >= 30, sides >= 10 at 640x360).  RVT's preprocessed 1 Mpx labels hold three classes
                  only: trucks, buses, signs and lights of the original labels are NOT on disk, so detections on
                  them land in the temporal classes below.  eTraM: the raw labels on the window grid
                  (rvt_etram.resampled_tracks) that the host drops: bicycle / motorbike / wheelchair, and boxes
                  under the size filter
    near_miss     best IoU with a same-class evaluated GT box in [0.3, 0.5)  (split: that box is unmatched = a
                  localisation failure costing a FN and a FP / that box is matched = a loose second box)
    persistent    an unmatched detection >= 0.3 with IoU >= 0.3 to this box exists in >= 3 of the previous 5 label
                  steps
    track_cont    the response lasts >= 3 label steps but the unmatched part of it lasts <= 2: an unmatched step or
                  two inside or at the end of a chain of matched detections (label dropout, track end)
    transient     the response lasts <= 2 consecutive label steps, with both neighbouring steps known.  The response
                  is the chain through EVERY stored detection >= 0.3, matched or not (IoU >= 0.3 between neighbouring
                  steps, counted backwards and forwards).  del_transient1 = the single-step part.
    other         the rest: a run of >= 3 steps without 3 overlapping unmatched steps behind it (run start, or a
                  drifting box), and short responses next to a gap or a sequence end (counted in the membership table)
    Shares by count (per-sequence bootstrap), the non-exclusive membership of every rule, and the delete-class oracle:
    mAP with every FP of the class removed.  del_all_fp removes all of them; del_all_unmatched removes every
    stored detection, at any confidence, that the any-confidence greedy match leaves unmatched.
    NOVELTY_GAIN's bar also names "motion-inconsistent" false positives; no rule for that class is defined there or
    computable from stored boxes, so it is not measured here.  Bounds instead: del_transient_other (transient + other,
    >= 0.3), del_transient_below (transient + every unmatched detection under 0.3) and del_temporal_upper (transient +
    other + every unmatched detection under 0.3: everything that is not on a label, not persistent and not a track
    continuation).
(b) Rank oracles (rescore_gate "rank": a detection matched by the any-confidence greedy match is a true positive).
    rank_global is rescore_gate's arm (confidence + 1 for true positives).  rank_seq / rank_frame permute the
    stored confidences inside each (sequence, class) / (frame, class): true positives take the highest values, the
    order inside true positives and inside false positives is kept, so the score distribution of every sequence /
    frame is unchanged and only the order inside the scope is perfect.  Cross-context share = global - within-sequence.
(c) Causal tenure: for a detection >= 0.3, the number of consecutive earlier label steps that hold an overlapping
    stored detection (IoU >= 0.3, class-agnostic, chain followed backwards step by step; links through detections
    >= 0.3, and a second variant through detections >= 0.1).  Links use every stored detection, also those the
    evaluation filter drops.  A detection whose previous label step is missing (first step, or a gap in the labels)
    has an unknown tenure and is left out.  AUC = P(tenure of a true positive > tenure of a false positive), ties
    half; overall, per confidence bin, and stratified over 0.05-wide confidence bins ("matched score").
(d) Newborn oracle: delete the FPs with (known) tenure 0.  newborn_all deletes every detection >= 0.3 with tenure 0
    (GT-free, for reference only).
(e) CRS gates.  Low-score rate = stored detections with confidence in [0.001, 0.1) per label frame (all stored
    detections, before the evaluation filter and the top-100 cap).  When the stored floor is above 0.001 the band
    does not exist: the script then uses [floor, 0.3) as a SUBSTITUTE, says so, and the gate stays open.
    Gate b: over sequences with a scored frame, Spearman and partial Spearman (given GT boxes per frame) between the
    low-score rate and the FPs per scored frame.  Gate c: z' = logit(confidence) - k * r, r = the sequence's running
    low-score rate (exponential average over the past, tau 20 s), CENTRED on its mean over the scored frames and in
    SD units, so folds with different k get no offset of their own; k fitted on the other sequences (5 folds); mAP
    change with a paired per-sequence bootstrap.  Next to this pooled number: the held-out estimate without any
    origin (per fold, mAP of the held-out sequences alone with the fold's k minus k = 0, mean over folds) and the
    best single k in-sample (optimistic).  A frame-constant bias keeps the order
    inside every frame, so COCO's matching is unchanged and mAP is recomputed exactly from COCO's own per-image
    matches (the fast path is checked against pycocotools on every arm).  seqmean = the same with the whole-sequence
    mean rate (not causal, reference).

Label steps are the times at which detections or labels are stored; nothing is known between them.
Bars (fixed in NOVELTY_GAIN.md Part 3 before any result): see BARS; the script reports against them and moves none."""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import sys
import time
import warnings
from typing import Dict, List, Optional, Tuple

import numpy as np

SHARED_HOSTS = "/fs/nexus-scratch/tuxunlu/git/event-based-deraining/adaptive_perception/hosts"   # ledger, loaders
for p_ in (SHARED_HOSTS, os.path.dirname(os.path.abspath(__file__))):
    if p_ not in sys.path:
        sys.path.insert(0, p_)
import first_detection_ledger as fl  # noqa: E402

RUNS, TAU = fl.RUNS, fl.TAU
LINK_IOU = 0.3
LINK_LO = 0.1                           # second tenure variant links through detections >= 0.1
PERSIST_MIN, PERSIST_STEPS, TRANSIENT_MAX = 3, 5, 2
ADJ = 1.5                               # steps are neighbours when at most ADJ x the sequence's median step apart
LOW_BAND = (0.001, 0.1)
EMA_TAU_S = 20.0
FP_CLASSES = ("duplicate", "wrong_class", "filtered_gt", "near_miss", "persistent", "track_cont", "transient", "other")
FINE = np.round(np.arange(0.30, 1.0001, 0.05), 2)                 # matched-score strata
COARSE = (0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0)
CONF3 = (0.3, 0.5, 0.7, 1.0)
K_GRID = (-2.0, -1.0, -0.5, -0.25, -0.1, -0.05, 0.0, 0.05, 0.1, 0.15, 0.25, 0.35, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 4.0)
N_FOLDS = 5
EPS = float(np.spacing(1))
BARS = {"cell_A_pool_points": 2.7, "cell_A_temporal_share": 0.5,
        "cross_context_kill": {"onempx_tespec": 0.8, "etram": 0.6}, "cross_context_build": 1.5,
        "tenure_auc_end_temporal": 0.60, "newborn_reopen_points": 1.5, "newborn_reopen_auc": 0.7,
        "crs_partial_rho": 0.4, "crs_reranker_pass": 0.4, "crs_reranker_kill": 0.2}


# ============================================================================ small helpers
def by_time(t: np.ndarray) -> Dict[int, np.ndarray]:
    o = np.argsort(t, kind="stable")
    return {int(t[o[a]]): o[a:b] for a, b in fl.groups(t[o])}


def ci(v: np.ndarray) -> List[Optional[float]]:
    v = np.asarray(v, np.float64)
    v = v[np.isfinite(v)]
    return [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))] if len(v) > 1 else [None, None]


def fmt_ci(c, nd: int = 2) -> str:
    if c is None or c[0] is None:
        return "[   n/a    ]"
    return f"[{c[0]:+.2f}, {c[1]:+.2f}]" if nd == 2 else f"[{c[0]:.{nd}f}, {c[1]:.{nd}f}]"


def rank_avg(x: np.ndarray) -> np.ndarray:
    """Average ranks (ties share their mean rank)."""
    u, inv, cnt = np.unique(x, return_inverse=True, return_counts=True)
    end = np.cumsum(cnt)
    return ((end - cnt + 1 + end) / 2.0)[inv]


def spearman(x: np.ndarray, y: np.ndarray, z: Optional[np.ndarray] = None) -> float:
    """Spearman correlation of x and y; with z, the partial correlation of the ranks given the ranks of z."""
    if len(x) < (4 if z is not None else 3):
        return float("nan")
    rx, ry = rank_avg(x), rank_avg(y)
    with np.errstate(invalid="ignore", divide="ignore"):
        r = np.corrcoef(rx, ry)[0, 1]
        if z is None:
            return float(r)
        rz = rank_avg(z)
        a, b = np.corrcoef(rx, rz)[0, 1], np.corrcoef(ry, rz)[0, 1]
        return float((r - a * b) / np.sqrt((1 - a * a) * (1 - b * b)))


def dtf_rows(ds, dataset: str, raw: np.ndarray) -> np.ndarray:
    """Rows of the stored detections that the loader keeps (Prophesee filter; 1 Mpx: top 100 per frame and class)."""
    re_ = ds.re
    d2 = raw["w"].astype(np.float64) ** 2 + raw["h"].astype(np.float64) ** 2
    keep = np.nonzero((raw["t"] > re_.SKIP_US) & (d2 >= re_.MIN_DIAG ** 2) & (raw["w"] >= re_.MIN_SIDE)
                      & (raw["h"] >= re_.MIN_SIDE))[0]
    if dataset == "onempx" and len(keep):
        d = raw[keep]
        o = np.lexsort((-d["class_confidence"], d["class_id"], d["t"]))
        key = d["t"][o].astype(np.int64) * 8 + d["class_id"][o]
        first = np.concatenate([[0], np.nonzero(np.diff(key))[0] + 1])
        start = np.repeat(first, np.diff(np.concatenate([first, [len(o)]])))
        keep = keep[np.sort(o[np.arange(len(o)) - start < 100])]
    return keep


def filtered_labels(ds, dataset: str, s: str, L: Dict) -> Tuple[np.ndarray, np.ndarray, np.ndarray, int, np.ndarray]:
    """(t, x0 y0 x1 y1, reason) of the labels the evaluation does not count, after 0.5 s; reason 0 = size filter,
    1 = class the host drops.  Then: number of loader GT boxes the unfiltered source reproduces (check), and the
    time of every label of the unfiltered source (label steps)."""
    re_, ho = ds.re, ds.ho
    if dataset == "onempx":
        ga, m = L["ga"], L["m"]
        x = ga[~m & (ga["t"] > re_.SKIP_US)]
        return x["t"].astype(np.int64), ho.xyxy(x), np.zeros(len(x), np.int8), int(m.sum()), ga["t"].astype(np.int64)
    rt = ds.rt
    tr = rt.resampled_tracks(s)
    cls, x0, y0, x1, y1, w, h, keep = rt._kept(tr)
    late = tr["t"] > re_.SKIP_US
    sel = ~keep & late
    return (tr["t"][sel].astype(np.int64), np.stack([x0, y0, x1, y1], 1)[sel].astype(np.float64),
            (cls[sel] < 0).astype(np.int8), int((keep & late).sum()), tr["t"].astype(np.int64))


def chain(ho, t: np.ndarray, box: np.ndarray, link: np.ndarray, steps: np.ndarray, nominal: float,
          reverse: bool = False) -> Tuple[np.ndarray, np.ndarray]:
    """Rows sorted by t.  ten[i] = consecutive neighbouring label steps before (after, if reverse) row i that hold a
    link row overlapping the chain (IoU >= LINK_IOU, followed step by step); known[i] = the neighbouring step exists."""
    n = len(t)
    ten, known = np.zeros(n, np.int32), np.zeros(n, bool)
    lo, hi = np.searchsorted(t, steps, "left"), np.searchsorted(t, steps, "right")
    order = range(len(steps) - 1, -1, -1) if reverse else range(len(steps))
    prev, prev_t = None, None
    for k in order:
        cur = np.arange(lo[k], hi[k])
        adj = prev_t is not None and abs(int(steps[k]) - prev_t) <= ADJ * nominal
        if len(cur) and adj:
            known[cur] = True
            if len(prev):
                ok = ho.box_iou(box[cur], box[prev]) >= LINK_IOU
                ten[cur] = np.where(ok, ten[prev][None, :] + 1, 0).max(1)
        prev, prev_t = cur[link[cur]], int(steps[k])
    return ten, known


def persist_count(ho, t: np.ndarray, box: np.ndarray, steps: np.ndarray, nominal: float) -> np.ndarray:
    """Rows (all unmatched, >= TAU) sorted by t: in how many of the previous PERSIST_STEPS label steps a row with
    IoU >= LINK_IOU to this box exists."""
    cnt = np.zeros(len(t), np.int8)
    lo, hi = np.searchsorted(t, steps, "left"), np.searchsorted(t, steps, "right")
    for k in np.nonzero(hi > lo)[0]:
        cur = np.arange(lo[k], hi[k])
        for d in range(1, PERSIST_STEPS + 1):
            j = k - d
            if j < 0 or steps[k] - steps[j] > (PERSIST_STEPS + 0.5) * nominal:
                break
            if hi[j] > lo[j]:
                cnt[cur] += ho.box_iou(box[cur], box[lo[j]:hi[j]]).max(1) >= LINK_IOU
    return cnt


def perm_scores(conf: np.ndarray, tp: np.ndarray, group: np.ndarray) -> np.ndarray:
    """Inside every group the true positives take the group's highest confidences; relative order kept otherwise."""
    o1 = np.lexsort((-conf.astype(np.float64), group))
    o2 = np.lexsort((-conf.astype(np.float64), ~tp, group))
    out = np.empty_like(conf)
    out[o2] = conf[o1]
    return out


# ============================================================================ exact AP from COCO's per-image matches
def compact(ev, keys: List, seq_index: Dict[str, int], n_seq: int) -> Dict:
    """COCOeval (evaluated) -> per category: score, (T, N) true-positive flags, image and sequence of every detection,
    GT boxes per sequence.  Area range "all", maxDets 100: what stats[0] / AP50 / AP75 use."""
    p = ev.params
    I, A = len(p.imgIds), len(p.areaRng)
    T = len(p.iouThrs)
    img_seq = np.array([seq_index[k[0]] for k in keys], np.int64)
    cats = []
    for k in range(len(p.catIds)):
        sc, tp, im = [], [], []
        npig = np.zeros(n_seq)
        for e in ev.evalImgs[k * A * I:k * A * I + I]:
            if e is None:
                continue
            assert list(e["aRng"]) == list(p.areaRng[0]) and e["maxDet"] == p.maxDets[-1]
            ii = int(e["image_id"]) - 1
            npig[img_seq[ii]] += int(np.count_nonzero(np.asarray(e["gtIgnore"]) == 0))
            n = len(e["dtScores"])
            if n:
                assert not np.asarray(e["dtIgnore"]).any()
                sc.append(np.asarray(e["dtScores"], np.float64))
                tp.append(np.asarray(e["dtMatches"]) > 0)
                im.append(np.full(n, ii, np.int64))
        img = np.concatenate(im) if im else np.zeros(0, np.int64)
        cats.append({"score": np.concatenate(sc) if sc else np.zeros(0), "img": img, "seq": img_seq[img],
                     "tp": np.concatenate(tp, 1) if tp else np.zeros((T, 0), bool), "npig": npig})
    return {"cats": cats, "rec": np.asarray(p.recThrs, np.float64), "iou": np.asarray(p.iouThrs, np.float64),
            "n_img": I, "img_seq": img_seq}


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


def ap_of(C: Dict, orders: Optional[List[np.ndarray]] = None, w: Optional[np.ndarray] = None) -> np.ndarray:
    """(T,) AP per IoU threshold, mean over the categories with GT (as COCO).  orders: detection order per category
    (default: by stored score); w: per-sequence integer weights (bootstrap multiplicities / fold masks)."""
    aps = []
    for ci_, c in enumerate(C["cats"]):
        npig = float(c["npig"].sum() if w is None else (c["npig"] * w).sum())
        if npig <= 0:
            continue
        o = np.argsort(-c["score"], kind="mergesort") if orders is None else orders[ci_]
        aps.append(_ap_cat(c["tp"][:, o], None if w is None else w[c["seq"][o]], npig, C["rec"]))
    return np.mean(aps, 0) if aps else np.full(len(C["iou"]), np.nan)


def boot_ap(C: Dict, Wm: np.ndarray, orders: Optional[List[np.ndarray]] = None) -> np.ndarray:
    """(B, 3) mAP, AP50, AP75 of every sequence resample (rows of Wm = multiplicities)."""
    pre = []
    for ci_, c in enumerate(C["cats"]):
        o = np.argsort(-c["score"], kind="mergesort") if orders is None else orders[ci_]
        pre.append((np.ascontiguousarray(c["tp"][:, o]), c["seq"][o], c["npig"]))
    i50, i75 = int(np.argmin(np.abs(C["iou"] - 0.5))), int(np.argmin(np.abs(C["iou"] - 0.75)))
    out = np.full((len(Wm), 3), np.nan)
    for b, w in enumerate(Wm):
        aps = []
        for tp_s, sq, npig_s in pre:
            npig = float((npig_s * w).sum())
            if npig > 0:
                aps.append(_ap_cat(tp_s, w[sq], npig, C["rec"]))
        if aps:
            a = np.mean(aps, 0)
            out[b] = a.mean(), a[i50], a[i75]
    return out


# ============================================================================ per-sequence analysis
def analyse(ds, dataset: str, s: str) -> Dict:
    ho, re_ = ds.ho, ds.re
    L = ds.load(s)
    ga, m, dtf = L["ga"], L["m"], L["dtf"]
    gte = ga[m]
    raw = ds.z[s + "__dt"]
    assert len(raw) < 2 or (np.diff(raw["t"]) >= 0).all(), s
    keep = dtf_rows(ds, dataset, raw)
    assert len(keep) == len(dtf) and np.array_equal(raw[keep], dtf), (s, len(keep), len(dtf))
    n = len(dtf)
    cf = dtf["class_confidence"]
    hi = cf >= TAU
    mi, ma = ho.match_idx(gte, dtf, TAU), ho.match_idx(gte, dtf, -1.0)
    tp3 = np.zeros(n, bool); tp3[mi[mi >= 0]] = True
    tpa = np.zeros(n, bool); tpa[ma[ma >= 0]] = True
    gt_t = np.unique(gte["t"])
    scored = np.isin(dtf["t"], gt_t)
    fp = hi & ~tp3
    box, cls = ho.xyxy(dtf), dtf["class_id"].astype(np.int64)

    xt, xbox, xwhy, n_src, lab_t = filtered_labels(ds, dataset, s, L)
    steps = np.unique(np.concatenate([raw["t"].astype(np.int64), ga["t"].astype(np.int64), lab_t]))
    dstep = np.diff(steps)
    if dataset == "etram":
        nominal = float(ds.rt.WIN_US)                               # labels sit on the 50 ms window grid
    else:
        nominal = float(np.median(dstep)) if len(dstep) else float(re_.WIN_US)
    step_of = np.searchsorted(steps, dtf["t"])

    # ---- relation of every FP to the labels of its frame
    gT, xT = by_time(gte["t"]), by_time(xt)
    gbox, gcls, ghit = ho.xyxy(gte), gte["class_id"].astype(np.int64), mi >= 0
    iou_same, iou_other, iou_other_hit, iou_filt = np.zeros(n), np.zeros(n), np.zeros(n), np.zeros(n)
    same_hit, filt_why = np.zeros(n, bool), np.full(n, -1, np.int8)
    fi = np.nonzero(fp)[0]
    for a, b in fl.groups(dtf["t"][fi]):
        cur = fi[a:b]
        t = int(dtf["t"][cur[0]])
        gi = gT.get(t)
        if gi is not None:
            iou = ho.box_iou(box[cur], gbox[gi])
            same = cls[cur][:, None] == gcls[gi][None]
            v = np.where(same, iou, -1.0)
            j = v.argmax(1)
            vb = v[np.arange(len(cur)), j]
            iou_same[cur] = np.maximum(vb, 0)
            same_hit[cur] = ghit[gi[j]] & (vb > 0)
            oth, gh = np.where(~same, iou, -1.0), ghit[gi][None, :]
            iou_other[cur] = np.maximum(np.where(~gh, oth, -1.0).max(1), 0)       # other-class GT box nobody matched
            iou_other_hit[cur] = np.maximum(np.where(gh, oth, -1.0).max(1), 0)    # other-class GT box already matched
        xi = xT.get(t)
        if xi is not None:
            iou = ho.box_iou(box[cur], xbox[xi])
            j = iou.argmax(1)
            iou_filt[cur] = iou[np.arange(len(cur)), j]
            filt_why[cur] = xwhy[xi[j]]

    # ---- temporal quantities on every stored detection >= LINK_LO (also those the evaluation filter drops)
    rc = raw["class_confidence"]
    sub = np.nonzero(rc >= min(LINK_LO, TAU))[0]
    pos = np.full(len(raw), -1, np.int64); pos[sub] = np.arange(len(sub))
    row = pos[keep]                                                 # dtf row -> sub row (-1 under LINK_LO)
    st, sbox = raw["t"][sub].astype(np.int64), ho.xyxy(raw[sub])
    s_hi = rc[sub] >= TAU
    s_tp = np.zeros(len(sub), bool); s_tp[row[tp3]] = True
    ten3_s, known_s = chain(ho, st, sbox, s_hi, steps, nominal)
    fwd3_s, knownf_s = chain(ho, st, sbox, s_hi, steps, nominal, reverse=True)
    ten1_s, _ = chain(ho, st, sbox, np.ones(len(sub), bool), steps, nominal)
    u = np.nonzero(s_hi & ~s_tp)[0]                                 # unmatched >= TAU, evaluated or not
    back, _ = chain(ho, st[u], sbox[u], np.ones(len(u), bool), steps, nominal)
    fwd, _ = chain(ho, st[u], sbox[u], np.ones(len(u), bool), steps, nominal, reverse=True)
    pc = persist_count(ho, st[u], sbox[u], steps, nominal)
    run_s = ten3_s + fwd3_s + 1                                     # response length through EVERY detection >= TAU
    runu_s, pc_s = np.zeros(len(sub), np.int32), np.zeros(len(sub), np.int8)
    runu_s[u], pc_s[u] = back + fwd + 1, pc                         # length of the unmatched part only
    ten3, ten1, known, known_f = np.zeros(n, np.int32), np.zeros(n, np.int32), np.zeros(n, bool), np.zeros(n, bool)
    run, run_u, pcount = np.zeros(n, np.int32), np.zeros(n, np.int32), np.zeros(n, np.int8)
    h = np.nonzero(hi)[0]
    assert (row[h] >= 0).all(), s
    ten3[h], ten1[h], known[h], known_f[h] = ten3_s[row[h]], ten1_s[row[h]], known_s[row[h]], knownf_s[row[h]]
    run[h], run_u[h], pcount[h] = run_s[row[h]], runu_s[row[h]], pc_s[row[h]]
    assert (run[fp] >= run_u[fp]).all() and (run_u[fp] >= 1).all(), s

    # ---- one class per FP (lowest priority first, overwritten by the stronger rules)
    c = np.full(n, FP_CLASSES.index("other"), np.int8)
    c[(run <= TRANSIENT_MAX) & known & known_f] = FP_CLASSES.index("transient")
    c[(run > TRANSIENT_MAX) & (run_u <= TRANSIENT_MAX)] = FP_CLASSES.index("track_cont")
    c[pcount >= PERSIST_MIN] = FP_CLASSES.index("persistent")
    c[(iou_same >= 0.3) & (iou_same < 0.5)] = FP_CLASSES.index("near_miss")
    c[iou_filt >= 0.5] = FP_CLASSES.index("filtered_gt")
    c[iou_other_hit >= 0.5] = FP_CLASSES.index("duplicate")         # second box, of another class, on a matched object
    c[iou_other >= 0.5] = FP_CLASSES.index("wrong_class")           # other-class GT box that nobody matched
    c[iou_same >= 0.5] = FP_CLASSES.index("duplicate")
    code = np.full(n, -1, np.int8)                                  # -1 not a FP, -2 FP in a frame COCO does not score
    code[fp & scored] = c[fp & scored]
    code[fp & ~scored] = -2

    # ---- low-score rate per label step (all stored detections) and its causal running average
    floor = float(rc.min()) if len(rc) else float("nan")
    per_step = np.bincount(np.searchsorted(steps, raw["t"]), minlength=len(steps))
    return {"ga": ga, "gte": gte, "dtf": dtf, "raw_conf": rc, "raw_step": np.searchsorted(steps, raw["t"]),
            "steps": steps, "nominal": nominal, "dstep": dstep, "step_of": step_of, "scored": scored, "gt_t": gt_t,
            "hi": hi, "tp3": tp3, "tpa": tpa, "fp": fp, "cls": cls, "code": code, "iou_same": iou_same,
            "same_hit": same_hit, "iou_other": iou_other, "iou_other_hit": iou_other_hit, "iou_filt": iou_filt,
            "filt_why": filt_why, "run": run, "run_u": run_u, "known_f": known_f, "pcount": pcount, "ten3": ten3, "ten1": ten1, "known": known, "floor": floor,
            "max_per_step": int(per_step.max()) if len(per_step) else 0, "n_filtered_labels": len(xt),
            "n_filtered_dropped_class": int((xwhy == 1).sum()), "src_gt": n_src, "mismatch": int((tp3 != (tpa & hi)).sum())}


def low_rate(p: Dict, band: Tuple[float, float]) -> Tuple[np.ndarray, np.ndarray]:
    """Per label step: count of stored detections in the band, and its causal exponential average (tau 20 s)."""
    steps = p["steps"]
    sel = (p["raw_conf"] >= band[0]) & (p["raw_conf"] < band[1])
    cnt = np.bincount(p["raw_step"][sel], minlength=len(steps)).astype(np.float64)
    r = cnt.copy()
    for k in range(1, len(steps)):
        eta = 1.0 - np.exp(-(steps[k] - steps[k - 1]) / 1e6 / EMA_TAU_S)
        r[k] = r[k - 1] + eta * (cnt[k] - r[k - 1])
    return cnt, r


# ============================================================================ arms (COCO)
_CTX: Dict = {}


def arm_dets(name: str, p: Dict) -> np.ndarray:
    d = p["dtf"]
    if name == "base":
        return d
    if name in p["delete"]:
        return d[~p["delete"][name]]
    out = d.copy()
    out["class_confidence"] = p["rank"][name]
    return out


def run_arm(name: str) -> Dict:
    t0 = time.time()
    P, seqs, re_, Wm = _CTX["P"], _CTX["seqs"], _CTX["re"], _CTX["Wm"]
    per = {s: {"gt": P[s]["ga"], "dt": arm_dets(name, P[s])} for s in seqs}
    n_d = int(sum(len(v["dt"]) for v in per.values()))
    out, ev, keys = re_.coco_map(per, return_eval=True)
    del per
    r = {"name": name, "dets": n_d, **fl.summarize(out), "frames": out["frames"], "gt_boxes": out["gt_boxes"]}
    if ev is not None:
        C = compact(ev, keys, {s: i for i, s in enumerate(seqs)}, len(seqs))
        del ev
        a = ap_of(C)
        r["fast_minus_coco"] = float(a.mean() - out["AP"])
        r["boot"] = boot_ap(C, Wm) if Wm is not None else None
        if name == "base":
            r["C"], r["keys"] = C, keys
    r["seconds"] = time.time() - t0
    return r


# ============================================================================ CRS gate c
def reranker(C: Dict, rate_img: np.ndarray, n_seq: int, Wm: Optional[np.ndarray], seed: int, cache: Dict) -> Dict:
    sd = float(np.std(rate_img))
    if not sd > 0:
        return {"skipped": "the rate is constant over the scored frames"}
    cats = C["cats"]
    mu = float(np.mean(rate_img))                                    # GT-free origin: without it every fold's k adds
    z0 = [np.log(np.clip(c["score"], 1e-6, 1 - 1e-6) / (1 - np.clip(c["score"], 1e-6, 1 - 1e-6))) for c in cats]
    r = [(rate_img[c["img"]] - mu) / sd for c in cats]               # an offset -k x mean(rate) nobody fitted

    def orders(k) -> List[np.ndarray]:                               # k: scalar, or one value per sequence
        return [np.argsort(-(z - (k if np.isscalar(k) else k[c["seq"]]) * x), kind="mergesort")
                for z, x, c in zip(z0, r, cats)]

    od = {k: orders(k) for k in K_GRID}
    base = ap_of(C, od[0.0])
    curve = {k: float(100 * (ap_of(C, od[k]).mean() - base.mean())) for k in K_GRID}
    K = min(N_FOLDS, n_seq)
    fold = np.random.default_rng(seed).permutation(n_seq) % K
    pref = sorted(K_GRID, key=abs)                                   # ties go to the smaller |k|
    k_fold = []
    for f in range(K):
        w = (fold != f).astype(np.int64)
        v = {k: float(ap_of(C, od[k], w).mean()) for k in pref}
        k_fold.append(max(pref, key=lambda k: v[k]))
    k_seq = np.array([k_fold[f] for f in fold], np.float64)
    of = orders(k_seq)
    fin = ap_of(C, of)
    i50 = int(np.argmin(np.abs(C["iou"] - 0.5)))
    kb = max(pref, key=lambda k: curve[k])
    out = {"rate_mean": mu, "rate_sd": sd, "k_per_fold": k_fold, "folds": K, "in_sample_curve_points": curve,
           "in_sample_best_k": kb, "in_sample_best_points": curve[kb],
           "d_mAP_points": float(100 * (fin.mean() - base.mean())), "d_AP50_points": float(100 * (fin[i50] - base[i50])),
           "base_mAP_logit_order": float(100 * base.mean())}
    if Wm is not None:
        if "base" not in cache:
            cache["base"] = boot_ap(C, Wm, od[0.0])
        d = 100 * (boot_ap(C, Wm, of) - cache["base"])
        out["d_mAP_ci"], out["d_AP50_ci"] = ci(d[:, 0]), ci(d[:, 1])
        d = 100 * (boot_ap(C, Wm, od[kb]) - cache["base"])           # optimistic: k chosen on the same sequences
        out["in_sample_best_ci"] = ci(d[:, 0])

    # held-out estimate without any origin: per fold, the held-out sequences alone, the fold's k against k = 0
    pt, bs = [], []
    for f in range(K):
        held = fold == f
        sub = {"rec": C["rec"], "iou": C["iou"], "cats": []}
        o_k, o_0 = [], []
        for z, x, c in zip(z0, r, cats):
            m = held[c["seq"]]
            sub["cats"].append({"tp": np.ascontiguousarray(c["tp"][:, m]), "seq": c["seq"][m], "npig": c["npig"] * held})
            o_k.append(np.argsort(-(z[m] - k_fold[f] * x[m]), kind="mergesort"))
            o_0.append(np.argsort(-z[m], kind="mergesort"))
        a_k, a_0 = ap_of(sub, o_k), ap_of(sub, o_0)
        pt.append([100 * (a_k.mean() - a_0.mean()), 100 * (a_k[i50] - a_0[i50])])
        if Wm is not None:
            bs.append(100 * (boot_ap(sub, Wm, o_k) - boot_ap(sub, Wm, o_0)))
    pt_ = np.array(pt)
    out["heldout_fold_d_mAP_points"] = [float(v) for v in pt_[:, 0]]
    out["heldout_d_mAP_points"], out["heldout_d_AP50_points"] = float(np.nanmean(pt_[:, 0])), float(np.nanmean(pt_[:, 1]))
    if bs:
        with np.errstate(invalid="ignore"), warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            d = np.nanmean(np.stack(bs), 0)                          # (B, 3): mean over the folds present in the resample
        out["heldout_d_mAP_ci"], out["heldout_d_AP50_ci"] = ci(d[:, 0]), ci(d[:, 1])
    return out


# ============================================================================ tenure AUC
def auc_hist(a: np.ndarray, b: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """a, b (..., V): counts of true / false positives per tenure value (ascending).  Returns U = sum over pairs of
    1[tp > fp] + 0.5 [tp == fp], and the number of pairs."""
    below = np.cumsum(b, -1) - b
    return (a * (below + 0.5 * b)).sum(-1), a.sum(-1) * b.sum(-1)


def tenure_stats(H: np.ndarray, Wm: Optional[np.ndarray]) -> Dict:
    """H (S, n_fine, 2, V) counts [sequence, confidence stratum, FP / TP, tenure rank]."""
    def stats(h: np.ndarray) -> Dict[str, np.ndarray]:               # h (..., n_fine, 2, V)
        a, b = h[..., 1, :], h[..., 0, :]
        U, N = auc_hist(a, b)                                        # (..., n_fine)
        Uo, No = auc_hist(a.sum(-2), b.sum(-2))
        with np.errstate(invalid="ignore", divide="ignore"):
            out = {"overall": Uo / No, "matched": U.sum(-1) / N.sum(-1)}
            for lo_, hi_ in zip(COARSE[:-1], COARSE[1:]):
                sl = (FINE[:-1] >= lo_ - 1e-9) & (FINE[:-1] < hi_ - 1e-9)
                Uc, Nc = auc_hist(a[..., sl, :].sum(-2), b[..., sl, :].sum(-2))
                out[f"{lo_:.1f}-{hi_:.1f}"] = Uc / Nc
        return out
    tot = H.sum(0).astype(np.float64)
    pt = stats(tot)
    res = {k: {"auc": float(v)} for k, v in pt.items()}
    for lo_, hi_ in zip(COARSE[:-1], COARSE[1:]):
        sl = (FINE[:-1] >= lo_ - 1e-9) & (FINE[:-1] < hi_ - 1e-9)
        res[f"{lo_:.1f}-{hi_:.1f}"].update({"tp": int(tot[sl, 1].sum()), "fp": int(tot[sl, 0].sum())})
    res["overall"].update({"tp": int(tot[:, 1].sum()), "fp": int(tot[:, 0].sum())})
    if Wm is not None:
        Hf = H.reshape(H.shape[0], -1).astype(np.float64)
        bs: Dict[str, List[np.ndarray]] = {k: [] for k in pt}
        for a0 in range(0, len(Wm), 50):
            hb = (Wm[a0:a0 + 50].astype(np.float64) @ Hf).reshape((-1,) + H.shape[1:])
            for k, v in stats(hb).items():
                bs[k].append(v)
        for k in pt:
            res[k]["ci"] = ci(np.concatenate(bs[k]))
    return res


# ============================================================================ main
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=("etram", "onempx"))
    ap.add_argument("--run", required=True)
    ap.add_argument("--split", default="test")
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int, default=0, help="first N sequences only (smoke)")
    ap.add_argument("--no-map", action="store_true", help="counts, tenure AUC and gate b only (no COCO scoring)")
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--workers", type=int, default=min(3, int(os.environ.get("SLURM_CPUS_PER_TASK", "1"))),
                    help="COCO arms scored in parallel (each about 4-5 G on the full 1 Mpx split)")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    t0 = time.time()
    ds = fl.Etram(a.run, a.split) if a.dataset == "etram" else fl.OneMpx(a.run, a.split)
    re_ = ds.re
    seqs = ds.seqs()
    if a.limit:
        seqs = seqs[:a.limit]
    S = len(seqs)
    out_path = a.out if os.path.isabs(a.out) else os.path.join(RUNS, a.out)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    print(f"{a.dataset} {a.run}: {S} sequences" + (" (SMOKE: --limit, no number here is a result)" if a.limit else "")
          + f", out {out_path}", flush=True)
    rng = np.random.default_rng(a.seed)
    Wm = None
    if S >= 2 and a.n_boot > 0:
        Wm = np.stack([np.bincount(r, minlength=S) for r in rng.integers(0, S, (a.n_boot, S))]).astype(np.int64)

    P: Dict[str, Dict] = {}
    for si, s in enumerate(seqs):
        P[s] = analyse(ds, a.dataset, s)
        if si % 10 == 9 or si + 1 == S:
            print(f"pass {si + 1}/{S} sequences {time.time() - t0:.0f} s", flush=True)
    floor = float(np.nanmin([P[s]["floor"] for s in seqs]))
    dstep = np.concatenate([P[s]["dstep"] for s in seqs]).astype(np.float64)
    nom = np.array([P[s]["nominal"] for s in seqs])
    gaps = float(np.mean(np.concatenate([P[s]["dstep"] > ADJ * P[s]["nominal"] for s in seqs]))) if len(dstep) else float("nan")
    res: Dict = {"dataset": a.dataset, "run": a.run, "sequences": S, "smoke_limit": a.limit, "tau": TAU,
                 "stored_conf_floor": floor, "bars": BARS,
                 "step_grid": {"median_step_ms": float(np.median(nom)) / 1e3, "min_seq_median_ms": float(nom.min()) / 1e3,
                               "max_seq_median_ms": float(nom.max()) / 1e3, "share_of_steps_after_a_gap": gaps,
                               "max_stored_dets_per_step": int(max(P[s]["max_per_step"] for s in seqs))},
                 "filtered_labels": {"n": int(sum(P[s]["n_filtered_labels"] for s in seqs)),
                                     "of_which_dropped_class": int(sum(P[s]["n_filtered_dropped_class"] for s in seqs)),
                                     "source": ("stored 1 Mpx labels failing the size filter; original truck / bus / sign / "
                                                "light labels are not on disk" if a.dataset == "onempx" else
                                                "eTraM raw labels on the window grid: dropped classes and boxes under the size filter"),
                                     "loader_gt_after_0.5s": int(sum(len(P[s]["gte"]) for s in seqs)),
                                     "same_boxes_from_unfiltered_source": int(sum(P[s]["src_gt"] for s in seqs))},
                 "greedy_match_mismatch": int(sum(P[s]["mismatch"] for s in seqs))}
    print(f"stored confidence floor {floor:.4f}; label step {res['step_grid']['median_step_ms']:.0f} ms (per-sequence median "
          f"{res['step_grid']['min_seq_median_ms']:.0f}-{res['step_grid']['max_seq_median_ms']:.0f}), {gaps:.3%} of steps follow a gap; "
          f"at most {res['step_grid']['max_stored_dets_per_step']} stored detections in a step", flush=True)
    fl_ = res["filtered_labels"]
    print(f"filtered-out labels after 0.5 s: {fl_['n']} ({fl_['of_which_dropped_class']} of a dropped class); evaluated GT "
          f"{fl_['loader_gt_after_0.5s']} (unfiltered source gives {fl_['same_boxes_from_unfiltered_source']})", flush=True)

    # ------------------------------------------------------------------ (a) counts
    cat = lambda k: np.concatenate([P[s][k] for s in seqs])                                   # noqa: E731
    sq = np.concatenate([np.full(len(P[s]["dtf"]), i) for i, s in enumerate(seqs)])
    code, conf, hi, tp3, scored = cat("code"), cat("dtf")["class_confidence"], cat("hi"), cat("tp3"), cat("scored")
    isfp = code >= 0
    n_fp, n_tp = int(isfp.sum()), int((tp3 & scored).sum())
    counts = np.stack([np.bincount(sq[code == c], minlength=S) for c in range(len(FP_CLASSES))], 1).astype(np.float64)
    iou_same, iou_other, iou_filt, run, pcount = cat("iou_same"), cat("iou_other"), cat("iou_filt"), cat("run"), cat("pcount")
    iou_other_hit, run_u, both = cat("iou_other_hit"), cat("run_u"), cat("known") & cat("known_f")
    near = (iou_same >= 0.3) & (iou_same < 0.5)
    short = run <= TRANSIENT_MAX
    member = {"duplicate: same-class GT, IoU >= 0.5": iou_same >= 0.5,
              "duplicate: matched other-class GT, IoU >= 0.5": iou_other_hit >= 0.5,
              "wrong class: unmatched other-class GT, IoU >= 0.5": iou_other >= 0.5,
              "filtered-out label, IoU >= 0.5": iou_filt >= 0.5, "filtered-out label, IoU >= 0.3": iou_filt >= 0.3,
              "  of which a dropped class (IoU >= 0.5)": (iou_filt >= 0.5) & (cat("filt_why") == 1),
              "near miss (same-class GT, IoU 0.3-0.5)": near, "  near miss of an unmatched GT box": near & ~cat("same_hit"),
              "  loose second box on a matched GT box": near & cat("same_hit"),
              "persistent (>= 3 of the 5 steps before)": pcount >= PERSIST_MIN,
              "response <= 2 steps, both neighbours known": short & both, "  of which a single step": (run == 1) & both,
              "response <= 2 steps, a neighbouring step unknown": short & ~both,
              "unmatched part <= 2 steps (the rule before the fix)": run_u <= TRANSIENT_MAX,
              "unmatched part <= 2 steps inside a response >= 3": ~short & (run_u <= TRANSIENT_MAX),
              "response reaches a matched detection": run > run_u,
              "no label contact (IoU < 0.1 with every label)": (iou_same < 0.1) & (iou_other < 0.1) & (iou_other_hit < 0.1) & (iou_filt < 0.1)}
    cb = np.digitize(conf, CONF3[1:-1])
    res["fp"] = {"detections_ge_tau_scored_frames": int((hi & scored).sum()), "tp": n_tp, "fp": n_fp,
                 "precision": n_tp / max(n_tp + n_fp, 1), "fp_in_unscored_frames": int((code == -2).sum()),
                 "classes": {}, "membership_non_exclusive": {k: {"n": int((v & isfp).sum()), "share": float((v & isfp).sum() / max(n_fp, 1))}
                                                             for k, v in member.items()},
                 "other_run_length": {k: int(((code == FP_CLASSES.index("other")) & m_).sum()) for k, m_ in
                                      (("3-5", (run >= 3) & (run <= 5)), ("6-20", (run > 5) & (run <= 20)), (">20", run > 20))}}
    print(f"\n(a) detections >= {TAU} in scored frames: {n_tp + n_fp} = {n_tp} matched + {n_fp} false positives "
          f"(precision {res['fp']['precision']:.3f}); {res['fp']['fp_in_unscored_frames']} more in frames COCO does not score", flush=True)
    T_, O_ = FP_CLASSES.index("transient"), FP_CLASSES.index("other")
    res["fp"]["transient_single_step"] = int(((code == T_) & (run == 1)).sum())
    res["fp"]["other_short_next_to_unknown_step"] = int(((code == O_) & short & ~both).sum())
    print(f"{'class':13s} {'n':>8s} {'share':>6s}  {'95% (sequences)':>16s} | share at conf " +
          " ".join(f"{lo_:.1f}-{hi_:.1f}" for lo_, hi_ in zip(CONF3[:-1], CONF3[1:])) + " | median conf", flush=True)
    for c, nm in enumerate(FP_CLASSES):
        mk = code == c
        iv = fl.boot(counts, lambda t, c=c: t[c] / t.sum(), rng)
        byc = [float((mk & (cb == b)).sum() / max((isfp & (cb == b)).sum(), 1)) for b in range(len(CONF3) - 1)]
        res["fp"]["classes"][nm] = {"n": int(mk.sum()), "share": float(mk.sum() / max(n_fp, 1)), "share_ci": iv,
                                    "share_by_conf": dict(zip([f"{lo_}-{hi_}" for lo_, hi_ in zip(CONF3[:-1], CONF3[1:])], byc)),
                                    "median_conf": float(np.median(conf[mk])) if mk.any() else None}
        print(f"{nm:13s} {int(mk.sum()):8d} {mk.sum() / max(n_fp, 1):6.3f}  [{iv[0]:.3f}, {iv[1]:.3f}]   |               "
              + "   ".join(f"{v:5.3f}" for v in byc) + f"   | {res['fp']['classes'][nm]['median_conf'] or float('nan'):.3f}", flush=True)
    print("FPs per conf bin: " + "  ".join(f"{lo_:.1f}-{hi_:.1f}: {int((isfp & (cb == b)).sum())}"
                                           for b, (lo_, hi_) in enumerate(zip(CONF3[:-1], CONF3[1:]))), flush=True)
    print("rule membership, not exclusive (share of all FPs):", flush=True)
    for k, v in res["fp"]["membership_non_exclusive"].items():
        print(f"    {k:48s} {v['n']:8d} {v['share']:.3f}", flush=True)
    print(f"    'other' by run length: {res['fp']['other_run_length']}; short next to an unknown step: "
          f"{res['fp']['other_short_next_to_unknown_step']}; transient of a single step: {res['fp']['transient_single_step']}", flush=True)

    # ------------------------------------------------------------------ (c) tenure AUC
    known = cat("known")
    use = hi & scored & known
    fine = np.clip(np.digitize(conf, FINE[1:-1]), 0, len(FINE) - 2)
    res["tenure"] = {"unknown_tenure_left_out": int((hi & scored & ~known).sum()), "link_iou": LINK_IOU}
    print(f"\n(c) causal tenure, detections >= {TAU} in scored frames with a known previous step: {int(use.sum())} "
          f"({res['tenure']['unknown_tenure_left_out']} left out)", flush=True)
    for key, lab in (("ten3", f"links >= {TAU}"), ("ten1", f"links >= {LINK_LO}")):
        ten = cat(key)
        vals, inv = np.unique(ten[use], return_inverse=True)
        H = np.zeros((S, len(FINE) - 1, 2, max(len(vals), 1)), np.int64)
        np.add.at(H, (sq[use], fine[use], tp3[use].astype(np.int64), inv), 1)
        r = tenure_stats(H, Wm)
        t_tp, t_fp = ten[use & tp3], ten[use & ~tp3]
        r["tenure0_share_tp"] = float((t_tp == 0).mean()) if len(t_tp) else None
        r["tenure0_share_fp"] = float((t_fp == 0).mean()) if len(t_fp) else None
        r["median_tp"], r["median_fp"] = (float(np.median(t_tp)) if len(t_tp) else None), (float(np.median(t_fp)) if len(t_fp) else None)
        res["tenure"][key] = r
        print(f"  {lab}: tenure 0 in {r['tenure0_share_tp']:.3f} of TPs and {r['tenure0_share_fp']:.3f} of FPs; median "
              f"{r['median_tp']:.0f} vs {r['median_fp']:.0f} steps", flush=True)
        print(f"    AUC overall {r['overall']['auc']:.3f} {fmt_ci(r['overall'].get('ci'), 3)}   MATCHED SCORE "
              f"{r['matched']['auc']:.3f} {fmt_ci(r['matched'].get('ci'), 3)}", flush=True)
        print("    by confidence: " + "  ".join(f"{k} {r[k]['auc']:.3f} ({r[k]['tp']}/{r[k]['fp']})" for k in r
                                                if k[0].isdigit() and r[k]["auc"] is not None and np.isfinite(r[k]["auc"])), flush=True)
    json.dump(fl.clean(res), open(out_path, "w"), indent=1)

    # ------------------------------------------------------------------ (e) gate b: low-score rate vs FP rate
    have_band = floor < LOW_BAND[0] * 1.5
    band = LOW_BAND if have_band else (floor, TAU)
    rate_seq, fp_seq, gt_seq, fpshare_seq = np.zeros(S), np.zeros(S), np.zeros(S), np.zeros(S)
    for i, s in enumerate(seqs):
        p = P[s]
        cnt, run_r = low_rate(p, band)
        p["rate_cnt"], p["rate_run"] = cnt, run_r
        sc = np.isin(p["steps"], p["gt_t"])
        nf = max(int(sc.sum()), 1)
        rate_seq[i] = cnt[sc].mean() if sc.any() else np.nan
        fp_seq[i] = (p["code"] >= 0).sum() / nf
        gt_seq[i] = len(p["gte"]) / nf
        fpshare_seq[i] = (p["code"] >= 0).sum() / max(int((p["hi"] & p["scored"]).sum()), 1)
    okb = np.isfinite(rate_seq)                                     # a sequence without a scored frame has no rate
    Sb = int(okb.sum())
    crs: Dict = {"band": list(band), "band_is_the_gate_band": bool(have_band), "stored_conf_floor": floor, "n_sequences": Sb,
                 "sequences_without_scored_frame_left_out": S - Sb,
                 "low_rate_per_frame": fl.quant(rate_seq[okb]) if hasattr(fl, "quant") else None}
    xb, gb = rate_seq[okb], gt_seq[okb]
    for nm, y in (("fp_per_frame", fp_seq), ("fp_share_of_detections", fpshare_seq)):
        y = y[okb]
        assert np.isfinite(xb).all() and np.isfinite(y).all() and np.isfinite(gb).all()
        rho, part = spearman(xb, y), spearman(xb, y, gb)
        e = {"spearman": rho, "partial_spearman_given_gt_per_frame": part}
        if Sb >= 8:
            ix = rng.integers(0, Sb, (2000, Sb))
            e["spearman_ci"] = ci(np.array([spearman(xb[j], y[j]) for j in ix]))
            e["partial_ci"] = ci(np.array([spearman(xb[j], y[j], gb[j]) for j in ix]))
        crs[nm] = e
    crs["spearman_low_rate_vs_gt_per_frame"] = spearman(xb, gb)
    rate_seq = np.where(okb, rate_seq, float(np.mean(xb)) if Sb else 0.0)   # such a sequence has no image in COCO either
    res["crs"] = crs
    print(f"\n(e) low-score band [{band[0]:.3f}, {band[1]:.3f})" + ("" if have_band else
          f"  SUBSTITUTE: the stored floor is {floor:.3f}, the gate band [0.001, 0.1) does not exist in this dump"), flush=True)
    print(f"  gate b over {Sb} sequences ({S - Sb} without a scored frame left out): Spearman(low-score rate, FP per frame) {crs['fp_per_frame']['spearman']:.3f} "
          f"{fmt_ci(crs['fp_per_frame'].get('spearman_ci'), 3)}; PARTIAL given GT per frame "
          f"{crs['fp_per_frame']['partial_spearman_given_gt_per_frame']:.3f} {fmt_ci(crs['fp_per_frame'].get('partial_ci'), 3)}", flush=True)
    print(f"  with the FP share of detections instead: {crs['fp_share_of_detections']['spearman']:.3f}, partial "
          f"{crs['fp_share_of_detections']['partial_spearman_given_gt_per_frame']:.3f}; low-score rate vs GT per frame "
          f"{crs['spearman_low_rate_vs_gt_per_frame']:.3f}", flush=True)
    json.dump(fl.clean(res), open(out_path, "w"), indent=1)

    if a.no_map:
        print(f"wrote {out_path} | {time.time() - t0:.0f} s", flush=True)
        return

    # ------------------------------------------------------------------ arms
    tpa = cat("tpa")
    cls_all, step_all = cat("cls"), cat("step_of")
    elig = scored
    g_frame = (sq.astype(np.int64) * 10_000_000 + step_all) * 8 + cls_all
    ranks = {"rank_frame": g_frame, "rank_seq": sq.astype(np.int64) * 8 + cls_all}
    if a.limit:
        ranks["rank_global_perm"] = cls_all                          # smoke check: must equal rank_global
    new = {}
    for nm, g in ranks.items():
        v = conf.copy()
        v[elig] = perm_scores(conf[elig], tpa[elig], g[elig])
        new[nm] = v
    v = conf.copy(); v[tpa] += 1.0
    new["rank_global"] = v
    ten3, ten1 = cat("ten3"), cat("ten1")
    delete = {f"del_{nm}": code == c for c, nm in enumerate(FP_CLASSES)}
    below = ~tpa & scored & ~hi                                     # unmatched under TAU: no class in (a)
    delete["del_transient1"] = (code == T_) & (run == 1)
    delete["del_transient_other"] = (code == T_) | (code == O_)
    delete["del_transient_below"] = (code == T_) | below
    delete["del_temporal_upper"] = (code == T_) | (code == O_) | below
    delete["del_all_fp"] = isfp
    delete["del_all_below_tau"] = below
    delete["del_all_unmatched"] = ~tpa & scored
    delete["newborn_fp"] = isfp & known & (ten3 == 0)
    delete[f"newborn_fp_link{LINK_LO}"] = isfp & known & (ten1 == 0)
    delete["newborn_all"] = hi & scored & known & (ten3 == 0)
    off = np.cumsum([0] + [len(P[s]["dtf"]) for s in seqs])
    for i, s in enumerate(seqs):
        P[s]["delete"] = {k: m_[off[i]:off[i + 1]] for k, m_ in delete.items()}
        P[s]["rank"] = {k: m_[off[i]:off[i + 1]] for k, m_ in new.items()}
    arms = ["base"] + list(delete) + ["rank_frame", "rank_seq", "rank_global"] + (["rank_global_perm"] if a.limit else [])
    _CTX.update({"P": P, "seqs": seqs, "re": re_, "Wm": Wm})
    R: Dict[str, Dict] = {}
    print(f"\nscoring {len(arms)} arms with COCO, {a.workers} at a time, {0 if Wm is None else len(Wm)} sequence resamples each "
          f"| {time.time() - t0:.0f} s", flush=True)
    if a.workers > 1:
        with mp.get_context("fork").Pool(a.workers, maxtasksperchild=1) as pool:
            for r in pool.imap_unordered(run_arm, arms):
                R[r["name"]] = r
                print(f"  scored {r['name']:22s} mAP {100 * r['AP']:.2f} in {r['seconds']:.0f} s | {time.time() - t0:.0f} s", flush=True)
    else:
        for nm in arms:
            R[nm] = run_arm(nm)
            print(f"  scored {nm:22s} mAP {100 * R[nm]['AP']:.2f} in {R[nm]['seconds']:.0f} s | {time.time() - t0:.0f} s", flush=True)
    base = R["base"]
    C, keys = base.pop("C"), base.pop("keys")
    worst = max(abs(r.get("fast_minus_coco", 0.0)) for r in R.values())
    res["fast_ap_max_abs_error"] = worst
    res["arms"] = {}
    removed = {k: int(m_.sum()) for k, m_ in delete.items()}
    changed = {"rank_global": int(tpa.sum())}
    print(f"\n{'arm':22s} {'removed':>8s} {'mAP':>6s} {'d mAP':>6s} {'95% (sequences)':>16s} {'AP50':>6s} {'d AP50':>6s} {'AP75':>6s} {'d AP75':>6s}", flush=True)
    for nm in arms:
        r = R[nm]
        e = {"AP": r["AP"], "AP50": r["AP50"], "AP75": r["AP75"], "AP_by_class": r["AP_by_class"], "dets": r["dets"],
             "removed": removed.get(nm), "d_mAP_points": 100 * (r["AP"] - base["AP"]), "d_AP50_points": 100 * (r["AP50"] - base["AP50"]),
             "d_AP75_points": 100 * (r["AP75"] - base["AP75"])}
        if r.get("boot") is not None and base.get("boot") is not None:
            d = 100 * (r["boot"] - base["boot"])
            e["d_mAP_ci"], e["d_AP50_ci"], e["d_AP75_ci"] = ci(d[:, 0]), ci(d[:, 1]), ci(d[:, 2])
            if nm == "base":
                e["mAP_ci"] = ci(100 * base["boot"][:, 0])
        res["arms"][nm] = e
        print(f"{nm:22s} {removed.get(nm, changed.get(nm, 0)):8d} {100 * r['AP']:6.2f} {e['d_mAP_points']:+6.2f} {fmt_ci(e.get('d_mAP_ci')):>16s} "
              f"{100 * r['AP50']:6.2f} {e['d_AP50_points']:+6.2f} {100 * r['AP75']:6.2f} {e['d_AP75_points']:+6.2f}", flush=True)
    print(f"fast AP from COCO's matches vs pycocotools: largest difference {worst:.2e}", flush=True)

    def diff(x: str, y: str) -> Dict:
        e = {"points": 100 * (R[x]["AP"] - R[y]["AP"]), "AP50_points": 100 * (R[x]["AP50"] - R[y]["AP50"])}
        if R[x].get("boot") is not None and R[y].get("boot") is not None:
            d = 100 * (R[x]["boot"] - R[y]["boot"])
            e["ci"], e["AP50_ci"] = ci(d[:, 0]), ci(d[:, 1])
        return e

    pool_fp = res["arms"]["del_all_fp"]["d_mAP_points"]
    res["delete_class_share_of_del_all_fp"] = {nm: (res["arms"][f"del_{nm}"]["d_mAP_points"] / pool_fp if pool_fp else None)
                                               for nm in FP_CLASSES}
    res["delete_class_sum_points"] = float(sum(res["arms"][f"del_{nm}"]["d_mAP_points"] for nm in FP_CLASSES))
    print(f"\ndelete-class oracle as a share of del_all_fp ({pool_fp:+.2f}; the {len(FP_CLASSES)} classes sum to "
          f"{res['delete_class_sum_points']:+.2f}): " + "  ".join(f"{nm} {v:.2f}" for nm, v in res["delete_class_share_of_del_all_fp"].items()
                                                                  if v is not None), flush=True)
    res["rank"] = {"frame": diff("rank_frame", "base"), "sequence": diff("rank_seq", "base"), "global": diff("rank_global", "base"),
                   "sequence_minus_frame": diff("rank_seq", "rank_frame"), "cross_context_global_minus_sequence": diff("rank_global", "rank_seq")}
    print(f"unmatched detections under {TAU} (no class): del_all_below_tau {res['arms']['del_all_below_tau']['d_mAP_points']:+.2f}; "
          f"del_all_unmatched minus del_all_fp {res['arms']['del_all_unmatched']['d_mAP_points'] - pool_fp:+.2f}", flush=True)
    print("(b) rank oracles: " + "  ".join(f"{k} {v['points']:+.2f} {fmt_ci(v.get('ci'))} (AP50 {v['AP50_points']:+.2f})"
                                           for k, v in res["rank"].items()), flush=True)
    if a.limit:
        res["rank"]["smoke_global_perm_minus_global"] = 100 * (R["rank_global_perm"]["AP"] - R["rank_global"]["AP"])
        print(f"    smoke check, global by permutation minus global by +1: {res['rank']['smoke_global_perm_minus_global']:+.4f}", flush=True)
    json.dump(fl.clean(res), open(out_path, "w"), indent=1)

    # ------------------------------------------------------------------ (e) gate c: one-parameter re-ranker
    img_rate = {"running": np.zeros(len(keys)), "seqmean": np.zeros(len(keys))}
    idx = {s: {int(t): k for k, t in enumerate(P[s]["steps"])} for s in seqs}
    s_i = {s: i for i, s in enumerate(seqs)}
    for i, (s, t) in enumerate(keys):
        img_rate["running"][i] = P[s]["rate_run"][idx[s][int(t)]]
        img_rate["seqmean"][i] = rate_seq[s_i[s]]
    cache: Dict = {}
    for nm, rate in img_rate.items():
        r = reranker(C, rate, S, Wm, a.seed, cache)
        res["crs"][f"reranker_{nm}"] = r
        if "skipped" in r:
            print(f"  gate c ({nm}): skipped, {r['skipped']}", flush=True)
            continue
        print(f"  gate c ({nm} rate, k fitted on the other sequences, {r['folds']} folds, k = {r['k_per_fold']}): "
              f"mAP {r['d_mAP_points']:+.2f} {fmt_ci(r.get('d_mAP_ci'))}  AP50 {r['d_AP50_points']:+.2f} {fmt_ci(r.get('d_AP50_ci'))}", flush=True)
        print(f"      held-out sequences only, fold's k minus k = 0, mean of {r['folds']} folds: mAP {r['heldout_d_mAP_points']:+.2f} "
              f"{fmt_ci(r.get('heldout_d_mAP_ci'))}  AP50 {r['heldout_d_AP50_points']:+.2f}  (per fold: "
              + " ".join(f"{v:+.2f}" for v in r["heldout_fold_d_mAP_points"]) + f"); best single k in-sample {r['in_sample_best_k']:g}: "
              f"{r['in_sample_best_points']:+.2f} {fmt_ci(r.get('in_sample_best_ci'))}", flush=True)
        print("      in-sample curve (k: d mAP): " + "  ".join(f"{k:g}: {v:+.2f}" for k, v in r["in_sample_curve_points"].items()), flush=True)

    # ------------------------------------------------------------------ gates (bars fixed in NOVELTY_GAIN.md Part 3)
    arm = lambda k: res["arms"][k]["d_mAP_points"]                                            # noqa: E731
    cc = res["rank"]["cross_context_global_minus_sequence"]["points"]
    kill = BARS["cross_context_kill"].get(a.run if a.dataset == "onempx" else "etram")
    ten = res["tenure"]["ten3"]
    auc, auc_all = ten["matched"]["auc"], ten["overall"]["auc"]
    auc_ci = ten["matched"].get("ci")
    nb, tr = arm("newborn_fp"), arm("del_transient")
    rr = res["crs"]["reranker_running"]
    part = res["crs"]["fp_per_frame"]["partial_spearman_given_gt_per_frame"]
    bar_a = BARS["cell_A_temporal_share"] * BARS["cell_A_pool_points"]
    floor_ok = bool(floor < LOW_BAND[0] * 1.5)
    rr_ok = bool(have_band and "skipped" not in rr)
    rr_est = {k: rr.get(k) for k in ("d_mAP_points", "heldout_d_mAP_points", "in_sample_best_points")}
    G = {"smoke": bool(a.limit),
         "cell_A_temporal": {"del_transient_points": tr, "del_transient_ci": res["arms"]["del_transient"].get("d_mAP_ci"),
                             "bar_points": bar_a, "pass": bool(tr >= bar_a),
                             "scope": "the verdict covers the classified part (confidence >= 0.3) and the transient class alone",
                             "upper_bound_transient_plus_all_unmatched_below_tau": arm("del_transient_below"),
                             "upper_bound_transient_other_plus_all_below_tau": arm("del_temporal_upper"),
                             "upper_bound_reaches_bar": bool(arm("del_temporal_upper") >= bar_a),
                             "transient_plus_other_points": arm("del_transient_other"),
                             "share_of_del_all_fp": res["delete_class_share_of_del_all_fp"]["transient"],
                             "this_run_del_all_fp_points": pool_fp,
                             "this_run_del_all_unmatched_points": arm("del_all_unmatched"),
                             "unclassified_below_tau_points": arm("del_all_unmatched") - pool_fp,
                             "this_run_rank_global_points": res["rank"]["global"]["points"],
                             "half_of_this_run_rank_global_points": 0.5 * res["rank"]["global"]["points"],
                             "head_duplicate_plus_near_miss_points": arm("del_duplicate") + arm("del_near_miss"),
                             "label_bound_filtered_gt_points": arm("del_filtered_gt"),
                             "persistent_points": arm("del_persistent"), "track_cont_points": arm("del_track_cont"),
                             "note": "the motion-inconsistent class of the bar is not defined in the report and not measurable on stored "
                                     "boxes; the upper bounds delete transient (+ other) and every unmatched detection under 0.3; "
                                     "the +2.7 pool is the 1 Mpx TESPEC figure"},
         "cross_context": {"points": cc, "ci": res["rank"]["cross_context_global_minus_sequence"].get("ci"),
                           "AP50_points": res["rank"]["cross_context_global_minus_sequence"]["AP50_points"],
                           "AP50_ci": res["rank"]["cross_context_global_minus_sequence"].get("AP50_ci"), "kill_under": kill,
                           "killed": (bool(cc < kill) if kill is not None else None), "build_at": BARS["cross_context_build"],
                           "build": bool(cc >= BARS["cross_context_build"]), "evaluable": floor_ok,
                           "note": None if floor_ok else f"PROVISIONAL: stored floor {floor:.3f}, the report asks for the 0.001 re-dump; "
                                                         "detections under the floor are missing from every scope"},
         "tenure_auc_matched_score": {"auc": auc, "ci": auc_ci, "auc_overall": auc_all, "ci_overall": ten["overall"].get("ci"),
                                      "ends_temporal_reading_under": BARS["tenure_auc_end_temporal"],
                                      "temporal_reading_ended": bool(auc < BARS["tenure_auc_end_temporal"]),
                                      "note": ("the interval lies under 0.5: at matched score false positives have the LONGER tenure"
                                               if auc_ci and auc_ci[1] is not None and auc_ci[1] < 0.5 else None)},
         "newborn_bpm": {"points": nb, "ci": res["arms"]["newborn_fp"].get("d_mAP_ci"), "auc_matched_score": auc, "auc_overall": auc_all,
                         "reopen_at_points": BARS["newborn_reopen_points"], "reopen_at_auc": BARS["newborn_reopen_auc"],
                         "reopen": bool(nb >= BARS["newborn_reopen_points"] and auc >= BARS["newborn_reopen_auc"]),
                         "reopen_with_overall_auc": bool(nb >= BARS["newborn_reopen_points"] and auc_all >= BARS["newborn_reopen_auc"]),
                         "note": "the bar does not say which AUC; the verdict uses the matched-score one, the other reading is given"},
         "crs_b_partial_rho": {"rho": part, "ci": res["crs"]["fp_per_frame"].get("partial_ci"), "bar": BARS["crs_partial_rho"],
                               "evaluable": bool(have_band),
                               "pass": (bool(part >= BARS["crs_partial_rho"]) if have_band and np.isfinite(part) else None)},
         "crs_c_reranker": {"points": rr.get("d_mAP_points"), "ci": rr.get("d_mAP_ci"), "heldout_points": rr.get("heldout_d_mAP_points"),
                            "heldout_ci": rr.get("heldout_d_mAP_ci"), "in_sample_best_points": rr.get("in_sample_best_points"),
                            "in_sample_best_k": rr.get("in_sample_best_k"), "k_per_fold": rr.get("k_per_fold"),
                            "pass_at": BARS["crs_reranker_pass"], "kill_under": BARS["crs_reranker_kill"], "evaluable": rr_ok,
                            "pass": (bool(rr["d_mAP_points"] >= BARS["crs_reranker_pass"] and (rr.get("d_mAP_ci") or [None])[0] is not None
                                          and rr["d_mAP_ci"][0] > 0) if rr_ok else None),
                            "killed": (bool(rr["d_mAP_points"] < BARS["crs_reranker_kill"]) if rr_ok else None),
                            "killed_by_every_estimate": (bool(all(v is not None and v < BARS["crs_reranker_kill"] for v in rr_est.values()))
                                                         if rr_ok else None),
                            "note": "verdict on the pooled leave-sequences-out number (centred rate); held-out-fold mean and the "
                                    "optimistic in-sample best k are given next to it"}}
    res["gates"] = G
    print("\nGATES" + (" (SMOKE, not a verdict)" if a.limit else ""), flush=True)
    for k, v in G.items():
        if isinstance(v, dict):
            print(f"  {k}: " + json.dumps(fl.clean({kk: vv for kk, vv in v.items() if kk != "note"})), flush=True)
    json.dump(fl.clean(res), open(out_path, "w"), indent=1)
    print(f"wrote {out_path} | {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()

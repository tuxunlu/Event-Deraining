"""Claim check M1 (driving cameras, stored detections, CPU only): is "event tracking under camera motion fails at small
objects, low-event objects and gaps" tied to CAMERA MOTION, or a generic event-vision fact?

Run through Slurm only (cpu_job.sbatch; the script path is relative to the shared hosts/ dir):
    cd /fs/nexus-scratch/tuxunlu/git/event-based-deraining/adaptive_perception/hosts
    W=../../.claude/worktrees/event-extent-check/adaptive_perception/hosts
    sbatch --parsable -J cc_flowval --mem=32G --time=6:00:00 cpu_job.sbatch $W/claim_check.py --dataset dsecflow --tag flowval
    sbatch --parsable -J cc_dsec    --mem=32G --time=6:00:00 cpu_job.sbatch $W/claim_check.py --dataset dsec --tag full
    sbatch --parsable -J cc_1mpx    --mem=32G --time=6:00:00 cpu_job.sbatch $W/claim_check.py --dataset onempx --tag full
    smoke: add --limit N (first N sequences) and --tag smoke
Output: host_runs/measure/claim_check/<dataset>_<tag>.json (+ <dataset>_<tag>_boxes.npz, the per-box table).

EGO-MOTION PROXY (event-based global motion fit, no IMU / poses on disk for DSEC-Det test or 1 Mpx).
Per label window (50 ms), from the detector's own input: A = events of the first 20 ms, B = events of the last 20 ms
(DSEC: 10 ms cache ticks 0-1 vs 3-4; 1 Mpx: 5 ms histogram bins 0-3 vs 6-9; centres 30 ms apart), polarities summed,
sqrt(min(count, 16)), Gaussian blur 1 cell, all GT boxes of the frame filled with the frame mean (objects masked).
Overlapping blocks (DSEC 64 cells stride 32 on 320x240; 1 Mpx 96 px stride 48 on 640x360) are phase-correlated
(cv2.phaseCorrelate, Hanning window); blocks with too few events, > 60 % masked, weak peak or an implausible shift are
dropped. A 6-parameter affine flow field is fitted to the block shifts (Huber IRLS). Per frame:
    ego      median |affine flow| over the valid block centres, px (grid cells) per 50 ms  (PRIMARY proxy)
    ego_raw  median |measured block shift| (model-free), per 50 ms
Validation (--dataset dsecflow): against DSEC-Flow GT (forward, 100 ms, rectified; 18 train/val sequences) per
frame: Spearman(ego, median |GT flow|) pooled and within sequence, the block-level end-point error after mapping the
raw block centre through rectify_map.h5, the sign of the horizontal component, and the frame event density as the
naive comparator. On the test runs: the flow at each box centre against the GT box velocity (parked objects follow
the background), as a second check.

PER GT BOX (eval rows: DSEC t > 0.5 s; 1 Mpx oc.eval_mask): size = sqrt(w h) (grid px), n = events in the box in the
label's 50 ms window (DSEC: raw cache counts; 1 Mpx: sum of the 20 stored histogram bins, clipped at 10 per bin),
dens = n / area, ring_dens (box grown by half its side each way, minus the box), excess = dens - ring_dens,
contrast = (dens + 0.05) / (ring_dens + 0.05), ego of the frame, image velocity v (GT centre, +-1 label within 200 ms,
per 50 ms), vimg = |v| (object moving WITH the camera -> vimg ~ 0), vrel = |v - u_box| (u_box = fitted background
flow at the box centre; object moving LIKE the static world -> vrel ~ 0); per run: hit (same-class det conf >= 0.3,
IoU >= 0.5, greedy as hold_oracle.match_idx), best IoU to same-class dets conf >= 0.3 and >= 0.1.
Bins: size DSEC (24, 48) / 1 Mpx (32, 64) px; event tertiles of log density (pooled eval boxes); ego tertiles over
label frames with >= 1 eval box (cut points from this test set: no train/val run of the proxy); vrel / vimg (0.5, 2).

REPORT per run (per-sequence bootstrap 95 % intervals everywhere; DSEC also without zurich_city_15_a):
    miss rate by size x events x ego tercile; marginals; ego deciles;
    contrasts at fixed strata (standardised by the pooled counts of the compared cells):
        ego_T3-T1 | size, events            does ego raise misses at fixed size and event count?
        small-large | events, ego  and its change T3 vs T1 (P1 "more so under camera motion")
        lowev-highev | size, ego   and its change T3 vs T1 (P2)
        slow-fast vrel / vimg | size, ego (and | size, events, ego)
    ego -> events: mean log2 density, mean log2 contrast, share low-event (< p10 of hit boxes, per class) by tercile;
    best IoU of hits by size x ego tercile (localisation);
    logistic regression miss ~ class + z(log size) + z(log1p n) + ego tercile + (z log size, z log n) x tercile, with
    the average marginal effect of T3 vs T1; model B with continuous log ego, log vrel, log vimg.
DSEC TRACKING (per run; tracker exactly rvt_mot: per class IoU tracker, conf >= 0.3, iou 0.3, max_age 3; CLEAR events
as silence_census.clear_match): gap = maximal run of a track's labelled rows (spacing <= 60 ms) with no detection
conf >= 0.3 at IoU >= 0.3 (any class; idsw_census / stage0 definition). Every ID switch and every track loss (matched
at the previous labelled frame, unmatched now) is linked to its preceding gap (switch: the gap ending at the previous
labelled row; loss: the gap containing the loss row). Reported: share of events with a gap, gap length, low-event
share (median gap density < p10 of hit boxes of the class; raw and excess), ego tercile and size of linked gaps; the
pool of gap rows by ego tercile; HOTA ceilings of coasting interior gaps (detected on both sides) with the GT box
(stage0_gap.dt_plus, re-tracked) for all / low-event / event-rich / ego T1, T2, T3 / small / not small / event-linked
gaps, paired per-sequence deltas, and per 1000 coasted rows (T3 vs T1 ratio).

REVIEW FIXES (v2): primary hit uses UNFILTERED detections (no size floor; hit_f = old rule, hit30, hitc as
sensitivity) and a side15 subset; event bins on raw density, log2 contrast vs a ring with all GT boxes masked, and
excess density; ego terciles pooled AND within sequence; logistic models with sequence fixed effects (A_fe, C_fe,
B_fe) and a weighted AME; per-class subsets (car primary); total (| size) and direct (| size, events) ego effects;
finite-replicate shares on every CI; ego-unknown rows reported; tracking: linkage marked definitional, a coasting-
output tracker as a non-tautological check, idsw / loss RATES per row by ego tercile, gap low-event shares by size;
flow validation of four frame summaries (ego, ego_raw, ego_bot, ego_trans), stopped frames and shift-cap rejections.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections import defaultdict
from typing import Dict, List, Optional

import numpy as np

SHARED_HOSTS = "/fs/nexus-scratch/tuxunlu/git/event-based-deraining/adaptive_perception/hosts"
CODE_DIR = os.path.dirname(SHARED_HOSTS)
for p_ in (CODE_DIR, SHARED_HOSTS, os.path.dirname(os.path.abspath(__file__))):
    if p_ not in sys.path:
        sys.path.insert(0, p_)
import real  # noqa: E402,F401  (appends real/pydeps: scipy, cv2)
import cv2  # noqa: E402
from scipy import stats as sst  # noqa: E402
import first_detection_ledger as fl  # noqa: E402  (numpy-only helpers: groups, rects, clean)
import hold_oracle as ho  # noqa: E402

RUNS = "/fs/nexus-projects/DVS_Encodings/adaptive_perception/real/host_runs"
OUT_DIR = os.path.join(RUNS, "measure", "claim_check")
TAU, LOW_CONF = 0.3, 0.1
Z15 = "zurich_city_15_a"
DT_EGO_MS = 30.0
K50 = 50.0 / DT_EGO_MS
N_BOOT = 2000
V_EDGES = (0.5, 2.0)
DSEC_FLOW_ROOT = "/fs/nexus-projects/DVS_Encodings/DSEC"
EPS = 1e-12
EGO_KEYS = ("ego", "ego_raw", "ego_bot", "ego_trans")       # frame summaries of the fit; --ego-key picks the analysed one
HIT_DEFS = ("hit", "hit_f", "hit30", "hitc")                # raw IoU .5 (primary) / size-filtered IoU .5 / IoU .3 / centre


def log(m: str) -> None:
    print(m, flush=True)


# ============================================================================ ego-motion estimator
def phase_sign() -> float:
    """cv2.phaseCorrelate sign convention, checked on a known shift: returns s so that s * result = motion A -> B."""
    rng = np.random.default_rng(0)
    a = cv2.GaussianBlur(rng.random((64, 64)).astype(np.float32), (0, 0), 2.0)
    b = np.roll(a, (2, 3), axis=(0, 1))                       # content moves +3 in x, +2 in y
    (dx, dy), _ = cv2.phaseCorrelate(a, b, cv2.createHanningWindow((64, 64), cv2.CV_32F))
    s = 1.0 if dx > 0 else -1.0
    assert abs(s * dx - 3) < 0.3 and abs(s * dy - 2) < 0.3, (dx, dy)
    return s


class Ego:
    def __init__(self, H: int, W: int, block: int, stride: int, min_ev: float, min_resp: float = 0.03,
                 max_mask: float = 0.6, delta: float = 1.0) -> None:
        def starts(n):
            s = list(range(0, n - block + 1, stride))
            if s[-1] != n - block:
                s.append(n - block)
            return s
        self.blk = [(y, x) for y in starts(H) for x in starts(W)]
        self.ctr = np.array([(x + block / 2.0, y + block / 2.0) for y, x in self.blk])
        self.H, self.W, self.b = H, W, block
        self.win = cv2.createHanningWindow((block, block), cv2.CV_32F)
        self.min_ev, self.min_resp, self.max_mask, self.delta = min_ev, min_resp, max_mask, delta
        self.sign = phase_sign()
        self.sc = W / 2.0

    def design(self, P: np.ndarray) -> np.ndarray:
        return np.c_[np.ones(len(P)), (P[:, 0] - self.W / 2.0) / self.sc, (P[:, 1] - self.H / 2.0) / self.sc]

    def prep(self, X: np.ndarray, mask: np.ndarray) -> np.ndarray:
        P = np.sqrt(np.minimum(X, 16).astype(np.float32))
        P = cv2.GaussianBlur(P, (0, 0), 1.0)
        if mask.any():
            P[mask] = float(P[~mask].mean()) if (~mask).any() else 0.0
        return P

    def fit(self, A: np.ndarray, B: np.ndarray, mask: np.ndarray) -> Dict:
        """A, B (H, W) counts; mask (H, W) bool object cells. Shifts in cells per DT_EGO_MS; outputs per 50 ms."""
        PA, PB = self.prep(A, mask), self.prep(B, mask)
        um = (~mask).astype(np.int64)
        iA = _integral(A.astype(np.int64) * um)
        iB = _integral(B.astype(np.int64) * um)
        iM = _integral(mask.astype(np.int64))
        b, D, w, C = self.b, [], [], []
        n_cand = n_cap = 0
        for (y, x), c in zip(self.blk, self.ctr):
            nA = _isum(iA, y, y + b, x, x + b); nB = _isum(iB, y, y + b, x, x + b)
            if _isum(iM, y, y + b, x, x + b) > self.max_mask * b * b or min(nA, nB) < self.min_ev:
                continue
            n_cand += 1
            (dx, dy), r = cv2.phaseCorrelate(np.ascontiguousarray(PA[y:y + b, x:x + b]),
                                             np.ascontiguousarray(PB[y:y + b, x:x + b]), self.win)
            dx, dy = self.sign * dx, self.sign * dy
            if r >= self.min_resp and (abs(dx) > 0.4 * b or abs(dy) > 0.4 * b):
                n_cap += 1                                     # confident peak beyond the shift cap (fast motion)
            if r < self.min_resp or abs(dx) > 0.4 * b or abs(dy) > 0.4 * b:
                continue
            D.append((dx, dy)); w.append(r); C.append(c)
        out = {"n_blocks": len(D), "n_cand": n_cand, "n_cap": n_cap, "ego": np.nan, "ego_raw": np.nan, "ego_bot": np.nan,
               "ego_trans": np.nan, "resid": np.nan, "coef": np.full((3, 2), np.nan),
               "ctr": np.zeros((0, 2)), "meas": np.zeros((0, 2)), "model": np.zeros((0, 2))}
        if len(D) < 3:
            return out
        D, w, C = np.asarray(D), np.asarray(w), np.asarray(C)
        X = self.design(C)
        if len(D) < 6:
            X = X[:, :1]                                       # translation only
        coef, r = irls(X, D, w, self.delta)
        full = np.zeros((3, 2)); full[:X.shape[1]] = coef
        M = self.design(C) @ full
        bot = C[:, 1] > self.H / 2.0                           # lower half (road / near ground)
        out.update({"ego_bot": float(np.median(np.linalg.norm(M[bot], axis=1)) * K50) if bot.sum() >= 2 else np.nan,
                    "ego_trans": float(np.linalg.norm(full[0]) * K50)})
        out.update({"ego": float(np.median(np.linalg.norm(M, axis=1)) * K50),
                    "ego_raw": float(np.median(np.linalg.norm(D, axis=1)) * K50),
                    "resid": float(np.median(r) * K50), "coef": full * K50, "ctr": C, "meas": D * K50, "model": M * K50})
        return out

    def flow_at(self, coef: np.ndarray, P: np.ndarray) -> np.ndarray:
        return self.design(P) @ coef


def _integral(a: np.ndarray) -> np.ndarray:
    ii = np.zeros((a.shape[0] + 1, a.shape[1] + 1), np.int64)
    ii[1:, 1:] = a.cumsum(0).cumsum(1)
    return ii


def _isum(ii, y0, y1, x0, x1):
    return ii[y1, x1] - ii[y0, x1] - ii[y1, x0] + ii[y0, x0]


def irls(X: np.ndarray, D: np.ndarray, w0: np.ndarray, delta: float, iters: int = 8):
    k = X.shape[1]
    R = np.eye(k) * 1e-3 * w0.sum(); R[0, 0] = 0.0
    w = w0.copy()
    for _ in range(iters):
        Xw = X * w[:, None]
        coef = np.linalg.solve(X.T @ Xw + R, Xw.T @ D)
        r = np.linalg.norm(D - X @ coef, axis=1)
        w = w0 * np.minimum(1.0, delta / np.maximum(r, 1e-9))
    return coef, r


# ============================================================================ datasets
class Dsec:
    name = "dsec"
    H, W = 240, 320
    size_edges = (24.0, 48.0)
    classes = {"car": 0, "ped": 1}
    runs_default = ["rvt_lstm_reinit_s0", "rvt_lstm_s0"]
    ia, ib = [0, 1], [3, 4]

    def __init__(self, runs: List[str], split: str = "test") -> None:
        import rvt_mot as rm                                # puts real/ and pydeps on the path
        import rvt_eval as re_                              # RVT_DATA unset -> rvt_dsec
        from real import dsecdet_labels as dl
        self.rm, self.re, self.dl = rm, re_, dl
        self.Z = {r: np.load(os.path.join(RUNS, r, f"dets_{split}.npz"), allow_pickle=False) for r in runs}
        self.runs = runs
        self.ego = Ego(self.H, self.W, 64, 32, min_ev=60)

    def seqs(self) -> List[str]:
        return sorted(k[:-4] for k in self.Z[self.runs[0]].files if k.endswith("__gt"))

    def load(self, s: str) -> Dict:
        ga = self.Z[self.runs[0]][s + "__gt"]
        for r in self.runs[1:]:
            assert len(self.Z[r][s + "__gt"]) == len(ga), (r, s)
        dts = {}
        for r in self.runs:
            dt = self.Z[r][s + "__dt"]
            dt = dt[np.argsort(dt["t"], kind="stable")]
            dts[r] = (dt, self.re.prophesee_filter(dt), dt[dt["t"] > self.re.SKIP_US])   # raw, size-filtered, unfiltered
        win = np.rint(ga["t"].astype(np.float64) / 50_000).astype(np.int64)
        return {"ga": ga, "m": ga["t"] > self.re.SKIP_US, "win": win, "dts": dts, "need": np.ones(len(ga), bool)}

    def windows(self, s: str, wins: np.ndarray):
        cnt, _ = self.dl.load_counts(s)
        T = cnt.shape[0]
        for k in wins:
            k = int(k)
            if k < 1 or 5 * k > T:
                continue
            yield k, np.asarray(cnt[5 * k - 5:5 * k]).sum(1, dtype=np.uint16)        # (5, H, W)


class OneMpx:
    name = "onempx"
    H, W = 360, 640
    size_edges = (32.0, 64.0)
    classes = {"ped": 0, "twowheeler": 1, "car": 2}
    runs_default = ["onempx_rvtb", "onempx_tespec"]
    ia, ib = [0, 1, 2, 3], [6, 7, 8, 9]

    def __init__(self, runs: List[str], split: str = "test") -> None:
        import onempx_ceiling as oc                        # sets RVT_DATA=rvt_gen4 before rvt_eval
        import rvt_eval as re_
        import rvt_gen4 as g4
        self.oc, self.re, self.g4, self.split = oc, re_, g4, split
        assert (g4.H, g4.W) == (self.H, self.W)
        self.Z = {r: np.load(os.path.join(RUNS, r, f"dets_{split}.npz"), allow_pickle=False) for r in runs}
        self.runs = runs
        self.ego = Ego(self.H, self.W, 96, 48, min_ev=120)

    def seqs(self) -> List[str]:
        return sorted(k[:-4] for k in self.Z[self.runs[0]].files if k.endswith("__gt"))

    def load(self, s: str) -> Dict:
        ga = self.Z[self.runs[0]][s + "__gt"]
        for r in self.runs[1:]:
            g2 = self.Z[r][s + "__gt"]
            assert len(g2) == len(ga) and np.array_equal(g2["t"], ga["t"]), (r, s)
        lab, ridx = self.g4.load_labels(self.split, s)
        assert len(lab) == len(ga) and np.array_equal(lab["t"], ga["t"]) and np.array_equal(lab["track_id"], ga["track_id"]), s
        dts = {}
        for r in self.runs:
            dt = self.Z[r][s + "__dt"]
            dt = dt[np.argsort(dt["t"], kind="stable")]
            dts[r] = (dt, self.oc.cap100(self.re.prophesee_filter(dt)), self.oc.cap100(dt[dt["t"] > self.re.SKIP_US]))
        m = self.oc.eval_mask(ga)
        return {"ga": ga, "m": m, "win": ridx.astype(np.int64), "dts": dts, "need": m}

    def windows(self, s: str, wins: np.ndarray):
        import h5py
        import hdf5plugin  # noqa: F401
        wins = np.asarray(sorted(set(int(w) for w in wins)), np.int64)
        BL = 16
        with h5py.File(self.g4.repr_file(self.split, s), "r") as f:
            d = f["data"]
            N = int(d.shape[0])
            assert d.shape[1:] == (20, self.H, self.W), d.shape
            wins = wins[(wins >= 0) & (wins < N)]
            i = 0
            while i < len(wins):
                a = int(wins[i]); j = i
                while j + 1 < len(wins) and wins[j + 1] < a + BL:
                    j += 1
                b = int(wins[j]) + 1
                X = d[a:b]
                for w in wins[i:j + 1]:
                    x = X[int(w) - a].reshape(2, 10, self.H, self.W)
                    yield int(w), x.sum(0, dtype=np.uint16)                       # (10, H, W) 5 ms bins
                i = j + 1


# ============================================================================ per-box features
def velocities(ga: np.ndarray, win: np.ndarray, max_gap: int = 4) -> np.ndarray:
    """(n, 2) GT box-centre velocity in grid px per 50 ms window: neighbouring labels of the same track within
    max_gap windows (central difference when both exist)."""
    c = np.stack([ga["x"] + ga["w"] / 2.0, ga["y"] + ga["h"] / 2.0], 1).astype(np.float64)
    v = np.full((len(ga), 2), np.nan)
    o = np.lexsort((win, ga["track_id"]))
    for a, b in fl.groups(ga["track_id"][o]):
        idx = o[a:b]
        if len(idx) < 2:
            continue
        wv = win[idx]
        dw = np.diff(wv)
        okd = (dw >= 1) & (dw <= max_gap)
        prev_ok = np.r_[False, okd]; next_ok = np.r_[okd, False]
        j = np.arange(len(idx))
        lo = np.where(prev_ok, j - 1, j); hi = np.where(next_ok, j + 1, j)
        good = hi > lo
        dd = (wv[hi] - wv[lo]).astype(np.float64)
        vv = (c[idx[hi]] - c[idx[lo]]) / np.maximum(dd, 1)[:, None]
        v[idx[good]] = vv[good]
    return v


def frame_pass(ds, s: str, L: Dict) -> Dict:
    """Per row: n, area, ring density, flow at the box centre; per frame: ego fit summary."""
    ga, win, need = L["ga"], L["win"], L["need"]
    n = len(ga)
    H, W = ds.H, ds.W
    R = {k: np.full(n, np.nan) for k in ("nbox", "area", "ring", "ring_raw", "ux", "uy", "fdens")}
    o = np.argsort(win, kind="stable")
    at = {int(win[o[p]]): o[p:q] for p, q in fl.groups(win[o])}
    wins = np.unique(win[need])
    F = defaultdict(list)
    B = np.stack([ga["x"], ga["y"], ga["x"] + ga["w"], ga["y"] + ga["h"]], 1).astype(np.float64)
    hw, hh = (B[:, 2] - B[:, 0]) / 2.0, (B[:, 3] - B[:, 1]) / 2.0
    G = np.stack([B[:, 0] - hw, B[:, 1] - hh, B[:, 2] + hw, B[:, 3] + hh], 1)
    y0, y1, x0, x1, _ = fl.rects(B, H, W)
    Y0, Y1, X0, X1, _ = fl.rects(G, H, W)
    for w, sub in ds.windows(s, wins):
        rows = at[w]
        full = sub.sum(0, dtype=np.int64)
        A = sub[ds.ia].sum(0, dtype=np.int64); Bc = sub[ds.ib].sum(0, dtype=np.int64)
        mask = np.zeros((H, W), bool)
        for r in rows:
            mask[y0[r]:y1[r], x0[r]:x1[r]] = True
        e = ds.ego.fit(A, Bc, mask)
        ii = _integral(full)
        nb = _isum(ii, y0[rows], y1[rows], x0[rows], x1[rows]).astype(np.float64)
        ar = ((y1[rows] - y0[rows]) * (x1[rows] - x0[rows])).astype(np.float64)
        ng = _isum(ii, Y0[rows], Y1[rows], X0[rows], X1[rows]).astype(np.float64)
        ag = ((Y1[rows] - Y0[rows]) * (X1[rows] - X0[rows])).astype(np.float64)
        R["nbox"][rows] = nb; R["area"][rows] = ar
        R["ring_raw"][rows] = np.where(ag > ar, (ng - nb) / np.maximum(ag - ar, 1), np.nan)
        # ring with every GT box of the frame (this one included) masked out: background only
        iiU = _integral(full * (~mask)); iiA = _integral((~mask).astype(np.int64))
        ngU = _isum(iiU, Y0[rows], Y1[rows], X0[rows], X1[rows]).astype(np.float64)
        agU = _isum(iiA, Y0[rows], Y1[rows], X0[rows], X1[rows]).astype(np.float64)
        R["ring"][rows] = np.where(agU >= 4, ngU / np.maximum(agU, 1), R["ring_raw"][rows])
        fd = float(full.mean())
        R["fdens"][rows] = fd
        if np.isfinite(e["ego"]):
            ctr = np.stack([(B[rows, 0] + B[rows, 2]) / 2, (B[rows, 1] + B[rows, 3]) / 2], 1)
            u = ds.ego.flow_at(e["coef"], ctr)
            R["ux"][rows] = u[:, 0]; R["uy"][rows] = u[:, 1]
        F["win"].append(w)
        for k_ in EGO_KEYS + ("n_blocks", "n_cand", "n_cap", "resid"):
            F[k_].append(e[k_])
        F["fdens"].append(fd)
        F["coef"].append(e["coef"].ravel())
    Fa = {k: np.asarray(v) for k, v in F.items()}
    for k_ in EGO_KEYS:
        ego_of = dict(zip(Fa.get("win", np.zeros(0)).tolist(), Fa.get(k_, np.zeros(0)).tolist()))
        R[k_] = np.array([ego_of.get(int(w), np.nan) for w in win])
    return {"rows": R, "frames": Fa}


def det_features(ga: np.ndarray, m: np.ndarray, dt: np.ndarray, dtf: np.ndarray, dtr: np.ndarray) -> Dict:
    """Eval rows. PRIMARY hit: same class, conf >= TAU, IoU >= .5, greedy (hold_oracle.match_idx) against the
    UNFILTERED detections dtr (no minimum-size filter: a correct detection slightly below the GT size floor must not
    turn a near-floor GT box into a miss). Sensitivity: hit_f (the size-filtered detections dtf, the earlier rule),
    hit30 (best same-class IoU >= .3, conf >= TAU), hitc (same-class conf >= TAU detection whose centre lies within
    0.5 sqrt(GT area) of the GT centre and whose sqrt-area ratio is in [0.5, 2]: size-normalised localisation).
    biou / biou_lo: best same-class IoU at conf >= TAU / >= LOW_CONF on dtr.
    det03 (any class, conf >= TAU, IoU >= .3, raw detections; all rows: the idsw_census / stage0 gap rule)."""
    n = len(ga)
    hit = np.zeros(n, bool); hit_f = np.zeros(n, bool); hitc = np.zeros(n, bool)
    ge = np.nonzero(m)[0]
    hit[ge] = ho.match_idx(ga[ge], dtr, TAU) >= 0
    hit_f[ge] = ho.match_idx(ga[ge], dtf, TAU) >= 0
    biou = np.full(n, np.nan); biou_lo = np.full(n, np.nan); det03 = np.zeros(n, bool)
    gb = ho.xyxy(ga)
    gc = np.stack([ga["x"] + ga["w"] / 2.0, ga["y"] + ga["h"] / 2.0], 1).astype(np.float64)
    gs = np.sqrt(ga["w"].astype(np.float64) * ga["h"])
    ut = np.unique(ga["t"])
    o = np.argsort(ga["t"], kind="stable")
    rows_at = {int(ga["t"][o[p]]): o[p:q] for p, q in fl.groups(ga["t"][o])}
    for src, which in ((dtr, "f"), (dt, "raw")):
        st, en = np.searchsorted(src["t"], ut, "left"), np.searchsorted(src["t"], ut, "right")
        for t, a, b in zip(ut, st, en):
            gi = rows_at[int(t)]
            d = src[a:b]
            if which == "f":
                if len(d) == 0:
                    biou[gi] = 0.0; biou_lo[gi] = 0.0
                    continue
                iou = ho.box_iou(gb[gi], ho.xyxy(d))
                same = ga["class_id"][gi][:, None] == d["class_id"][None, :]
                c = d["class_confidence"][None, :]
                biou[gi] = np.where(same & (c >= TAU), iou, 0).max(1)
                biou_lo[gi] = np.where(same & (c >= LOW_CONF), iou, 0).max(1)
                dc = np.stack([d["x"] + d["w"] / 2.0, d["y"] + d["h"] / 2.0], 1).astype(np.float64)
                ds_ = np.sqrt(np.maximum(d["w"].astype(np.float64) * d["h"], 1e-9))
                dist = np.linalg.norm(gc[gi][:, None, :] - dc[None], axis=2)
                ratio = ds_[None, :] / np.maximum(gs[gi][:, None], 1e-9)
                hitc[gi] = (same & (c >= TAU) & (dist <= 0.5 * gs[gi][:, None]) & (ratio >= 0.5) & (ratio <= 2.0)).any(1)
            else:
                d = d[d["class_confidence"] >= TAU]
                if len(d):
                    det03[gi] = ho.box_iou(gb[gi], ho.xyxy(d)).max(1) >= 0.3
    biou[~m] = np.nan; biou_lo[~m] = np.nan
    hit30 = np.where(m, np.nan_to_num(biou) >= 0.3, False)
    hitc &= m
    return {"hit": hit, "hit_f": hit_f, "hit30": hit30, "hitc": hitc, "biou": biou, "biou_lo": biou_lo, "det03": det03}


# ============================================================================ statistics
def mult(rng, n_seq: int, nb: int = N_BOOT) -> np.ndarray:
    return rng.multinomial(n_seq, np.full(n_seq, 1.0 / n_seq), size=nb).astype(np.float64)


def ci(v) -> List[float]:
    v = np.asarray(v, np.float64)
    v = v[np.isfinite(v)]
    if len(v) < 10:
        return [float("nan")] * 2
    return [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]


def tensor(seq: np.ndarray, n_seq: int, idx: List[np.ndarray], dims: List[int], val: np.ndarray) -> np.ndarray:
    out = np.zeros([n_seq] + dims)
    np.add.at(out, (seq,) + tuple(idx), val)
    return out


def boot_apply(Nt, Dt, Cm, fn):
    """Point value and CI of fn(N, D) with N, D (k, ...) summed over sequences; Cm (nb, n_seq) multinomial counts."""
    sh = Nt.shape[1:]
    v = fn(Nt.sum(0)[None], Dt.sum(0)[None])[0]
    Nb = (Cm @ Nt.reshape(len(Nt), -1)).reshape((-1,) + sh)
    Db = (Cm @ Dt.reshape(len(Dt), -1)).reshape((-1,) + sh)
    bv = fn(Nb, Db)
    return v, bv


def rate(N, D):
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(D > 0, N / np.maximum(D, EPS), np.nan)


def std_diff(N, D, axis: int, a: int, b: int):
    """Level a minus level b along `axis` (axis counted without the boot axis), standardised over the other axes with
    weights D_a + D_b on cells where both are populated."""
    N = np.moveaxis(N, axis + 1, -1); D = np.moveaxis(D, axis + 1, -1)
    Na, Nb_, Da, Db_ = N[..., a], N[..., b], D[..., a], D[..., b]
    ok = (Da > 0) & (Db_ > 0)
    wgt = np.where(ok, Da + Db_, 0.0)
    d = np.where(ok, Na / np.maximum(Da, EPS) - Nb_ / np.maximum(Db_, EPS), 0.0)
    ax = tuple(range(1, wgt.ndim))
    with np.errstate(invalid="ignore", divide="ignore"):
        return (wgt * d).sum(ax) / wgt.sum(ax)


def did(N, D, xax: int, xa: int, xb: int, tax: int, ta: int, tb: int):
    """(x_a - x_b at t_a) - (x_a - x_b at t_b), standardised over the other axes; weight = all four cells' counts,
    cells where all four are populated."""
    N = np.moveaxis(N, (xax + 1, tax + 1), (-2, -1)); D = np.moveaxis(D, (xax + 1, tax + 1), (-2, -1))
    r = lambda i, j: N[..., i, j] / np.maximum(D[..., i, j], EPS)  # noqa: E731
    ok = (D[..., xa, ta] > 0) & (D[..., xb, ta] > 0) & (D[..., xa, tb] > 0) & (D[..., xb, tb] > 0)
    wgt = np.where(ok, D[..., xa, ta] + D[..., xb, ta] + D[..., xa, tb] + D[..., xb, tb], 0.0)
    d = np.where(ok, (r(xa, ta) - r(xb, ta)) - (r(xa, tb) - r(xb, tb)), 0.0)
    ax = tuple(range(1, wgt.ndim))
    with np.errstate(invalid="ignore", divide="ignore"):
        return (wgt * d).sum(ax) / wgt.sum(ax)


def cond_diff(N, D, xax: int, xa: int, xb: int, tax: int, t: int):
    """x_a - x_b within level t of axis tax, standardised over the remaining axes."""
    N = np.take(N, t, axis=tax + 1); D = np.take(D, t, axis=tax + 1)
    xax2 = xax if xax < tax else xax - 1
    return std_diff(N, D, xax2, xa, xb)


def fin_share(bv) -> float:
    bv = np.asarray(bv, np.float64)
    return float(np.isfinite(bv).mean()) if bv.size else float("nan")


def pack(v, bv) -> Dict:
    """Point value, percentile CI and the share of finite bootstrap replicates ('finite'; a CI with finite < 0.95 is
    computed on a selected subset of resamples and is flagged 'ci_unreliable')."""
    v = np.asarray(v, np.float64)
    bv = np.asarray(bv, np.float64)
    if v.ndim == 0:
        f = fin_share(bv)
        return {"value": float(v), "ci": ci(bv), "finite": f, "ci_unreliable": bool(f < 0.95)}
    bv2 = bv.reshape(len(bv), -1)
    f = [fin_share(bv2[:, i]) for i in range(v.size)]
    return {"value": [float(x) for x in v.ravel()], "ci": [ci(bv2[:, i]) for i in range(v.size)], "finite": f,
            "ci_unreliable": [bool(x < 0.95) for x in f]}


def grid(v, bv) -> Dict:
    bv = np.asarray(bv, np.float64)
    with np.errstate(invalid="ignore"):
        fs = np.isfinite(bv).mean(0)
    return {"value": np.asarray(v).tolist(), "ci_lo": np.nanpercentile(bv, 2.5, 0).tolist(),
            "ci_hi": np.nanpercentile(bv, 97.5, 0).tolist(), "finite": fs.tolist()}


def logit_fit_fe(X: np.ndarray, g: np.ndarray, G: int, y: np.ndarray, w: np.ndarray, beta0: Optional[np.ndarray] = None,
                 iters: int = 40, ridge_fe: float = 1e-3):
    """Logistic regression with one intercept per group g (sequence fixed effects; X has NO constant column).
    Newton steps with the sparse FE block assembled by bincount: O(n k^2). Returns (beta (k), alpha (G))."""
    k = X.shape[1]
    th = np.zeros(k + G) if beta0 is None else beta0.copy()
    Rr = np.r_[np.full(k, 1e-6), np.full(G, ridge_fe)]
    for _ in range(iters):
        eta = X @ th[:k] + th[k:][g]
        p = 1.0 / (1.0 + np.exp(-np.clip(eta, -30, 30)))
        r = w * (y - p); s = w * p * (1 - p)
        grad = np.r_[X.T @ r, np.bincount(g, r, G)] - Rr * th
        H = np.zeros((k + G, k + G))
        H[:k, :k] = (X * s[:, None]).T @ X
        Hda = np.stack([np.bincount(g, s * X[:, j], G) for j in range(k)], 0)
        H[:k, k:] = Hda; H[k:, :k] = Hda.T
        H[k:, k:] = np.diag(np.bincount(g, s, G))
        H += np.diag(Rr)
        st = np.linalg.solve(H, grad)
        th += st
        if np.abs(st).max() < 1e-7:
            break
    return th


def logit_fit(X: np.ndarray, y: np.ndarray, w: np.ndarray, beta0: Optional[np.ndarray] = None, iters: int = 30):
    k = X.shape[1]
    beta = np.zeros(k) if beta0 is None else beta0.copy()
    R = 1e-6 * np.eye(k)
    for _ in range(iters):
        p = 1.0 / (1.0 + np.exp(-np.clip(X @ beta, -30, 30)))
        g = X.T @ (w * (y - p)) - R @ beta
        Hm = (X * (w * p * (1 - p))[:, None]).T @ X + R
        st = np.linalg.solve(Hm, g)
        beta += st
        if np.abs(st).max() < 1e-7:
            break
    return beta


# ============================================================================ per-run analysis
EV_MEASURES = ("dens", "contrast", "excess")   # raw density / log2 object-to-background contrast / density - background


def ev_block(seq, n_seq, sb, eb, et, miss, Cm, cells: bool = False) -> Dict:
    """Miss tensor size x events x ego tercile (rows with both known) and its standardised contrasts.
    Axes without the boot axis: 0 size, 1 events, 2 ego."""
    k = (et >= 0) & (eb >= 0)
    one = np.ones(int(k.sum()))
    Nt = tensor(seq[k], n_seq, [sb[k], eb[k], et[k]], [3, 3, 3], miss[k])
    Dt = tensor(seq[k], n_seq, [sb[k], eb[k], et[k]], [3, 3, 3], one)
    res: Dict = {"n": int(k.sum())}
    if cells:
        v, bv = boot_apply(Nt, Dt, Cm, rate)
        res["cells"] = {f"s{i}|e{j}|t{t}": {"n": int(Dt.sum(0)[i, j, t]), "miss": float(v[i, j, t]), "ci": ci(bv[:, i, j, t]),
                                             "finite": fin_share(bv[:, i, j, t])}
                        for i in range(3) for j in range(3) for t in range(3)}
    for nm, ax in (("by_size", (2, 3)), ("by_events", (1, 3)), ("by_ego", (1, 2))):
        v, bv = boot_apply(Nt, Dt, Cm, lambda N, D, ax=ax: rate(N.sum(ax), D.sum(ax)))
        res[nm] = {**pack(v, bv), "n": [int(x) for x in Dt.sum(0).sum(tuple(a - 1 for a in ax))]}
    res["size_x_ego"] = grid(*boot_apply(Nt, Dt, Cm, lambda N, D: rate(N.sum(2), D.sum(2))))
    res["events_x_ego"] = grid(*boot_apply(Nt, Dt, Cm, lambda N, D: rate(N.sum(1), D.sum(1))))
    C = {}
    C["ego_T3_minus_T1|size,events"] = boot_apply(Nt, Dt, Cm, lambda N, D: std_diff(N, D, 2, 2, 0))       # direct effect
    C["ego_T2_minus_T1|size,events"] = boot_apply(Nt, Dt, Cm, lambda N, D: std_diff(N, D, 2, 1, 0))
    C["ego_T3_minus_T1|size"] = boot_apply(Nt, Dt, Cm, lambda N, D: std_diff(N.sum(2), D.sum(2), 1, 2, 0))  # total effect
    C["small_minus_large|events,ego"] = boot_apply(Nt, Dt, Cm, lambda N, D: std_diff(N, D, 0, 0, 2))
    for t in range(3):
        C[f"small_minus_large|events@T{t + 1}"] = boot_apply(Nt, Dt, Cm, lambda N, D, t=t: cond_diff(N, D, 0, 0, 2, 2, t))
        C[f"lowev_minus_highev|size@T{t + 1}"] = boot_apply(Nt, Dt, Cm, lambda N, D, t=t: cond_diff(N, D, 1, 0, 2, 2, t))
    C["small_minus_large_DiD_T3_vs_T1|events"] = boot_apply(Nt, Dt, Cm, lambda N, D: did(N, D, 0, 0, 2, 2, 2, 0))
    C["lowev_minus_highev|size,ego"] = boot_apply(Nt, Dt, Cm, lambda N, D: std_diff(N, D, 1, 0, 2))
    C["lowev_minus_highev_DiD_T3_vs_T1|size"] = boot_apply(Nt, Dt, Cm, lambda N, D: did(N, D, 1, 0, 2, 2, 2, 0))
    res["contrasts"] = {kname: pack(*vv) for kname, vv in C.items()}
    return res


def analyse_run(F: Dict, run: str, sel: np.ndarray, n_seq: int, cuts: Dict, size_edges, rng, nboot_lr: int,
                nboot_fe: int, light: bool = False) -> Dict:
    """F: per-box arrays (eval rows, all sequences); sel: boxes in this subset; F['seq_sub'] maps to 0..n_seq-1.
    Blocks: event measure (dens / contrast / excess) x ego terciles (pooled cut points / within-sequence cut points)."""
    seq = F["seq_sub"][sel]
    cls, size, nbox, dens = F["cls"][sel], F["size"][sel], F["nbox"][sel], F["dens"][sel]
    sb = np.digitize(size, size_edges)
    ego = F["ego"][sel]
    et = np.where(np.isfinite(ego), np.digitize(ego, cuts["ego_t"]), -1)
    ed = np.where(np.isfinite(ego), np.digitize(ego, cuts["ego_dec"]), -1)
    etw = F["et_w"][sel]
    EB = {}
    for em in EV_MEASURES:
        x = F[em][sel]
        xv = np.log(x + 1e-3) if em == "dens" else x
        EB[em] = np.where(np.isfinite(xv), np.digitize(xv, cuts[f"ev_{em}"]), -1)
    Cm = mult(rng, n_seq)
    miss = {hd: (~F[f"{hd}|{run}"][sel]).astype(np.float64) for hd in HIT_DEFS}
    m0 = miss["hit"]
    one = np.ones(len(seq))
    res: Dict = {"n_boxes": int(len(seq)), "n_ego_known": int((et >= 0).sum())}
    v, bv = boot_apply(tensor(seq, n_seq, [], [], m0)[:, None], tensor(seq, n_seq, [], [], one)[:, None], Cm,
                       lambda N, D: rate(N, D)[:, 0])
    res["miss_overall"] = pack(v, bv)
    ku = et < 0
    res["ego_unknown"] = {"n": int(ku.sum()), "miss": float(m0[ku].mean()) if ku.any() else None,
                          "miss_ego_known": float(m0[~ku].mean()) if (~ku).any() else None}
    res["blocks"] = {}
    for em in EV_MEASURES:
        for ek, etv in (("pooled", et), ("within", etw)):
            res["blocks"][f"{em}|{ek}"] = ev_block(seq, n_seq, sb, EB[em], etv, m0, Cm,
                                                   cells=(em, ek) in (("dens", "pooled"), ("contrast", "within")))
    keep = ("small_minus_large|events,ego", "small_minus_large_DiD_T3_vs_T1|events", "lowev_minus_highev|size,ego",
            "ego_T3_minus_T1|size,events", "ego_T3_minus_T1|size")
    res["hit_defs"] = {}
    for hd in HIT_DEFS[1:]:
        b = ev_block(seq, n_seq, sb, EB["dens"], et, miss[hd], Cm)
        res["hit_defs"][hd] = {"miss_overall": float(miss[hd].mean()), "by_size": b["by_size"],
                               "contrasts": {kk: b["contrasts"][kk] for kk in keep}}
    if light:
        return res
    kd = ed >= 0
    res["by_ego_decile"] = pack(*boot_apply(tensor(seq[kd], n_seq, [ed[kd]], [10], m0[kd]),
                                            tensor(seq[kd], n_seq, [ed[kd]], [10], one[kd]), Cm, rate))
    # relative / image speed (axes: 0 size, 1 events (dens), 2 ego (pooled), 3 speed bin)
    vr, vi = F["vrel"][sel], F["vimg"][sel]
    eb = EB["dens"]
    Cs = {}
    for vn, vv_ in (("vrel", vr), ("vimg", vi)):
        vb = np.where(np.isfinite(vv_), np.digitize(vv_, V_EDGES), -1)
        kk = (et >= 0) & (vb >= 0) & (eb >= 0)
        N4 = tensor(seq[kk], n_seq, [sb[kk], eb[kk], et[kk], vb[kk]], [3, 3, 3, 3], m0[kk])
        D4 = tensor(seq[kk], n_seq, [sb[kk], eb[kk], et[kk], vb[kk]], [3, 3, 3, 3], one[kk])
        v, bv = boot_apply(N4, D4, Cm, lambda N, D: rate(N.sum((1, 2, 3)), D.sum((1, 2, 3))))
        res[f"by_{vn}"] = {**pack(v, bv), "n": [int(x) for x in D4.sum((0, 1, 2, 3))], "edges": list(V_EDGES)}
        res[f"ego_x_{vn}"] = grid(*boot_apply(N4, D4, Cm, lambda N, D: rate(N.sum((1, 2)), D.sum((1, 2)))))
        Cs[f"{vn}_slow_minus_fast|size,events,ego"] = boot_apply(N4, D4, Cm, lambda N, D: std_diff(N, D, 3, 0, 2))
        Cs[f"{vn}_slow_minus_fast|size,ego"] = boot_apply(N4, D4, Cm, lambda N, D: std_diff(N.sum(2), D.sum(2), 2, 0, 2))
        Ne = tensor(seq[kk], n_seq, [sb[kk], vb[kk]], [3, 3], (eb[kk] == 0).astype(np.float64))
        De = tensor(seq[kk], n_seq, [sb[kk], vb[kk]], [3, 3], one[kk])
        Cs[f"{vn}_slow_minus_fast_lowev_share|size"] = boot_apply(Ne, De, Cm, lambda N, D: std_diff(N, D, 1, 0, 2))
    res["speed_contrasts"] = {kname: pack(*vv) for kname, vv in Cs.items()}
    # ego -> events (box level, no detector), standardised by size bin; pooled and within-sequence terciles
    low = {}
    for nm, arr, key in (("dens", dens, "p10_hit"), ("contrast", F["contrast"][sel], "p10_hit_contrast"),
                         ("excess", F["excess"][sel], "p10_hit_excess")):
        lo = np.full(len(seq), np.nan)
        for c_, thr in cuts[key][run].items():
            mc = cls == int(c_)
            lo[mc] = np.where(np.isfinite(arr[mc]), (arr[mc] < thr).astype(np.float64), np.nan)
        low[nm] = lo
    EV = {}
    for ek, etv in (("pooled", et), ("within", etw)):
        for nm, val in (("low_event_share_dens", low["dens"]), ("low_event_share_contrast", low["contrast"]),
                        ("low_event_share_excess", low["excess"]), ("mean_log2_density", np.log2(dens + 1e-3)),
                        ("mean_log2_contrast", F["contrast"][sel]), ("small_share", (sb == 0).astype(np.float64))):
            kk = (etv >= 0) & np.isfinite(val)
            Nn = tensor(seq[kk], n_seq, [etv[kk]], [3], val[kk]); Dd = tensor(seq[kk], n_seq, [etv[kk]], [3], one[kk])
            EV[f"{nm}|{ek}"] = pack(*boot_apply(Nn, Dd, Cm, rate))
            Ns = tensor(seq[kk], n_seq, [sb[kk], etv[kk]], [3, 3], val[kk]); Ds = tensor(seq[kk], n_seq, [sb[kk], etv[kk]], [3, 3], one[kk])
            EV[f"{nm}_T3_minus_T1|size|{ek}"] = pack(*boot_apply(Ns, Ds, Cm, lambda N, D: std_diff(N, D, 1, 2, 0)))
    res["ego_to_events"] = EV
    res["low_event_p10_threshold"] = {k_: cuts[k_][run] for k_ in ("p10_hit", "p10_hit_contrast", "p10_hit_excess")}
    # localisation: mean best IoU (unfiltered detections) of hits by size x ego tercile
    bi = F[f"biou|{run}"][sel]
    kk = (et >= 0) & (m0 == 0) & np.isfinite(bi)
    Nn = tensor(seq[kk], n_seq, [sb[kk], et[kk]], [3, 3], bi[kk]); Dd = tensor(seq[kk], n_seq, [sb[kk], et[kk]], [3, 3], one[kk])
    res["hit_iou_size_x_ego"] = grid(*boot_apply(Nn, Dd, Cm, rate))
    res["hit_iou_small_minus_large|ego"] = pack(*boot_apply(Nn, Dd, Cm, lambda N, D: std_diff(N, D, 0, 0, 2)))
    res["hit_iou_T3_minus_T1|size"] = pack(*boot_apply(Nn, Dd, Cm, lambda N, D: std_diff(N, D, 1, 2, 0)))
    bil = F[f"biou_lo|{run}"][sel]
    kk = (et >= 0) & np.isfinite(bil)
    res["share_any_det_iou05_conf01_by_ego"] = pack(*boot_apply(
        tensor(seq[kk], n_seq, [et[kk]], [3], (bil[kk] >= 0.5).astype(np.float64)), tensor(seq[kk], n_seq, [et[kk]], [3], one[kk]), Cm, rate))
    res["logit"] = logits(seq, m0, size, nbox, F["contrast"][sel], cls, et, ego, vr, vi, n_seq, rng, nboot_lr, nboot_fe)
    return res


def boot_logit(X, y, sq, n_seq, fe: bool, nb: int, rng, names, X3=None, X1=None) -> Dict:
    """Fit (with or without sequence fixed effects) and per-sequence multinomial bootstrap; the AME of T3 vs T1 is
    averaged with the resampled sequence weights."""
    k = X.shape[1]
    fit = (lambda w, b0=None: logit_fit_fe(X, sq, n_seq, y, w, b0)) if fe else (lambda w, b0=None: logit_fit(X, y, w, b0))

    def prob(th, Xa):
        eta = Xa @ th[:k] + (th[k:][sq] if fe else 0.0)
        return 1.0 / (1.0 + np.exp(-np.clip(eta, -30, 30)))

    def ame(th, w):
        if X3 is None or w.sum() <= 0:
            return float("nan")
        return float(np.average(prob(th, X3) - prob(th, X1), weights=w))
    w1 = np.ones(len(y))
    th0 = fit(w1)
    Bs, As = [], []
    for _ in range(nb):
        w = rng.multinomial(n_seq, np.full(n_seq, 1.0 / n_seq)).astype(float)[sq]
        th = fit(w, th0)
        Bs.append(th[:k]); As.append(ame(th, w))
    Bs = np.asarray(Bs).reshape(-1, k)
    o = {"n": int(len(y)), "fixed_effects": fe, "n_boot": nb,
         "coef": {nm: {"value": float(th0[i]), "ci": ci(Bs[:, i])} for i, nm in enumerate(names)}}
    if X3 is not None:
        o["AME_egoT3_vs_T1"] = {"value": ame(th0, w1), "ci": ci(As)}
    return o


def logits(seq, miss, size, nbox, contrast, cls, et, ego, vr, vi, n_seq, rng, nb, nb_fe) -> Dict:
    """A: miss ~ class + z log size + z log1p n + ego tercile + (z log size, z log1p n) x tercile (pooled, no FE);
    A_fe: the same with sequence fixed effects (ego identified within sequences); C_fe: events replaced by the log2
    object-to-background contrast (the claim's mechanism) with FE; B / B_fe: continuous log ego, log vrel, log vimg."""
    out = {}
    ncls = int(cls.max()) + 1 if len(cls) else 1
    k = et >= 0
    if k.sum() < 50:
        return out
    ls, le = np.log(size), np.log1p(nbox)

    def zf(a, m):
        return (a - a[m].mean()) / max(a[m].std(), 1e-9)
    zls, zle = zf(ls, k), zf(le, k)
    kc = k & np.isfinite(contrast)
    zlc = zf(np.where(np.isfinite(contrast), contrast, 0.0), kc)
    ccols = [(cls == c).astype(float) for c in range(1, ncls) if (cls[k] == c).any() and (cls[k] != c).any()]
    cnames = [f"class{c}" for c in range(1, ncls) if (cls[k] == c).any() and (cls[k] != c).any()]

    def design(t, ev, const):
        t = np.full(len(et), t) if np.isscalar(t) else t
        T2, T3 = (t == 1).astype(float), (t == 2).astype(float)
        cols = ([np.ones(len(et))] if const else []) + ccols + [zls, ev, T2, T3, zls * T2, zls * T3, ev * T2, ev * T3]
        return np.stack(cols, 1)

    def names(evn, const):
        return (["const"] if const else []) + cnames + ["z_log_size", evn, "egoT2", "egoT3", "z_log_size:egoT2",
                                                        "z_log_size:egoT3", f"{evn}:egoT2", f"{evn}:egoT3"]
    out["A"] = boot_logit(design(et, zle, True)[k], miss[k], seq[k], n_seq, False, nb, rng, names("z_log1p_events", True),
                          design(2, zle, True)[k], design(0, zle, True)[k])
    out["A_fe"] = boot_logit(design(et, zle, False)[k], miss[k], seq[k], n_seq, True, nb_fe, rng,
                             names("z_log1p_events", False), design(2, zle, False)[k], design(0, zle, False)[k])
    out["C_fe"] = boot_logit(design(et, zlc, False)[kc], miss[kc], seq[kc], n_seq, True, nb_fe, rng,
                             names("z_log2_contrast", False), design(2, zlc, False)[kc], design(0, zlc, False)[kc])
    kb = np.isfinite(ego) & np.isfinite(vr) & np.isfinite(vi)
    if kb.sum() > 100:
        lg = np.log(ego + 0.5); lvr = np.log(vr + 0.25); lvi = np.log(vi + 0.25)
        z = lambda a: (a - a[kb].mean()) / max(a[kb].std(), 1e-9)  # noqa: E731
        base = ccols + [zls, zle, z(lg), z(lvr), z(lvi)]
        nmB = cnames + ["z_log_size", "z_log1p_events", "z_log_ego", "z_log_vrel", "z_log_vimg"]
        out["B"] = boot_logit(np.stack([np.ones(len(et))] + base, 1)[kb], miss[kb], seq[kb], n_seq, False, nb_fe, rng,
                              ["const"] + nmB)
        out["B_fe"] = boot_logit(np.stack(base, 1)[kb], miss[kb], seq[kb], n_seq, True, nb_fe, rng, nmB)
    return out


# ============================================================================ DSEC tracking: gaps, events, coast ceilings
def iou_tracker_coast(mb, dets, iou_min: float = 0.3, max_age: int = 3):
    """mot_boxes.iou_tracker unchanged EXCEPT that tracks missed for 1..max_age frames are also output, at their
    constant-velocity predicted box (a practical, oracle-free coasting tracker)."""
    from scipy.optimize import linear_sum_assignment
    tracks: List[Dict] = []
    nid = 0
    out = []
    for d in dets:
        d = np.asarray(d, np.float64).reshape(-1, 4)
        pred = np.array([t["box"] + t["vel"] for t in tracks]).reshape(-1, 4)
        iou = mb.box_iou(pred, d)
        matched_t, matched_d = set(), set()
        if iou.size:
            r, c = linear_sum_assignment(-iou)
            for i, j in zip(r, c):
                if iou[i, j] >= iou_min:
                    matched_t.add(i); matched_d.add(j)
                    t = tracks[i]
                    t["vel"] = 0.5 * t["vel"] + 0.5 * (d[j] - t["box"])
                    t["box"], t["age"], t["hits"] = d[j], 0, t["hits"] + 1
        for i, t in enumerate(tracks):
            if i not in matched_t:
                t["age"] += 1
                t["box"] = t["box"] + t["vel"]
        for j in range(d.shape[0]):
            if j not in matched_d:
                tracks.append({"id": nid, "box": d[j], "vel": np.zeros(4), "age": 0, "hits": 1})
                nid += 1
        live = [t for t in tracks if t["age"] <= max_age and t["box"][2] > t["box"][0] + 0.5 and t["box"][3] > t["box"][1] + 0.5]
        out.append((np.array([t["id"] for t in live], np.int64), np.array([t["box"] for t in live], np.float64).reshape(-1, 4)))
        tracks = [t for t in tracks if t["age"] <= max_age]
    return out


def seq_frames_coast(rm, gt, dt, tau: float, iou_min: float, max_age: int):
    """rvt_mot.seq_frames with iou_tracker_coast."""
    ts = np.unique(np.concatenate([gt["t"], dt["t"]]))
    gfr = [(gt["track_id"][gt["t"] == t].astype(np.int64), rm.xyxy(gt[gt["t"] == t])) for t in ts]
    hyp_ids = [[] for _ in ts]; hyp_box = [[] for _ in ts]
    off = 0
    for c in np.unique(gt["class_id"]).tolist() + [c for c in np.unique(dt["class_id"]).tolist() if c not in gt["class_id"]]:
        d = dt[(dt["class_id"] == c) & (dt["class_confidence"] >= tau)]
        dets = [rm.xyxy(d[d["t"] == t]) for t in ts]
        tr = iou_tracker_coast(rm.mb, dets, iou_min, max_age)
        mx = -1
        for k, (ids, bx) in enumerate(tr):
            hyp_ids[k].extend((ids + off).tolist()); hyp_box[k].extend(bx.tolist())
            if ids.size:
                mx = max(mx, int(ids.max()))
        off += mx + 1
    hfr = [(np.array(i, np.int64), np.array(b, np.float64).reshape(-1, 4)) for i, b in zip(hyp_ids, hyp_box)]
    return gfr, hfr


def clear_events(sc, gfr, hfr, ts, rowmap, prev_row, gap_of, det, si) -> List[Dict]:
    """CLEAR ID switches and track losses (matched at the previous labelled row, unmatched now), each linked to its
    preceding detection gap (switch: the gap ending at the previous labelled row; loss: the gap containing the row)."""
    ev, matches = sc.clear_match(gfr, hfr)
    evs = []
    for kind, fi, g, _ in ev:
        if kind != "idsw":
            continue
        r = rowmap.get((int(ts[fi]), int(g)), -1)
        pr = prev_row[r] if r >= 0 else -1
        gid = int(gap_of[pr]) if pr >= 0 and not det[pr] else -1
        evs.append({"kind": "idsw", "seq": si, "row": int(r), "gap": gid})
    matched_prev: Dict[int, bool] = {}
    for fi, (gids, _) in enumerate(gfr):
        for g in gids.tolist():
            r = rowmap[(int(ts[fi]), int(g))]
            was = matched_prev.get(g, False) if prev_row[r] >= 0 else False
            now = g in matches[fi]
            if was and not now:
                gid = int(gap_of[r]) if not det[r] else -1
                evs.append({"kind": "loss", "seq": si, "row": int(r), "gap": gid})
            matched_prev[g] = now
    return evs


def tracking_run(ds, run: str, seqs: List[str], data: Dict, cuts: Dict, size_edges, rng, no_mot: bool) -> Dict:
    import silence_census as sc
    import stage0_gap as sg
    rm = ds.rm
    p10 = cuts["p10_hit"][run]
    p10x = cuts["p10_hit_excess"][run]
    p10c = cuts["p10_hit_contrast"][run]
    gaps_all, evs_all, evsc_all = [], [], []
    rows_tab = defaultdict(list)
    per = defaultdict(dict)
    rows_coasted = defaultdict(dict)
    for si, s in enumerate(seqs):
        D = data[s]
        gt, dt = D["ga"], D["dts"][run][0]
        det = D["det"][run]["det03"]
        dens = D["rows"]["nbox"] / np.maximum(D["rows"]["area"], 1)
        excess = dens - D["rows"]["ring"]
        contrast = np.log2((dens + 0.05) / (D["rows"]["ring"] + 0.05))
        ego = D["rows"][cuts["ego_key"]]
        size = np.sqrt(gt["w"].astype(np.float64) * gt["h"])
        sbin = np.digitize(size, size_edges)
        cls = gt["class_id"].astype(int)
        thr = lambda tab, dflt: np.array([tab.get(str(c), dflt) for c in cls])  # noqa: E731
        low = dens < thr(p10, -1)
        lowx = excess < thr(p10x, -1e9)
        lowc = contrast < thr(p10c, -1e9)
        et = np.where(np.isfinite(ego), np.digitize(ego, cuts["ego_t"]), -1)
        cw = cuts["ego_t_seq"].get(s)
        etw = np.where(np.isfinite(ego), np.digitize(ego, cw), -1) if cw else np.full(len(gt), -1)
        gap_of = np.full(len(gt), -1, np.int64)
        prev_row = np.full(len(gt), -1, np.int64)
        after_first = np.zeros(len(gt), bool)
        order = np.lexsort((gt["t"], gt["track_id"]))
        gaps = []
        for a, b in fl.groups(gt["track_id"][order]):
            idx = order[a:b]
            t = gt["t"][idx]
            seen = False
            cur: List[int] = []
            pre_det = False
            for j, r in enumerate(idx):
                cont = j > 0 and t[j] - t[j - 1] <= 60_000
                if cont:
                    prev_row[r] = idx[j - 1]
                after_first[r] = seen
                if cur and not cont:
                    gaps.append({"rows": cur, "pre_det": pre_det, "post_det": False}); cur = []
                if not det[r]:
                    if not cur:
                        pre_det = cont and det[idx[j - 1]]
                    cur.append(int(r))
                else:
                    if cur:
                        gaps.append({"rows": cur, "pre_det": pre_det, "post_det": True}); cur = []
                    seen = True
            if cur:
                gaps.append({"rows": cur, "pre_det": pre_det, "post_det": False})
        for gi_, g in enumerate(gaps):
            r = np.asarray(g["rows"])
            gap_of[r] = len(gaps_all) + gi_
            eg = ego[r]
            c0 = str(cls[r[0]])
            g.update({"seq": si, "len": len(r), "interior": bool(g["pre_det"] and g["post_det"]),
                      "dens": float(np.median(dens[r])), "excess": float(np.nanmedian(excess[r])),
                      "contrast": float(np.nanmedian(contrast[r])),
                      "low": bool(np.median(dens[r]) < p10.get(c0, -1)),
                      "lowx": bool(np.nanmedian(excess[r]) < p10x.get(c0, -1e9)),
                      "lowc": bool(np.nanmedian(contrast[r]) < p10c.get(c0, -1e9)),
                      "low_frac": float(low[r].mean()), "size": float(np.median(size[r])),
                      "small": bool(np.median(size[r]) < size_edges[0]),
                      "ego": float(np.nanmedian(eg)) if np.isfinite(eg).any() else float("nan"),
                      "cls": int(cls[r[0]]), "linked": False})
            g["ego_t"] = int(np.digitize(g["ego"], cuts["ego_t"])) if np.isfinite(g["ego"]) else -1
            g["ego_tw"] = int(np.digitize(g["ego"], cw)) if (np.isfinite(g["ego"]) and cw) else -1
        ts = np.unique(np.concatenate([gt["t"], dt["t"]]))
        rowmap = {(int(t), int(g)): i for i, (t, g) in enumerate(zip(gt["t"], gt["track_id"]))}
        gfr, hfr = rm.seq_frames(gt, dt, TAU, 0.3, 3)
        evs = clear_events(sc, gfr, hfr, ts, rowmap, prev_row, gap_of, det, si)
        gfc, hfc = seq_frames_coast(rm, gt, dt, TAU, 0.3, 3)
        evsc = clear_events(sc, gfc, hfc, ts, rowmap, prev_row, gap_of, det, si)
        flags = {}
        for nm, E in (("base", evs), ("coast", evsc)):
            for kind in ("idsw", "loss"):
                f_ = np.zeros(len(gt), bool)
                for e in E:
                    if e["kind"] == kind and e["row"] >= 0:
                        f_[e["row"]] = True
                flags[f"{kind}_{nm}"] = f_
        for e in evs:
            if e["gap"] >= 0:
                gaps[e["gap"] - len(gaps_all)]["linked"] = True
        for E in (evs, evsc):
            for e in E:
                r = e["row"]
                e["ego_t"] = int(et[r]) if r >= 0 else -1
                e["ego_tw"] = int(etw[r]) if r >= 0 else -1
        gaps_all += gaps
        evs_all += evs
        evsc_all += evsc
        rows_tab["seq"].append(np.full(len(gt), si)); rows_tab["after_first"].append(after_first)
        rows_tab["undet"].append(~det); rows_tab["et"].append(et); rows_tab["etw"].append(etw)
        rows_tab["low"].append(low); rows_tab["lowx"].append(lowx); rows_tab["lowc"].append(lowc)
        rows_tab["sbin"].append(sbin)
        for k_, f_ in flags.items():
            rows_tab[k_].append(f_)
        if not no_mot:
            base0 = len(gaps_all) - len(gaps)
            sels = {"all": lambda g: True, "low": lambda g: g["low"], "rich": lambda g: not g["low"],
                    "lowx": lambda g: g["lowx"], "richx": lambda g: not g["lowx"],
                    "lowc": lambda g: g["lowc"], "richc": lambda g: not g["lowc"],
                    "egoT1": lambda g: g["ego_t"] == 0, "egoT2": lambda g: g["ego_t"] == 1, "egoT3": lambda g: g["ego_t"] == 2,
                    "egoW1": lambda g: g["ego_tw"] == 0, "egoW2": lambda g: g["ego_tw"] == 1, "egoW3": lambda g: g["ego_tw"] == 2,
                    "small": lambda g: g["small"], "notsmall": lambda g: not g["small"], "linked": lambda g: g["linked"]}
            per["base"][s] = sg.eval_frames(gfr, hfr)
            rows_coasted["base"][s] = 0
            per["coast_tracker"][s] = sg.eval_frames(gfc, hfc)
            rows_coasted["coast_tracker"][s] = 0
            for vn, f in sels.items():
                rows = [r for g in gaps_all[base0:] if g["interior"] and f(g) for r in g["rows"]]
                h2 = rm.seq_frames(gt, sg.dt_plus(dt, gt, rows), TAU, 0.3, 3)[1] if rows else hfr
                per[vn][s] = sg.eval_frames(gfr, h2)
                rows_coasted[vn][s] = len(rows)
        log(f"  track {run} {s}: gaps {len(gaps)} (interior {sum(g['interior'] for g in gaps)}), "
            f"idsw {sum(e['kind'] == 'idsw' for e in evs)}, loss {sum(e['kind'] == 'loss' for e in evs)} | coasting "
            f"tracker idsw {sum(e['kind'] == 'idsw' for e in evsc)}, loss {sum(e['kind'] == 'loss' for e in evsc)}")
    out: Dict = {"note": ("idsw/loss 'with_gap' shares under the base tracker are near-definitional: iou_tracker outputs "
                          "only matched tracks, so a CLEAR loss implies no det at IoU>=.5 and a gap > max_age forces a new "
                          "id. The *_coasttrk shares use a tracker that outputs coasted boxes; evidence for P3 is the "
                          "coast ceilings and the gap-row / event RATES by ego tercile.")}
    subsets = {"all": set(range(len(seqs))), "no_z15": {i for i, s in enumerate(seqs) if s != Z15}}
    G = gaps_all
    R_ = {k: np.concatenate(v) for k, v in rows_tab.items()}
    for subn, sub in subsets.items():
        n_seq = len(sub)
        remap = np.full(len(seqs), -1, np.int64)
        remap[sorted(sub)] = np.arange(n_seq)
        Cm = mult(rng, n_seq)

        def share_seq(items, pred, sub=sub, remap=remap, n_seq=n_seq, Cm=Cm):
            num = np.zeros(n_seq); den = np.zeros(n_seq)
            for it in items:
                if it["seq"] in sub:
                    den[remap[it["seq"]]] += 1; num[remap[it["seq"]]] += float(pred(it))
            v, bv = boot_apply(num[:, None], den[:, None], Cm, lambda N, D: rate(N, D)[:, 0])
            return {"k": int(num.sum()), "n": int(den.sum()), "share": float(v), "ci": ci(bv), "finite": fin_share(bv)}
        o: Dict = {}
        for tag, EVS in (("", evs_all), ("_coasttrk", evsc_all)):
            for kind in ("idsw", "loss"):
                E = [e for e in EVS if e["kind"] == kind]
                o[f"{kind}_with_gap{tag}"] = share_seq(E, lambda e: e["gap"] >= 0)
                EG = [dict(e, **{"g": G[e["gap"]]}) for e in E if e["gap"] >= 0]
                o[f"{kind}_gap_low_event{tag}"] = share_seq(EG, lambda e: e["g"]["low"])
                o[f"{kind}_gap_low_event_excess{tag}"] = share_seq(EG, lambda e: e["g"]["lowx"])
                o[f"{kind}_gap_low_event_contrast{tag}"] = share_seq(EG, lambda e: e["g"]["lowc"])
                o[f"{kind}_gap_small{tag}"] = share_seq(EG, lambda e: e["g"]["small"])
                for t in range(3):
                    o[f"{kind}_gap_egoT{t + 1}{tag}"] = share_seq(EG, lambda e, t=t: e["g"]["ego_t"] == t)
                    o[f"{kind}_egoT{t + 1}{tag}"] = share_seq(E, lambda e, t=t: e["ego_t"] == t)
                L_ = np.array([e["g"]["len"] for e in EG if e["seq"] in sub])
                o[f"{kind}_gap_len_quartiles{tag}"] = [float(x) for x in np.percentile(L_, [25, 50, 75])] if len(L_) else None
        Gs = [g for g in G if g["seq"] in sub and g["pre_det"]]
        o["gaps_after_detection"] = {"n": len(Gs), "rows": int(sum(g["len"] for g in Gs)),
                                     "len_quartiles": [float(x) for x in np.percentile([g["len"] for g in Gs], [25, 50, 75])] if Gs else None}
        o["gap_low_event"] = share_seq(Gs, lambda g: g["low"])
        o["gap_low_event_excess"] = share_seq(Gs, lambda g: g["lowx"])
        o["gap_low_event_contrast"] = share_seq(Gs, lambda g: g["lowc"])
        ins = np.isin(R_["seq"], list(sub))
        pool = ins & R_["after_first"] & R_["undet"]
        elig = ins & R_["after_first"]
        sq = np.maximum(remap[R_["seq"]], 0)

        def rate_pack(mask, val, idx=None, dims=None):
            if idx is None:
                return pack(*boot_apply(tensor(sq[mask], n_seq, [], [], val[mask].astype(float))[:, None],
                                        tensor(sq[mask], n_seq, [], [], np.ones(mask.sum()))[:, None], Cm, lambda N, D: rate(N, D)[:, 0]))
            Nn = tensor(sq[mask], n_seq, [idx[mask]], dims, val[mask].astype(float))
            Dd = tensor(sq[mask], n_seq, [idx[mask]], dims, np.ones(mask.sum()))
            return {**pack(*boot_apply(Nn, Dd, Cm, rate)), "n": [int(x) for x in Dd.sum(0)]}
        for nm, key in (("gap_rows_low_event", "low"), ("gap_rows_low_event_excess", "lowx"),
                        ("gap_rows_low_event_contrast", "lowc")):
            o[nm] = {**rate_pack(pool, R_[key]), "n_rows": int(pool.sum())}
            o[nm + "_by_size"] = rate_pack(pool, R_[key], R_["sbin"], [3])
            o[nm + "_matched_rows_ref"] = rate_pack(elig & ~R_["undet"], R_[key])     # same share on detected rows
        for ek, ekey in (("", "et"), ("_within", "etw")):
            ke = elig & (R_[ekey] >= 0)
            o[f"gap_row_rate_by_ego{ek}"] = rate_pack(ke, R_["undet"], R_[ekey], [3])
            Nn = tensor(sq[ke], n_seq, [R_[ekey][ke]], [3], R_["undet"][ke].astype(float))
            Dd = tensor(sq[ke], n_seq, [R_[ekey][ke]], [3], np.ones(ke.sum()))
            o[f"gap_row_rate_T3_minus_T1{ek}"] = pack(*boot_apply(Nn, Dd, Cm, lambda N, D: rate(N[:, 2], D[:, 2]) - rate(N[:, 0], D[:, 0])))
            kl = pool & (R_[ekey] >= 0)
            o[f"gap_rows_low_event_by_ego{ek}"] = rate_pack(kl, R_["low"], R_[ekey], [3])
            o[f"gap_rows_low_event_contrast_by_ego{ek}"] = rate_pack(kl, R_["lowc"], R_[ekey], [3])
            for fk in ("idsw_base", "loss_base", "idsw_coast", "loss_coast"):
                o[f"rate_{fk}_per_row_by_ego{ek}"] = rate_pack(ke, R_[fk], R_[ekey], [3])
        if not no_mot:
            ss = [seqs[i] for i in sorted(sub)]
            comb = {v: sg.combine(per[v], ss) for v in per}
            o["coast"] = {}
            bH = comb["base"]["HOTA"]
            for v in per:
                if v == "base":
                    o["coast"][v] = comb[v]
                    continue
                d = np.array([sg.seq_scalar(per[v][q])["HOTA"] - sg.seq_scalar(per["base"][q])["HOTA"] for q in ss])
                nr = np.array([rows_coasted[v][q] for q in ss], np.float64)
                o["coast"][v] = {**comb[v], "dHOTA_combined": comb[v]["HOTA"] - bH, "rows": int(nr.sum()),
                                 "dHOTA_per_seq_mean": float(d.mean()), "ci": sg.boot_mean(d, rng),
                                 "dHOTA_combined_per_1000_rows": float((comb[v]["HOTA"] - bH) / max(nr.sum(), 1) * 1000)}
            pairs = (("egoT3", "egoT1"), ("egoW3", "egoW1"), ("low", "rich"), ("lowc", "richc"))
            vs = sorted({x for p in pairs for x in p})
            dd = {v: np.array([sg.seq_scalar(per[v][q])["HOTA"] - sg.seq_scalar(per["base"][q])["HOTA"] for q in ss]) for v in vs}
            nn = {v: np.array([rows_coasted[v][q] for q in ss], np.float64) for v in vs}
            idx = rng.integers(0, len(ss), (N_BOOT, len(ss)))
            for a_, b_ in pairs:
                pf = lambda v, ix=None: (dd[v] if ix is None else dd[v][ix]).sum(-1) / np.maximum((nn[v] if ix is None else nn[v][ix]).sum(-1), 1)  # noqa: E731
                val = pf(a_) / pf(b_) if pf(b_) != 0 else float("nan")
                with np.errstate(invalid="ignore", divide="ignore"):
                    bt = pf(a_, idx) / pf(b_, idx)
                o["coast"][f"per_row_ratio_{a_}_over_{b_}"] = {"value": float(val), "ci": ci(bt), "finite": fin_share(bt)}
        out[subn] = o
    return out


# ============================================================================ main: test runs
def run_dataset(a) -> None:
    t0 = time.time()
    DS = Dsec if a.dataset == "dsec" else OneMpx
    runs = a.runs or DS.runs_default
    ds = DS(runs)
    seqs = ds.seqs()
    if a.seqs:
        seqs = [s for s in seqs if s in a.seqs]
    if a.limit:
        seqs = seqs[:a.limit]
    log(f"{a.dataset}: runs {runs}, {len(seqs)} sequences, phaseCorrelate sign {ds.ego.sign:+.0f}, blocks {len(ds.ego.blk)}, "
        f"ego key {a.ego_key}")
    data, cols = {}, defaultdict(list)
    frames = defaultdict(list)
    for si, s in enumerate(seqs):
        ts_ = time.time()
        L = ds.load(s)
        P = frame_pass(ds, s, L)
        L["rows"] = P["rows"]
        L["det"] = {r: det_features(L["ga"], L["m"], *L["dts"][r]) for r in runs}
        vel = velocities(L["ga"], L["win"])
        ga, m, R = L["ga"], L["m"], P["rows"]
        u = np.stack([R["ux"], R["uy"]], 1)
        cols["seq"].append(np.full(int(m.sum()), si))
        cols["cls"].append(ga["class_id"][m].astype(np.int64))
        cols["size"].append(np.sqrt(ga["w"][m].astype(np.float64) * ga["h"][m]))
        cols["minside"].append(np.minimum(ga["w"][m], ga["h"][m]).astype(np.float64))
        for k in ("nbox", "area", "ring", "ring_raw", "fdens", "ux", "uy"):
            cols[k].append(R[k][m])
        for k in EGO_KEYS:
            cols[f"egov_{k}"].append(R[k][m])
        cols["vx"].append(vel[m, 0]); cols["vy"].append(vel[m, 1])
        cols["vimg"].append(np.linalg.norm(vel[m], axis=1))
        cols["vrel"].append(np.linalg.norm(vel[m] - u[m], axis=1))
        cols["t"].append(ga["t"][m]); cols["track_id"].append(ga["track_id"][m])
        for r in runs:
            for k in HIT_DEFS + ("biou", "biou_lo"):
                cols[f"{k}|{r}"].append(L["det"][r][k][m])
        evw = set(np.unique(L["win"][m]).tolist())
        Fr = P["frames"]
        ke = np.array([int(w) in evw for w in Fr["win"]], bool) if len(Fr.get("win", [])) else np.zeros(0, bool)
        for k in EGO_KEYS + ("n_blocks", "n_cand", "n_cap", "resid", "fdens"):
            frames[k if k not in EGO_KEYS else f"egov_{k}"].append(np.asarray(Fr[k], np.float64)[ke] if len(ke) else np.zeros(0))
        frames["seq"].append(np.full(int(ke.sum()), si))
        if a.dataset == "dsec":
            data[s] = {k: L[k] for k in ("ga", "dts", "rows", "det")}
        eg = np.asarray(Fr.get(a.ego_key, []), np.float64)
        log(f"{si + 1}/{len(seqs)} {s}: rows {len(ga)} eval {int(m.sum())} frames {int(ke.sum())} ego median "
            f"{np.nanmedian(eg) if np.isfinite(eg).any() else float('nan'):.2f} fit-failed "
            f"{np.mean(~np.isfinite(eg)) if len(eg) else float('nan'):.3f} "
            f"blocks {np.median(Fr['n_blocks']) if len(Fr.get('n_blocks', [])) else float('nan'):.0f} "
            f"({time.time() - ts_:.0f} s)")
    F = {k: np.concatenate(v) for k, v in cols.items()}
    Fr = {k: np.concatenate(v) for k, v in frames.items()}
    F["ego"] = F[f"egov_{a.ego_key}"]
    Fr["ego"] = Fr[f"egov_{a.ego_key}"]
    F["dens"] = F["nbox"] / np.maximum(F["area"], 1)
    F["excess"] = F["dens"] - F["ring"]
    F["contrast"] = np.log2((F["dens"] + 0.05) / (F["ring"] + 0.05))
    rng = np.random.default_rng(0)
    fe = Fr["ego"][np.isfinite(Fr["ego"])]
    fin_ = lambda x: x[np.isfinite(x)]  # noqa: E731
    cuts = {"ego_key": a.ego_key,
            "ego_t": np.percentile(fe, [100 / 3, 200 / 3]).tolist(), "ego_dec": np.percentile(fe, np.arange(10, 100, 10)).tolist(),
            "ego_t_seq": {}, "ev_dens": np.percentile(np.log(F["dens"] + 1e-3), [100 / 3, 200 / 3]).tolist(),
            "ev_contrast": np.percentile(fin_(F["contrast"]), [100 / 3, 200 / 3]).tolist(),
            "ev_excess": np.percentile(fin_(F["excess"]), [100 / 3, 200 / 3]).tolist(),
            "size_edges": list(ds.size_edges), "v_edges": list(V_EDGES),
            "p10_hit": {}, "p10_hit_excess": {}, "p10_hit_contrast": {}}
    for i, s in enumerate(seqs):
        q = Fr["ego"][(Fr["seq"] == i) & np.isfinite(Fr["ego"])]
        if len(q) >= 30:
            cuts["ego_t_seq"][s] = np.percentile(q, [100 / 3, 200 / 3]).tolist()
    F["et_w"] = np.full(len(F["seq"]), -1, np.int64)
    for i, s in enumerate(seqs):
        cw = cuts["ego_t_seq"].get(s)
        mi = (F["seq"] == i) & np.isfinite(F["ego"])
        if cw:
            F["et_w"][mi] = np.digitize(F["ego"][mi], cw)
    for r in runs:
        h = F[f"hit|{r}"]
        for key, arr in (("p10_hit", F["dens"]), ("p10_hit_excess", F["excess"]), ("p10_hit_contrast", F["contrast"])):
            cuts[key][r] = {str(c): float(np.nanpercentile(arr[h & (F["cls"] == c)], 10))
                            for c in np.unique(F["cls"]) if (h & (F["cls"] == c)).sum() >= 20}
    res: Dict = {"dataset": a.dataset, "runs": runs, "seqs": seqs, "tau": TAU, "cuts": cuts, "classes": ds.classes,
                 "hit_definitions": {"hit": "PRIMARY: same class, conf>=.3, IoU>=.5, greedy, unfiltered detections",
                                     "hit_f": "same with the minimum-size-filtered detections (earlier rule)",
                                     "hit30": "best same-class IoU>=.3", "hitc": "centre within .5 sqrt(area), size ratio .5-2"},
                 "units": "grid px (DSEC 320x240 cells, 1 Mpx 640x360 px) per 50 ms; events per cell per 50 ms"}
    ok = np.isfinite(F["ego"]) & np.isfinite(F["vx"]) & np.isfinite(F["ux"])
    sp = lambda x, y: float(sst.spearmanr(x, y).correlation) if len(x) > 10 else float("nan")  # noqa: E731
    fin = np.isfinite(Fr["ego"])
    res["proxy"] = {
        "ego_key": a.ego_key, "frames": int(len(Fr["ego"])), "fit_failed_share": float((~fin).mean()) if len(fin) else None,
        "ego_quartiles": np.percentile(fe, [25, 50, 75]).tolist(), "ego_p90": float(np.percentile(fe, 90)),
        "n_blocks_median": float(np.median(Fr["n_blocks"])), "resid_median": float(np.nanmedian(Fr["resid"])),
        "cap_rejected_share_of_candidate_blocks": float(Fr["n_cap"].sum() / max(Fr["n_cand"].sum(), 1)),
        "frames_with_any_cap_rejection": float((Fr["n_cap"] > 0).mean()),
        "spearman_vs_other_keys": {k: sp(Fr["ego"][fin & np.isfinite(Fr[f"egov_{k}"])], Fr[f"egov_{k}"][fin & np.isfinite(Fr[f"egov_{k}"])]) for k in EGO_KEYS},
        "spearman_ego_vs_frame_density": sp(Fr["ego"][fin], Fr["fdens"][fin]),
        "box_flow_vs_gt_velocity_spearman_x": sp(F["ux"][ok], F["vx"][ok]),
        "box_flow_vs_gt_velocity_spearman_y": sp(F["uy"][ok], F["vy"][ok]),
        "share_vrel_lt_vimg": float((F["vrel"][ok] < F["vimg"][ok]).mean()) if ok.any() else None,
        "fit_failed_share_by_seq": {seqs[i]: float((~fin[Fr["seq"] == i]).mean()) for i in range(len(seqs)) if (Fr["seq"] == i).any()},
        "ego_median_by_seq": {seqs[i]: float(np.nanmedian(Fr["ego"][Fr["seq"] == i])) for i in range(len(seqs))
                              if np.isfinite(Fr["ego"][Fr["seq"] == i]).any()},
        "between_seq_share_of_ego_variance": float(np.var([np.nanmean(Fr["ego"][Fr["seq"] == i]) for i in range(len(seqs))
                                                           if np.isfinite(Fr["ego"][Fr["seq"] == i]).any()]) / max(np.nanvar(Fr["ego"]), 1e-9))}
    log("proxy " + json.dumps(res["proxy"]))
    log("cuts " + json.dumps({k: v for k, v in cuts.items() if k != "ego_t_seq"}))
    subsets = {"all": (list(range(len(seqs))), None, False)}
    if a.dataset == "dsec":
        subsets["no_z15"] = ([i for i, s in enumerate(seqs) if s != Z15], None, False)
    for cn, c in ds.classes.items():
        if cn in ("car", "ped"):
            subsets[cn] = (list(range(len(seqs))), F["cls"] == c, False)
    subsets["side15"] = (list(range(len(seqs))), F["minside"] >= 1.5 * ds.re.MIN_SIDE, True)
    res["subset_defs"] = {"side15": f"GT min side >= {1.5 * ds.re.MIN_SIDE:g} (1.5x the side floor)",
                          "car/ped": "one class only (primary P1/P2 test: car)"}
    res["runs_out"] = {}
    fmt = lambda d: f"{d['value']:+.3f} [{d['ci'][0]:+.3f}, {d['ci'][1]:+.3f}]"  # noqa: E731
    for r in runs:
        res["runs_out"][r] = {}
        for subn, (sub, cm_, light) in subsets.items():
            sel = np.isin(F["seq"], sub) & (cm_ if cm_ is not None else True)
            remap = np.full(len(seqs), -1); remap[sub] = np.arange(len(sub))
            F["seq_sub"] = remap[F["seq"]]
            o = analyse_run(F, r, sel, len(sub), cuts, ds.size_edges, rng, a.nboot_lr, a.nboot_fe, light)
            res["runs_out"][r][subn] = o
            log(f"{r} {subn}: n {o['n_boxes']} miss {o['miss_overall']['value']:.3f} ego-unknown {o['ego_unknown']}")
            for bk in ("dens|pooled", "dens|within", "contrast|pooled", "contrast|within"):
                b = o["blocks"][bk]
                c = b["contrasts"]
                log(f"  [{bk}] by ego {np.round(b['by_ego']['value'], 3).tolist()} size {np.round(b['by_size']['value'], 3).tolist()} "
                    f"events {np.round(b['by_events']['value'], 3).tolist()}")
                for kname in ("ego_T3_minus_T1|size", "ego_T3_minus_T1|size,events", "small_minus_large|events,ego",
                              "small_minus_large_DiD_T3_vs_T1|events", "lowev_minus_highev|size,ego",
                              "lowev_minus_highev_DiD_T3_vs_T1|size"):
                    log(f"      {kname:42s} {fmt(c[kname])}")
            for hd, h_ in o["hit_defs"].items():
                log(f"  hitdef {hd}: miss {h_['miss_overall']:.3f} small-large {fmt(h_['contrasts']['small_minus_large|events,ego'])}")
            if not light and "A" in o["logit"]:
                L_ = o["logit"]
                log(f"  AME T3-T1: A {L_['A']['AME_egoT3_vs_T1']['value']:+.3f} {np.round(L_['A']['AME_egoT3_vs_T1']['ci'], 3).tolist()} "
                    f"A_fe {L_['A_fe']['AME_egoT3_vs_T1']['value']:+.3f} {np.round(L_['A_fe']['AME_egoT3_vs_T1']['ci'], 3).tolist()} "
                    f"C_fe {L_['C_fe']['AME_egoT3_vs_T1']['value']:+.3f} {np.round(L_['C_fe']['AME_egoT3_vs_T1']['ci'], 3).tolist()}")
                ev = o["ego_to_events"]
                log(f"  ego->events contrast pooled {np.round(ev['mean_log2_contrast|pooled']['value'], 2).tolist()} within "
                    f"{np.round(ev['mean_log2_contrast|within']['value'], 2).tolist()}")
    if a.dataset == "dsec":
        res["tracking"] = {}
        for r in runs:
            res["tracking"][r] = tracking_run(ds, r, seqs, data, cuts, ds.size_edges, rng, a.no_mot)
            for subn, o in res["tracking"][r].items():
                if subn == "note":
                    continue
                log(f"TRACK {r} {subn}: idsw with gap {o['idsw_with_gap']['share']:.2f} (n {o['idsw_with_gap']['n']}), "
                    f"loss with gap {o['loss_with_gap']['share']:.2f} (n {o['loss_with_gap']['n']}), coasting-tracker loss with gap "
                    f"{o['loss_with_gap_coasttrk']['share']:.2f} (n {o['loss_with_gap_coasttrk']['n']}), gap rows low-event "
                    f"{o['gap_rows_low_event']['value']:.3f} contrast {o['gap_rows_low_event_contrast']['value']:.3f}, gap-row rate by "
                    f"ego {np.round(o['gap_row_rate_by_ego']['value'], 3).tolist()} within {np.round(o['gap_row_rate_by_ego_within']['value'], 3).tolist()}")
                if "coast" in o:
                    for v, c in o["coast"].items():
                        if v == "base":
                            log(f"    coast base HOTA {100 * c['HOTA']:.2f}")
                        elif "dHOTA_combined" in c:
                            log(f"    coast {v:13s} rows {c['rows']:5d} dHOTA {100 * c['dHOTA_combined']:+.2f} per-seq "
                                f"{100 * c['dHOTA_per_seq_mean']:+.2f} [{100 * c['ci'][0]:+.2f}, {100 * c['ci'][1]:+.2f}]")
                        else:
                            log(f"    {v} {c['value']:.2f} {np.round(c['ci'], 2).tolist()}")
    os.makedirs(OUT_DIR, exist_ok=True)
    out = os.path.join(OUT_DIR, f"{a.dataset}_{a.tag}.json")
    json.dump(fl.clean(res), open(out, "w"), indent=1)
    F.pop("seq_sub", None)
    np.savez_compressed(out[:-5] + "_boxes.npz", **F, **{f"frame_{k}": v for k, v in Fr.items()})
    log(f"wrote {out} ({time.time() - t0:.0f} s)")


# ============================================================================ main: DSEC-Flow validation
def run_flowval(a) -> None:
    t0 = time.time()
    import h5py
    import hdf5plugin  # noqa: F401
    import rvt_mot  # noqa: F401
    import rvt_eval as re_
    import rvt_dsec as rd
    dl = rd.dl
    ego = Ego(240, 320, 64, 32, min_ev=60)
    names = [s for s in dl.load_split_names("train") + dl.load_split_names("val")
             if os.path.exists(os.path.join(DSEC_FLOW_ROOT, s, "flow", "forward_timestamps.txt"))]
    if a.limit:
        names = names[:a.limit]
    log(f"flow validation on {len(names)} sequences, sign {ego.sign:+.0f}")
    rows = defaultdict(list)
    blocks = defaultdict(list)
    for si, s in enumerate(names):
        ts_ = time.time()
        cnt, meta = dl.load_counts(s)
        T, off = cnt.shape[0], int(meta["t_offset_us"])
        gt, frame_k, _ = re_.build_gt(rd.load(s))
        gk = np.rint(gt["t"].astype(np.float64) / 50_000).astype(np.int64)
        with h5py.File(os.path.join(DSEC_FLOW_ROOT, s, "events", "left", "rectify_map.h5"), "r") as f:
            rmap = f["rectify_map"][()]                                       # (480, 640, 2) raw (y, x) -> rect (x, y)
        tsf = np.loadtxt(os.path.join(DSEC_FLOW_ROOT, s, "flow", "forward_timestamps.txt"), delimiter=",", ndmin=2).astype(np.int64)
        pngs = sorted(p for p in os.listdir(os.path.join(DSEC_FLOW_ROOT, s, "flow", "forward")) if p.endswith(".png"))
        assert len(pngs) == len(tsf), (s, len(pngs), len(tsf))
        sel = np.arange(0, len(pngs), a.stride)
        if a.max_pairs:
            sel = sel[:a.max_pairs]
        for i in sel:
            rel = int(tsf[i, 0]) - off
            span = int(tsf[i, 1] - tsf[i, 0])
            e = int(round((rel + span / 2 + 25_000) / 10_000))
            if e - 5 < 0 or e > T:
                continue
            sub = np.asarray(cnt[e - 5:e]).sum(1, dtype=np.uint16)
            k = int(round((rel + span / 2) / 50_000))
            mask = np.zeros((240, 320), bool)
            for g in gt[np.abs(gk - k) <= 1]:
                x0, y0 = int(max(np.floor(g["x"]), 0)), int(max(np.floor(g["y"]), 0))
                mask[y0:int(np.ceil(g["y"] + g["h"])), x0:int(np.ceil(g["x"] + g["w"]))] = True
            fit = ego.fit(sub[[0, 1]].sum(0, dtype=np.int64), sub[[3, 4]].sum(0, dtype=np.int64), mask)
            im = cv2.imread(os.path.join(DSEC_FLOW_ROOT, s, "flow", "forward", pngs[i]), cv2.IMREAD_ANYCOLOR | cv2.IMREAD_ANYDEPTH)
            fx = (im[..., 2].astype(np.float64) - 2 ** 15) / 128.0
            fy = (im[..., 1].astype(np.float64) - 2 ** 15) / 128.0
            valid = im[..., 0] > 0
            scale = 50_000 / span / 2.0                                       # px per span -> cells per 50 ms
            mag = np.hypot(fx, fy)[valid] * scale
            rows["seq"].append(si); rows["gt_med"].append(float(np.median(mag)) if mag.size > 100 else np.nan)
            rows["gt_mean"].append(float(np.mean(mag)) if mag.size > 100 else np.nan)
            rows["gt_valid"].append(float(valid.mean()))
            for k_ in EGO_KEYS + ("n_blocks", "n_cand", "n_cap"):
                rows[k_].append(fit[k_])
            vb_ = valid.copy(); vb_[:240] = False                             # lower half of the rectified image
            magb = np.hypot(fx, fy)[vb_] * scale
            rows["gt_bot_med"].append(float(np.median(magb)) if magb.size > 100 else np.nan)
            rows["fdens"].append(float(sub.sum(0).mean()))
            # block level: GT flow at the rectified position of each valid block centre (median over a 9 x 9 px patch)
            gb = []
            for c, mv, md in zip(fit["ctr"], fit["meas"], fit["model"]):
                px, py = int(2 * c[0]), int(2 * c[1])
                rx, ry = rmap[min(py, 479), min(px, 639)]
                rx, ry = int(round(rx)), int(round(ry))
                if not (4 <= rx < 636 and 4 <= ry < 476):
                    continue
                v = valid[ry - 4:ry + 5, rx - 4:rx + 5]
                if v.sum() < 10:
                    continue
                g = np.array([np.median(fx[ry - 4:ry + 5, rx - 4:rx + 5][v]), np.median(fy[ry - 4:ry + 5, rx - 4:rx + 5][v])]) * scale
                blocks["seq"].append(si); blocks["gx"].append(g[0]); blocks["gy"].append(g[1])
                blocks["mx"].append(md[0]); blocks["my"].append(md[1]); blocks["bx"].append(mv[0]); blocks["by"].append(mv[1])
                gb.append(np.hypot(*g))
            rows["gt_blocks_med"].append(float(np.median(gb)) if len(gb) >= 3 else np.nan)
        log(f"{si + 1}/{len(names)} {s}: pairs {len(sel)} ({time.time() - ts_:.0f} s)")
    R = {k: np.asarray(v, np.float64) for k, v in rows.items()}
    Bk = {k: np.asarray(v, np.float64) for k, v in blocks.items()}
    rng = np.random.default_rng(0)
    n_seq = len(names)

    def sp_ci(x, y, seqv):
        ok = np.isfinite(x) & np.isfinite(y)
        x, y, seqv = x[ok], y[ok], seqv[ok]
        v = float(sst.spearmanr(x, y).correlation) if len(x) > 10 else float("nan")
        by = [np.nonzero(seqv == q)[0] for q in range(n_seq) if (seqv == q).any()]
        bs = []
        for _ in range(500):
            ix = np.concatenate([by[j] for j in rng.integers(0, len(by), len(by))])
            bs.append(sst.spearmanr(x[ix], y[ix]).correlation)
        within = [float(sst.spearmanr(x[seqv == q], y[seqv == q]).correlation) for q in range(n_seq) if (seqv == q).sum() > 10]
        return {"rho": v, "ci": ci(bs), "n": int(len(x)), "within_seq_median": float(np.median(within)) if within else None,
                "within_seq": within}
    out = {"sequences": names, "frames": int(len(R["seq"])), "fit_failed_share": float(np.mean(~np.isfinite(R["ego"]))),
           "ego_vs_gt_median": sp_ci(R["ego"], R["gt_med"], R["seq"]),
           "ego_vs_gt_blocks_median": sp_ci(R["ego"], R["gt_blocks_med"], R["seq"]),
           "ego_raw_vs_gt_median": sp_ci(R["ego_raw"], R["gt_med"], R["seq"]),
           "frame_density_vs_gt_median": sp_ci(R["fdens"], R["gt_med"], R["seq"]),
           "ratio_ego_over_gt_median": float(np.nanmedian(R["ego"] / np.maximum(R["gt_med"], 1e-6))),
           "gt_median_quartiles": np.nanpercentile(R["gt_med"], [25, 50, 75]).tolist(),
           "ego_quartiles": np.nanpercentile(R["ego"], [25, 50, 75]).tolist()}
    fe, fg = R["ego"], R["gt_med"]
    ok = np.isfinite(fe) & np.isfinite(fg)
    te = np.digitize(fe[ok], np.percentile(fe[ok], [100 / 3, 200 / 3])); tg = np.digitize(fg[ok], np.percentile(fg[ok], [100 / 3, 200 / 3]))
    out["tercile_agreement"] = float((te == tg).mean())
    out["tercile_confusion"] = [[int(((te == i) & (tg == j)).sum()) for j in range(3)] for i in range(3)]
    if len(Bk.get("gx", [])):
        epe_m = np.hypot(Bk["mx"] - Bk["gx"], Bk["my"] - Bk["gy"]); epe_b = np.hypot(Bk["bx"] - Bk["gx"], Bk["by"] - Bk["gy"])
        gm = np.hypot(Bk["gx"], Bk["gy"])
        out["blocks"] = {"n": int(len(gm)), "gt_mag_median": float(np.median(gm)), "epe_model_median": float(np.median(epe_m)),
                         "epe_measured_median": float(np.median(epe_b)), "epe_zero_median": float(np.median(gm)),
                         "pearson_x_model": float(np.corrcoef(Bk["mx"], Bk["gx"])[0, 1]),
                         "pearson_y_model": float(np.corrcoef(Bk["my"], Bk["gy"])[0, 1]),
                         "pearson_x_measured": float(np.corrcoef(Bk["bx"], Bk["gx"])[0, 1]),
                         "spearman_mag_model": float(sst.spearmanr(np.hypot(Bk["mx"], Bk["my"]), gm).correlation)}
    out["preregistered_rule"] = "use the estimator only if Spearman rho(ego, GT median |flow|) >= 0.7"
    out["passes"] = bool(out["ego_vs_gt_median"]["rho"] >= 0.7)
    # every frame summary against the GT, tercile agreement, stopped vs moving frames, shift-cap rejections
    out["keys"] = {}
    stopped = R["gt_med"] < 0.5
    for k_ in EGO_KEYS:
        x = R[k_]
        o_ = {"vs_gt_median": sp_ci(x, R["gt_med"], R["seq"]), "vs_gt_bottom_median": sp_ci(x, R["gt_bot_med"], R["seq"]),
              "vs_gt_blocks_median": sp_ci(x, R["gt_blocks_med"], R["seq"])}
        ok = np.isfinite(x) & np.isfinite(R["gt_med"])
        if ok.sum() > 30:
            te = np.digitize(x[ok], np.percentile(x[ok], [100 / 3, 200 / 3]))
            tg = np.digitize(R["gt_med"][ok], np.percentile(R["gt_med"][ok], [100 / 3, 200 / 3]))
            o_["tercile_agreement"] = float((te == tg).mean())
            o_["extreme_tercile_swap"] = float(((te == 0) & (tg == 2) | (te == 2) & (tg == 0)).mean())
            st, mv = ok & stopped, ok & ~stopped
            o_["stopped_frames"] = int(st.sum())
            if st.sum() >= 5 and mv.sum() >= 5:
                o_["ego_quartiles_stopped"] = np.percentile(x[st], [25, 50, 75]).tolist()
                o_["ego_quartiles_moving"] = np.percentile(x[mv], [25, 50, 75]).tolist()
                o_["auc_moving_vs_stopped"] = float(sst.mannwhitneyu(x[mv], x[st]).statistic / (mv.sum() * st.sum()))
                o_["stopped_frames_in_lowest_tercile"] = float((np.digitize(x[st], np.percentile(x[ok], [100 / 3, 200 / 3])) == 0).mean())
        o_["passes_0.7"] = bool(o_["vs_gt_median"]["rho"] >= 0.7)
        out["keys"][k_] = o_
    out["gt_stopped_share"] = float(np.nanmean(stopped))
    out["cap_rejected_share_of_candidate_blocks"] = float(np.nansum(R["n_cap"]) / max(np.nansum(R["n_cand"]), 1))
    best = max(EGO_KEYS, key=lambda k_: out["keys"][k_]["vs_gt_median"]["rho"] if np.isfinite(out["keys"][k_]["vs_gt_median"]["rho"]) else -9)
    out["best_key"] = best
    out["best_key_passes"] = out["keys"][best]["passes_0.7"]
    log(json.dumps({k: v for k, v in out.items() if k != "sequences"}, default=float))
    os.makedirs(OUT_DIR, exist_ok=True)
    p = os.path.join(OUT_DIR, f"dsecflow_{a.tag}.json")
    json.dump(fl.clean(out), open(p, "w"), indent=1)
    np.savez_compressed(p[:-5] + "_frames.npz", **R, **{f"block_{k}": v for k, v in Bk.items()})
    log(f"wrote {p} ({time.time() - t0:.0f} s)")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=("dsec", "onempx", "dsecflow"))
    ap.add_argument("--runs", nargs="*", default=None)
    ap.add_argument("--tag", default="full")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--seqs", nargs="*", default=None)
    ap.add_argument("--nboot-lr", type=int, default=200)
    ap.add_argument("--nboot-fe", type=int, default=100, help="bootstrap refits of the FE / continuous logistic models")
    ap.add_argument("--ego-key", default="ego", choices=EGO_KEYS, help="frame summary of the ego fit used for terciles")
    ap.add_argument("--no-mot", action="store_true")
    ap.add_argument("--stride", type=int, default=1, help="dsecflow: every k-th flow pair")
    ap.add_argument("--max-pairs", type=int, default=0, help="dsecflow: at most this many pairs per sequence")
    a = ap.parse_args()
    if a.dataset == "dsecflow":
        run_flowval(a)
    else:
        run_dataset(a)


if __name__ == "__main__":
    main()

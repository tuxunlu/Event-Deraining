"""M3: VisEvent / COESOT / CRSOT single-object probe of the claim "event tracking under camera motion fails at small /
low-event objects and at keeping them through gaps".  Measurement only (CPU, annotations + stored tracker results).

    cd adaptive_perception/hosts && sbatch --parsable -J m3sot --mem=32G --time=6:00:00 cpu_job.sbatch \
        ../../.claude/worktrees/event-extent-check/adaptive_perception/hosts/claim_check_sot.py \
        --out measure/claim_check/m3_sot.json            (smoke: --limit 30 --boot 200 --out ..._smoke.json)

Inputs (all under /fs/nexus-projects/DVS_Encodings/hard_mc):
  VisEvent  annos/gt_rect, annos/absent (1 = absent), annos/att (17 flags, CM first), VisEvent_test_CM_sequences.txt
  COESOT    COESOT_eval_toolkit/annos/coesot_anno/<s>/{groundtruth,absent}.txt (absent.txt 1 = PRESENT), annos/att,
            COESOT_test_CM_sequences.txt; per-frame analysis restricted to COESOT_testing_subset.txt.
            tmp_mat/aveSuccessRatePlot_29alg_{overlap,error}_OPE.mat = per-sequence success / precision curves of 29
            trackers (order = COESOT_testing_subset.txt; checked).  The toolkit divides by ALL frames (absent included):
            here every curve is renormalised by the sequence's present-frame share (primary); raw values kept aside.
  CRSOT     CRSOT_Evaluation.zip: annos_crsot/<s>.txt, absent/<s>.txt (1 = PRESENT), att/<s>.txt,
            tracking_results/<T>_tracking_result/<s>.txt for 25 trackers.  The CRSOT CM tag does NOT mark a moving
            camera (DSEC driving clips, '-ego' and '-shake' sequences are mostly CM = 0), so CRSOT is analysed with an
            explicit moving-camera variable (CM tag OR moving source by name) and the CM tag separately, plus three
            groups: CM-tagged / untagged-but-moving / untagged-other (static candidate, not verified).
  per-frame results on VisEvent / COESOT: visevent-coesot-results.zip, one tracker ("Ours" of the CRSOT release).
  Those files have one row more than the GT; both alignments are scored ("trunc" = official toolkit, rows 1..N;
  "shift" = drop the first row) and the one with the higher pooled mean IoU is used.  Sequences whose file has no
  extra row choose their own alignment (higher IoU), and are counted.

Per frame (official conventions: frame 1 excluded, absent frames excluded, +1 pixel IoU, invalid result rows carry
the previous one): IoU, centre error, success contribution (share of thresholds 0:0.05:1 below the IoU), precision
(error <= 20 px), size-normalised precision NPR (LaSOT norm_dst: centre error in units of GT w, h; AUC over
thresholds 0:0.01:0.5), failure (IoU < 0.1), target size s = sqrt(w h).
P1 mechanical null: every evaluated GT box is shifted by centre offsets drawn from the pooled empirical pixel
centre-error distribution of its own group (same tracker), keeping w, h; the null's IoU-scale size gradient is what a
size-independent pixel error alone would produce.  Reported: observed, null and observed-minus-null.
Onset size: the onset frame's own GT size can shrink from occlusion / truncation; onset hazards are also binned by
the lagged size (median GT size over the previous 30 evaluated frames) and with border-touching frames removed
(VisEvent / COESOT, 346 x 260 sensor; not available for CRSOT).
Gap = maximal run of frames without a valid GT box.  Rank = evaluated frames since the gap end (0 = reappearance).
Rank 0 is reported as reacquisition (failure at reappearance); post-gap hazards use ranks 1..W-1 only (single-frame
transitions) and are compared with ranks >= W, pooled and as a within-sequence Mantel-Haenszel rate ratio.
Weighting: PRIMARY numbers are sequence-weighted (each sequence's rate, equal weight; inside size bins only sequences
with >= 10 frames / risk frames in the bin).  Frame-pooled values are kept as *_pooled.
Confounding: sequence-level weighted least squares of per-sequence SR / NPR / fail / gap rate on the camera-motion
variable + log median size + OV / FOC / POC / FM / LI / BC tags, and contrasts restricted to OV = 0 and FOC = 0.
Intervals: 95% percentile bootstrap over sequences, resampled within strata (CM / non-CM; CRSOT: three groups).
Limits: RGB(+event) trackers on DAVIS346 / CRSOT data; CM is a per-sequence binary tag of annotated camera-motion
difficulty (no strength; non-CM is not a static camera); no event streams are read (P2 "low-event" cannot be
tested); gaps are annotation absences (out of view / full occlusion), not detection gaps.
"""
from __future__ import annotations

import argparse
import json
import os
import time
import warnings
import zipfile
from typing import Dict, List, Optional, Tuple

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

HM = "/fs/nexus-projects/DVS_Encodings/hard_mc"
VE = HM + "/VisEvent/annos_repo"
COR = HM + "/COESOT/repo_annos"
COT = COR + "/COESOT-main/COESOT_eval_toolkit"
CRZ = HM + "/CRSOT/evaluation/CRSOT_Evaluation.zip"
VCZ = HM + "/CRSOT/evaluation/visevent-coesot-results.zip"
ATT = ("CM", "ROT", "DEF", "FOC", "LI", "OV", "POC", "VC", "SV", "BC", "MB", "ARC", "FM", "NMO", "IV", "OE", "BOM")
AIX = {a: i for i, a in enumerate(ATT)}
CROSS = ("FM", "NMO", "LI", "MB", "BC", "FOC", "POC", "OV", "SV")
REG_ATT = ("OV", "FOC", "POC", "FM", "LI", "BC")
THR = np.arange(21) * 0.05
NPT = np.arange(51) * 0.01   # normalised-precision thresholds (LaSOT norm_dst)
SMAX = 20.0 / 21.0           # success contribution of IoU = 1 (IoU > 1 is never true)
ABS_EDGES = (0.0, 16.0, 32.0, 64.0, 128.0, 1e9)
WINS = (10, 30)
FAIL = 0.1
GLEN = ((1, 5), (6, 30), (31, 10 ** 9))
LAG = 30
NULL_M = 4
KMIN = 10
DAVIS = (346, 260)
RGB_E_PAIRS = (("DiMP50_RGB", "DiMP50"), ("Keep_Track_RGB", "Keep_Track"), ("ToMP50_RGB", "ToMP50"),
               ("ToMP50_RGB_train", "ToMP50_train"))
T0 = time.time()
warnings.filterwarnings("ignore", category=RuntimeWarning)


def log(m: str) -> None:
    print(f"[{time.time() - T0:7.1f}s] {m}", flush=True)


# ----------------------------------------------------------------------------------------------------- parsing
def parse_rows(text: str, ncol: int = 4) -> np.ndarray:
    rows = []
    for ln in text.replace("\r", "").split("\n"):
        ln = ln.strip()
        if not ln:
            continue
        parts = ln.replace(",", " ").replace("\t", " ").split()
        v = []
        for p in parts[:ncol]:
            try:
                v.append(float(p))
            except ValueError:
                v.append(np.nan)
        v += [np.nan] * (ncol - len(v))
        rows.append(v)
    return np.asarray(rows, dtype=np.float64).reshape(-1, ncol)


def parse_vals(text: str) -> np.ndarray:
    return parse_rows(text, 1)[:, 0]


def rd(p: str) -> str:
    with open(p, "r", errors="replace") as f:
        return f.read()


def lines(p_or_text: str, is_text: bool = False) -> List[str]:
    t = p_or_text if is_text else rd(p_or_text)
    return [x.strip() for x in t.replace("\r", "").split("\n") if x.strip()]


# ----------------------------------------------------------------------------------------------------- loaders
def load_visevent(vz: zipfile.ZipFile) -> Dict:
    seqs = sorted(set(lines(VE + "/VisEvent_testing_subset.txt")) &
                  {f[:-4] for f in os.listdir(VE + "/annos/gt_rect") if f.endswith(".txt")})
    cml = set(lines(VE + "/VisEvent_test_CM_sequences.txt"))
    D = dict(name="visevent", seqs=seqs, gt={}, present={}, att={}, cm={}, trk={"CRSOT-Ours": {}}, dims=DAVIS)
    names = set(vz.namelist())
    for s in seqs:
        g = parse_rows(rd(f"{VE}/annos/gt_rect/{s}.txt"))
        a = parse_vals(rd(f"{VE}/annos/absent/{s}.txt"))
        D["gt"][s], D["present"][s] = g, (a[:len(g)] != 1)
        D["att"][s] = parse_vals(rd(f"{VE}/annos/att/{s}.txt"))[:17]
        D["cm"][s] = s in cml
        m = f"visevent-coesot-results/Ours_visevent_tracking_result/{s}.txt"
        if m in names:
            D["trk"]["CRSOT-Ours"][s] = parse_rows(vz.read(m).decode(errors="replace"))
    D["cm_list_n"] = len(cml)
    return D


def load_coesot(vz: zipfile.ZipFile) -> Dict:
    root = COT + "/annos/coesot_anno"
    ondisk = {d for d in os.listdir(root) if os.path.isdir(os.path.join(root, d))}
    official = lines(COT + "/sequence_evaluation_config/COESOT_testing_subset.txt")
    seqs = sorted(set(official) & ondisk)
    cml = set(lines(COR + "/COESOT_test_CM_sequences.txt"))
    D = dict(name="coesot", seqs=seqs, gt={}, present={}, att={}, cm={}, trk={"CRSOT-Ours": {}}, dims=DAVIS,
             excluded_not_in_official_list=sorted(ondisk - set(official)),
             official_missing_on_disk=sorted(set(official) - ondisk))
    names = set(vz.namelist())
    for s in seqs:
        g = parse_rows(rd(f"{root}/{s}/groundtruth.txt"))
        a = parse_vals(rd(f"{root}/{s}/absent.txt"))
        D["gt"][s], D["present"][s] = g, (a[:len(g)] == 1)
        p = f"{COT}/annos/att/{s}.txt"
        D["att"][s] = parse_vals(rd(p))[:17] if os.path.exists(p) else np.full(17, np.nan)
        D["cm"][s] = s in cml
        m = f"visevent-coesot-results/Ours_coesot_tracking_result/{s}.txt"
        if m in names:
            D["trk"]["CRSOT-Ours"][s] = parse_rows(vz.read(m).decode(errors="replace"))
    D["cm_list_n"] = len(cml)
    return D


def crsot_source(s: str) -> str:
    if s.startswith(("zurich_city", "interlaken", "thun")):
        return "dsec_driving"
    toks = s.split("-")
    if "ego" in toks:
        return "static_ego" if "static" in toks else "ego"
    if "shake" in toks:
        return "shake"
    return "other"


def load_crsot(cz: zipfile.ZipFile, max_trk: int) -> Dict:
    base = "CRSOT_Evaluation/"
    names = set(cz.namelist())
    seqs = lines(cz.read(base + "sequence_evaluation_config/crsot_test_name.txt").decode(errors="replace"), True)
    seqs = [s for s in seqs if base + f"annos_crsot/{s}.txt" in names]
    tdirs = sorted({n.split("/")[2] for n in names if n.startswith(base + "tracking_results/") and
                    n.count("/") >= 3 and n.split("/")[2].endswith("_tracking_result")})
    tn = [t[:-len("_tracking_result")] for t in tdirs]
    if max_trk > 0:
        keep = ["Ours"] + [t for t in tn if t != "Ours"]
        tn = keep[:max_trk]
    D = dict(name="crsot", seqs=seqs, gt={}, present={}, att={}, cm={}, trk={t: {} for t in tn}, dims=None,
             source={})
    for s in seqs:
        g = parse_rows(cz.read(base + f"annos_crsot/{s}.txt").decode(errors="replace"))
        a = parse_vals(cz.read(base + f"annos_crsot/absent/{s}.txt").decode(errors="replace"))
        D["gt"][s], D["present"][s] = g, (a[:len(g)] == 1)
        D["att"][s] = parse_vals(cz.read(base + f"annos_crsot/att/{s}.txt").decode(errors="replace"))[:17]
        D["cm"][s] = bool(D["att"][s][0] > 0)
        D["source"][s] = crsot_source(s)
        for t in tn:
            m = base + f"tracking_results/{t}_tracking_result/{s}.txt"
            if m in names:
                D["trk"][t][s] = parse_rows(cz.read(m).decode(errors="replace"))
    return D


# ----------------------------------------------------------------------------------------------------- per frame
def iou_off(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    """Official calc_rect_int (+1 pixel convention), xywh rows."""
    rA, tA = A[:, 0] + A[:, 2] - 1, A[:, 1] + A[:, 3] - 1
    rB, tB = B[:, 0] + B[:, 2] - 1, B[:, 1] + B[:, 3] - 1
    iw = np.maximum(0, np.minimum(rA, rB) - np.maximum(A[:, 0], B[:, 0]) + 1)
    ih = np.maximum(0, np.minimum(tA, tB) - np.maximum(A[:, 1], B[:, 1]) + 1)
    inter = iw * ih
    with np.errstate(invalid="ignore", divide="ignore"):
        o = inter / (A[:, 2] * A[:, 3] + B[:, 2] * B[:, 3] - inter)
    return np.nan_to_num(o, nan=0.0, posinf=0.0, neginf=0.0)


def prep_res(res: np.ndarray, gt: np.ndarray, align: str) -> Tuple[np.ndarray, int]:
    N = len(gt)
    R = res[1:N + 1] if align == "shift" else res[:N]
    pad = N - len(R)
    if pad > 0:
        R = np.vstack([R, np.repeat(R[-1:] if len(R) else gt[:1], pad, 0)])
    R = R.copy()
    R[0] = gt[0]
    bad = ~np.isfinite(R).all(1) | (R[:, 2] <= 0) | (R[:, 3] <= 0)
    bad[0] = False
    if bad.any():
        ix = np.where(bad, 0, np.arange(N))
        R = R[np.maximum.accumulate(ix)]
    return R, max(pad, 0)


def valid_gt(gt: np.ndarray, present: np.ndarray) -> np.ndarray:
    n = min(len(gt), len(present))
    v = np.zeros(len(gt), bool)
    g = gt[:n]
    v[:n] = present[:n] & np.isfinite(g).all(1) & (g[:, 2] > 0) & (g[:, 3] > 0)
    return v


def eval_mask(valid: np.ndarray) -> np.ndarray:
    v = valid.copy()
    v[0] = False
    return v


def mean_iou(R: np.ndarray, gt: np.ndarray, valid: np.ndarray) -> Tuple[float, int]:
    v = eval_mask(valid)
    return float(iou_off(R[v], gt[v]).sum()), int(v.sum())


def bin_of(x: np.ndarray, edges) -> np.ndarray:
    return np.clip(np.searchsorted(np.asarray(edges[1:-1]), x, side="right"), 0, len(edges) - 2)


def centres(B: np.ndarray) -> np.ndarray:
    return np.c_[B[:, 0] + (B[:, 2] - 1) / 2, B[:, 1] + (B[:, 3] - 1) / 2]


def seq_frames(gt: np.ndarray, valid: np.ndarray, R: np.ndarray, qedges, dims=None,
               null_pools: Optional[Dict[str, np.ndarray]] = None, rng=None) -> Dict:
    """All per-sequence sums for one tracker on one sequence."""
    N = len(gt)
    nq, nb = len(qedges) - 1, len(ABS_EDGES) - 1
    o: Dict[str, float] = {}
    iou_all = iou_off(R, gt)
    cg, cr = centres(gt), centres(R)
    err_all = np.sqrt(((cg - cr) ** 2).sum(1))
    wh = np.clip(gt[:, 2:4], 1e-9, None)
    nerr_all = np.sqrt((((cr - cg) / wh) ** 2).sum(1))
    size_all = np.sqrt(np.clip(gt[:, 2] * gt[:, 3], 0, None))
    # official SR / PR (frame 1 counted as the GT, absent removed, denominator = all frames)
    succ_off = (iou_all[valid][:, None] > THR).mean(1)
    o["sroff"] = float(succ_off.sum() / N)
    o["proff"] = float((err_all[valid] <= 20).sum() / N)
    ev = eval_mask(valid)
    idx = np.nonzero(ev)[0]
    n = len(idx)
    o["n"] = float(n)
    o["has"] = float(n > 0)
    o["one"] = 1.0
    o["nall"] = float(N)
    iou, err, s, ne = iou_all[idx], err_all[idx], size_all[idx], nerr_all[idx]
    o["logsize"] = float(np.log(max(np.median(s), 1e-3))) if n else 0.0
    succ = (iou[:, None] > THR).mean(1) if n else np.zeros(0)
    nps = (ne[:, None] <= NPT).mean(1) if n else np.zeros(0)
    prec = (err <= 20).astype(float)
    fail = iou < FAIL
    loss = np.clip(SMAX - succ, 0, None)
    q, b = bin_of(s, qedges), bin_of(s, ABS_EDGES)
    # lagged size: median GT size over the previous LAG evaluated frames (init box for the first)
    if n:
        pad = np.r_[np.full(LAG, np.nan), s]
        ls = np.nanmedian(sliding_window_view(pad, LAG)[:n], 1)
        ls = np.where(np.isfinite(ls), ls, size_all[0])
    else:
        ls = np.zeros(0)
    lq, lb = bin_of(ls, qedges), bin_of(ls, ABS_EDGES)
    if dims is not None and n:
        Wd, Hd = dims
        g_ = gt[idx]
        border = (g_[:, 0] <= 1) | (g_[:, 1] <= 1) | (g_[:, 0] + g_[:, 2] >= Wd - 1) | (g_[:, 1] + g_[:, 3] >= Hd - 1)
    else:
        border = np.zeros(n, bool)
    o["border_frames"] = float(border.sum())
    # mechanical null: GT shifted by the group's empirical pixel centre offsets
    nulls = {}
    if null_pools:
        G_ = gt[idx]
        for tag, pool in null_pools.items():
            if pool is None or len(pool) == 0 or n == 0:
                nulls[tag] = (np.zeros(n), np.zeros(n))
                continue
            j = rng.integers(0, len(pool), size=(NULL_M, n))
            sn = np.zeros(n)
            fn = np.zeros(n)
            for m_ in range(NULL_M):
                Bx = G_.copy()
                Bx[:, :2] += pool[j[m_]]
                io = iou_off(Bx, G_)
                sn += (io[:, None] > THR).mean(1)
                fn += io < FAIL
            nulls[tag] = (sn / NULL_M, fn / NULL_M)
    o["succ"], o["prec"], o["fail"], o["nps"] = float(succ.sum()), float(prec.sum()), float(fail.sum()), float(nps.sum())
    o["mean_iou"] = float(iou.sum())
    o["loss_tot"] = float(loss.sum())
    for tag, (sn, fn) in nulls.items():
        o[f"succn_{tag}"], o[f"failn_{tag}"] = float(sn.sum()), float(fn.sum())
    for pre, bins, K in (("q", q, nq), ("b", b, nb)):
        for k in range(K):
            m = bins == k
            o[f"n_{pre}{k}"], o[f"succ_{pre}{k}"] = float(m.sum()), float(succ[m].sum())
            o[f"prec_{pre}{k}"], o[f"fail_{pre}{k}"] = float(prec[m].sum()), float(fail[m].sum())
            o[f"nps_{pre}{k}"] = float(nps[m].sum())
            for tag, (sn, fn) in nulls.items():
                o[f"succn_{tag}_{pre}{k}"], o[f"failn_{tag}_{pre}{k}"] = float(sn[m].sum()), float(fn[m].sum())
    # gaps: runs of frames (t >= 1) without a valid GT box
    gf = ~valid
    gf[0] = False
    d = np.diff(np.r_[0, gf.astype(np.int8), 0])
    rs, re = np.nonzero(d == 1)[0], np.nonzero(d == -1)[0]
    keep = re < N                                   # gaps that end inside the sequence
    rs, re = rs[keep], re[keep]
    glen = re - rs
    if len(re) and n:
        gpos = np.searchsorted(idx, re)             # position of each gap end in the evaluated list
        posr = np.searchsorted(re, idx, side="right") - 1
        rank = np.where(posr >= 0, np.arange(n) - gpos[np.maximum(posr, 0)], 10 ** 9)
    else:
        rank = np.full(n, 10 ** 9)
    prev_on = np.r_[True, iou[:-1] >= FAIL] if n else np.zeros(0, bool)
    onset = prev_on & fail
    run_id = np.cumsum(onset)                       # failure frame -> its run (1-based)
    on_ix = np.nonzero(onset)[0]
    o["risk"], o["onset"] = float(prev_on.sum()), float(onset.sum())
    o["n_runs"] = float(len(on_ix))
    nb_ = ~border
    for pre, bins, K in (("q", q, nq), ("b", b, nb), ("lq", lq, nq), ("lb", lb, nb)):
        for k in range(K):
            m = bins == k
            o[f"risk_{pre}{k}"], o[f"onset_{pre}{k}"] = float((prev_on & m).sum()), float((onset & m).sum())
            if pre == "lq":
                o[f"risk_lqb{k}"] = float((prev_on & m & nb_).sum())
                o[f"onset_lqb{k}"] = float((onset & m & nb_).sum())
    fr = run_id[fail] - 1 if n else np.zeros(0, int)
    small_on = (q[on_ix] == 0)
    small_on_lag = (lq[on_ix] == 0)
    o["fpool_small"] = float(small_on[fr].sum()) if len(on_ix) else 0.0
    o["loss_small"] = float(loss[fail][small_on[fr]].sum()) if len(on_ix) else 0.0
    o["loss_small_lag"] = float(loss[fail][small_on_lag[fr]].sum()) if len(on_ix) else 0.0
    o["loss_fail"] = float(loss[fail].sum())
    r0 = rank == 0
    o["risk_r0"], o["onset_r0"] = float((prev_on & r0).sum()), float((onset & r0).sum())
    for W in WINS:
        post = rank < W
        p1 = post & (rank >= 1)
        o[f"post{W}"] = float(post.sum())
        o[f"succ_post{W}"] = float(succ[post].sum())
        o[f"risk_post{W}"] = float((prev_on & post).sum())
        o[f"onset_post{W}"] = float((onset & post).sum())
        o[f"risk_p1_{W}"] = float((prev_on & p1).sum())
        o[f"onset_p1_{W}"] = float((onset & p1).sum())
        gp_on = post[on_ix]
        o[f"fpool_gap{W}"] = float(gp_on[fr].sum()) if len(on_ix) else 0.0
        o[f"loss_gap{W}"] = float(loss[fail][gp_on[fr]].sum()) if len(on_ix) else 0.0
        both = gp_on & small_on_lag
        o[f"loss_gapsmall{W}"] = float(loss[fail][both[fr]].sum()) if len(on_ix) else 0.0
    # gap ends: was the tracker on before, and is it on after?
    o["n_gaps"] = float(len(re))
    o["gap_frames"] = float(glen.sum())
    gap_on = reac0 = reac10 = pre_q0 = 0
    gl = {k: [0, 0] for k in range(len(GLEN))}
    for g_s, g_e, L in zip(rs, re, glen):
        pe = int(np.searchsorted(idx, g_e))
        if pe >= n or idx[pe] != g_e:
            continue
        pb = pe - 1
        on_b = True if pb < 0 else bool(iou[pb] >= FAIL)
        qb = bin_of(np.array([size_all[0] if pb < 0 else ls[pb]]), qedges)[0]
        pre_q0 += int(qb == 0)
        if not on_b:
            continue
        gap_on += 1
        rr = bool(iou[pe] >= FAIL)
        reac0 += int(rr)
        reac10 += int((iou[pe:pe + 10] >= FAIL).any())
        for k, (lo, hi) in enumerate(GLEN):
            if lo <= L <= hi:
                gl[k][0] += 1
                gl[k][1] += int(rr)
    o["gap_on"], o["reac0"], o["reac10"], o["gap_pre_q0"] = float(gap_on), float(reac0), float(reac10), float(pre_q0)
    for k in range(len(GLEN)):
        o[f"gap_on_L{k}"], o[f"reac0_L{k}"] = float(gl[k][0]), float(gl[k][1])
    o["_onsets"] = (np.c_[idx[on_ix], s[on_ix], q[on_ix], np.minimum(rank[on_ix], 10 ** 6), ls[on_ix], lq[on_ix],
                          border[on_ix]].astype(np.float64) if n else np.zeros((0, 7)))
    o["_offsets"] = (cr - cg)[idx] if n else np.zeros((0, 2))
    return o


# ----------------------------------------------------------------------------------------------------- bootstrap
def strat_weights(strata: np.ndarray, B: int, rng) -> np.ndarray:
    n = len(strata)
    W = np.zeros((B + 1, n))
    W[0] = 1.0
    for v in np.unique(strata):
        ix = np.nonzero(strata == v)[0]
        W[1:, ix] = rng.multinomial(len(ix), np.full(len(ix), 1.0 / len(ix)), size=B)
    return W


def pk(a, nd: int = 4) -> Dict:
    a = np.asarray(a, dtype=np.float64)
    est = a[0]
    bs = a[1:][np.isfinite(a[1:])]
    out = {"est": None if not np.isfinite(est) else round(float(est), nd)}
    if len(bs) >= 20:
        out["ci"] = [round(float(np.percentile(bs, 2.5)), nd), round(float(np.percentile(bs, 97.5)), nd)]
    return out


def dv(a, b):
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.asarray(a, float) / np.asarray(b, float)


class Agg:
    def __init__(self, Q: Dict[str, np.ndarray], W: np.ndarray):
        self.Q, self.W = Q, W

    def _a(self, x):
        return self.Q[x] if isinstance(x, str) else np.asarray(x, float)

    def s(self, name, mask) -> np.ndarray:
        """Frame-pooled sum."""
        return self.W @ (self._a(name) * mask)

    def sw(self, num, den, mask, kmin: float = 1) -> np.ndarray:
        """Sequence-weighted mean of per-sequence ratios num/den over sequences with den >= kmin."""
        d = self._a(den)
        e = (d >= kmin).astype(float) * mask
        r = np.where(d > 0, self._a(num) / np.maximum(d, 1e-12), 0.0)
        return dv(self.W @ (r * e), self.W @ e)

    def nseq(self, den, mask, kmin: float = 1) -> int:
        return int(((self._a(den) >= kmin) * mask).sum())


def wls_boot(y: np.ndarray, X: np.ndarray, cols: List[str], ok: np.ndarray, W: np.ndarray) -> Dict:
    """Weighted least squares per bootstrap row (multinomial sequence weights); returns coefficient intervals."""
    ok = ok & np.isfinite(y) & np.isfinite(X).all(1)
    Xr, yr = X[ok], y[ok]
    if len(yr) < 8:
        return {"error": "too few sequences", "n": int(len(yr))}
    keep = [0] + [j for j in range(1, Xr.shape[1]) if np.ptp(Xr[:, j]) > 0]
    Xr = Xr[:, keep]
    names = [cols[j] for j in keep]
    Wr = W[:, ok]
    betas = np.full((W.shape[0], len(keep)), np.nan)
    for i in range(W.shape[0]):
        w = np.sqrt(Wr[i])
        if (Wr[i] > 0).sum() <= len(keep):
            continue
        try:
            betas[i] = np.linalg.lstsq(Xr * w[:, None], yr * w, rcond=None)[0]
        except np.linalg.LinAlgError:
            pass
    out = {"n_seq": int(len(yr)), "dropped_constant": [cols[j] for j in range(1, X.shape[1]) if j not in keep]}
    for j, nm in enumerate(names):
        if nm != "const":
            out[nm] = pk(betas[:, j])
    return out


def mh_ratio(Q: Dict[str, np.ndarray], W: np.ndarray, mask: np.ndarray, win: int) -> Tuple[np.ndarray, int]:
    """Within-sequence Mantel-Haenszel hazard ratio: ranks 1..win-1 after a gap vs ranks >= win."""
    a, n1 = Q[f"onset_p1_{win}"], Q[f"risk_p1_{win}"]
    b, n0 = Q["onset"] - Q[f"onset_post{win}"], Q["risk"] - Q[f"risk_post{win}"]
    N = n1 + n0
    ok = (n1 > 0) & (n0 > 0)
    num = np.where(ok, a * n0 / np.maximum(N, 1), 0.0)
    den = np.where(ok, b * n1 / np.maximum(N, 1), 0.0)
    return dv(W @ (num * mask), W @ (den * mask)), int((ok * mask).sum())


def analyse(Q: Dict[str, np.ndarray], grp: np.ndarray, att: np.ndarray, init_t: np.ndarray, W: np.ndarray,
            nq: int, ntag: str, gname: str) -> Dict:
    A = Agg(Q, W)
    s, sw = A.s, A.sw
    ones = np.ones(len(grp))
    G = {"all": ones, "cm": grp.astype(float), "non": 1.0 - grp}
    out: Dict = {"group_var": gname, "note": "'cm' = group_var 1, 'non' = group_var 0; primary numbers sequence-weighted",
                 "n_seq": {g: int((m * Q["has"]).sum()) for g, m in G.items()},
                 "n_frames": {g: int((m * Q["n"]).sum()) for g, m in G.items()}}
    # ---- headline
    H, R = {}, {}
    for g, m in G.items():
        R[g] = dict(sr=sw("succ", "n", m), pr=sw("prec", "n", m), npr=sw("nps", "n", m), fail=sw("fail", "n", m),
                    hazard=sw("onset", "risk", m, KMIN),
                    sr_official=dv(s("sroff", m), s("one", m)), pr_official=dv(s("proff", m), s("one", m)),
                    sr_pooled=dv(s("succ", m), s("n", m)), npr_pooled=dv(s("nps", m), s("n", m)),
                    fail_pooled=dv(s("fail", m), s("n", m)), hazard_pooled=dv(s("onset", m), s("risk", m)))
        H[g] = {k: pk(v) for k, v in R[g].items()}
    H["cm_minus_non"] = {k: pk(R["cm"][k] - R["non"][k]) for k in R["cm"]}
    out["headline"] = H
    # ---- P1 size
    P1: Dict = {"quartile": {}, "abs": {}}
    sq = {}
    for g, m in G.items():
        P1["quartile"][g], P1["abs"][g] = [], []
        for pre, K, store in (("q", nq, True), ("b", len(ABS_EDGES) - 1, False)):
            lpre = "l" + pre
            for k in range(K):
                nk = f"n_{pre}{k}"
                v = dict(sr=sw(f"succ_{pre}{k}", nk, m, KMIN), npr=sw(f"nps_{pre}{k}", nk, m, KMIN),
                         pr=sw(f"prec_{pre}{k}", nk, m, KMIN), fail=sw(f"fail_{pre}{k}", nk, m, KMIN),
                         hz_lag=sw(f"onset_{lpre}{k}", f"risk_{lpre}{k}", m, KMIN),
                         hz_cur=sw(f"onset_{pre}{k}", f"risk_{pre}{k}", m, KMIN),
                         sr_null=sw(f"succn_{ntag}_{pre}{k}", nk, m, KMIN),
                         fail_null=sw(f"failn_{ntag}_{pre}{k}", nk, m, KMIN),
                         sr_pooled=dv(s(f"succ_{pre}{k}", m), s(nk, m)),
                         hz_lag_pooled=dv(s(f"onset_{lpre}{k}", m), s(f"risk_{lpre}{k}", m)))
                if pre == "q":
                    v["hz_lag_noborder"] = sw(f"onset_lqb{k}", f"risk_lqb{k}", m, KMIN)
                    sq[(g, k)] = v
                row = dict(n_frames=int(s(nk, m)[0]), n_seq=A.nseq(nk, m, KMIN),
                           frame_share=pk(dv(s(nk, m), s("n", m))), **{kk: pk(vv) for kk, vv in v.items()})
                if pre == "q":
                    P1["quartile"][g].append(row)
                else:
                    row["bin"] = [ABS_EDGES[k], ABS_EDGES[k + 1]]
                    P1["abs"][g].append(row)
    mets = ("sr", "npr", "pr", "fail", "hz_lag", "hz_lag_noborder", "hz_cur", "sr_null", "fail_null", "sr_pooled")
    P1["cm_minus_non_by_quartile"] = [{mt: pk(sq[("cm", k)][mt] - sq[("non", k)][mt]) for mt in mets}
                                      for k in range(nq)]
    wq = np.array([Q[f"n_q{k}"].sum() for k in range(nq)], float)
    wq = wq / max(wq.sum(), 1)
    std = {mt: sum(wq[k] * (sq[("cm", k)][mt] - sq[("non", k)][mt]) for k in range(nq))
           for mt in ("sr", "npr", "fail", "sr_pooled")}
    P1["cm_effect_size_standardised"] = dict(
        sr=pk(std["sr"]), npr=pk(std["npr"]), fail=pk(std["fail"]), raw_sr=pk(R["cm"]["sr"] - R["non"]["sr"]),
        raw_npr=pk(R["cm"]["npr"] - R["non"]["npr"]),
        share_explained_by_size_sr=pk(1 - dv(std["sr"], R["cm"]["sr"] - R["non"]["sr"])),
        sr_pooled=pk(std["sr_pooled"]), raw_sr_pooled=pk(R["cm"]["sr_pooled"] - R["non"]["sr_pooled"]),
        note="sequence-weighted per quartile (>= 10 frames), quartiles weighted by frame share")
    lo, hi = 0, nq - 1

    def sml(g, mt):
        return sq[(g, lo)][mt] - sq[(g, hi)][mt]
    P1["small_minus_large"] = {g: dict(sr=pk(sml(g, "sr")), npr=pk(sml(g, "npr")), pr=pk(sml(g, "pr")),
                                       fail=pk(sml(g, "fail")), hz_lag=pk(sml(g, "hz_lag")),
                                       hz_lag_noborder=pk(sml(g, "hz_lag_noborder")), hz_cur=pk(sml(g, "hz_cur")),
                                       sr_null=pk(sml(g, "sr_null")),
                                       sr_obs_minus_null=pk(sml(g, "sr") - sml(g, "sr_null")),
                                       fail_null=pk(sml(g, "fail_null")),
                                       fail_obs_minus_null=pk(sml(g, "fail") - sml(g, "fail_null")),
                                       sr_pooled=pk(sml(g, "sr_pooled"))) for g in G}

    def did(mt):
        return sml("cm", mt) - sml("non", mt)
    P1["did_small_large_x_cm"] = dict(
        sr=pk(did("sr")), npr=pk(did("npr")), fail=pk(did("fail")), hz_lag=pk(did("hz_lag")),
        hz_lag_noborder=pk(did("hz_lag_noborder")),
        sr_null=pk(did("sr_null")), sr_obs_minus_null=pk(did("sr") - did("sr_null")),
        fail_null=pk(did("fail_null")), fail_obs_minus_null=pk(did("fail") - did("fail_null")),
        sr_pooled=pk(did("sr_pooled")),
        note="negative SR/NPR or positive fail/hazard = small objects suffer more in group 1; the null is what the "
             "group's pixel centre errors alone produce on the IoU scale")
    it = {}
    rows = []
    for k in range(3):
        mk = (init_t == k).astype(float)
        it[k] = {g: sw("succ", "n", m * mk) for g, m in G.items() if g != "all"}
        rows.append(dict(tertile=k, n_cm=int((grp * mk * Q["has"]).sum()), n_non=int(((1 - grp) * mk * Q["has"]).sum()),
                         sr_cm=pk(it[k]["cm"]), sr_non=pk(it[k]["non"]), diff=pk(it[k]["cm"] - it[k]["non"])))
    wt = np.array([(init_t == k).sum() for k in range(3)], float)
    wt = wt / max(wt.sum(), 1)
    P1["init_tertile"] = dict(rows=rows, cm_effect_standardised=pk(sum(wt[k] * (it[k]["cm"] - it[k]["non"])
                                                                       for k in range(3))))
    out["P1_size"] = P1
    # ---- attribute crosses (sequence-mean SR)
    X = {}
    for a in CROSS:
        if not np.isfinite(att[:, AIX[a]]).any():
            continue
        f = (att[:, AIX[a]] > 0).astype(float)
        cell = {}
        for cg_, cmask in (("cm", grp), ("non", 1.0 - grp)):
            for ag, amask in ((a, f), ("no" + a, 1 - f)):
                cell[(cg_, ag)] = sw("succ", "n", cmask * amask)
        X[a] = dict(n={f"{c}_{x}": int((mc * mx * Q["has"]).sum()) for c, mc in (("cm", grp), ("non", 1 - grp))
                       for x, mx in ((a, f), ("no" + a, 1 - f))},
                    sr={f"{c}_{x}": pk(cell[(c, x)]) for c in ("cm", "non") for x in (a, "no" + a)},
                    cm_effect_with=pk(cell[("cm", a)] - cell[("non", a)]),
                    cm_effect_without=pk(cell[("cm", "no" + a)] - cell[("non", "no" + a)]),
                    interaction=pk((cell[("cm", a)] - cell[("non", a)]) - (cell[("cm", "no" + a)] - cell[("non", "no" + a)])))
    out["cm_x_attribute"] = X
    # ---- confounding: sequence regression + OV = FOC = 0 restriction
    attz = np.nan_to_num(att, nan=0.0)
    cols = ["const", "group", "log_size"] + list(REG_ATT)
    lsz = Q["logsize"] - (np.median(Q["logsize"][Q["has"] > 0]) if (Q["has"] > 0).any() else 0.0)
    Xm = np.column_stack([ones, grp, lsz] + [(attz[:, AIX[a]] > 0).astype(float) for a in REG_ATT])
    okr = Q["has"] > 0
    ys = dict(sr=dv(Q["succ"], Q["n"]), npr=dv(Q["nps"], Q["n"]), fail=dv(Q["fail"], Q["n"]),
              gaps_per_1000=1000 * dv(Q["n_gaps"], Q["n"]))
    out["regression"] = {k: wls_boot(y, Xm, cols, okr, W) for k, y in ys.items()}
    out["regression"]["att_missing_seqs"] = int((~np.isfinite(att[:, [AIX[a] for a in REG_ATT]])).any(1).sum())
    m0 = ((attz[:, AIX["OV"]] == 0) & (attz[:, AIX["FOC"]] == 0)).astype(float)
    rg = {}
    for g, m in (("cm", grp), ("non", 1 - grp)):
        rg[g] = dict(sr=sw("succ", "n", m * m0), gaps=1000 * sw("n_gaps", "n", m * m0), npr=sw("nps", "n", m * m0))
    out["restricted_OV0_FOC0"] = dict(
        n_cm=int((grp * m0 * Q["has"]).sum()), n_non=int(((1 - grp) * m0 * Q["has"]).sum()),
        sr_cm=pk(rg["cm"]["sr"]), sr_non=pk(rg["non"]["sr"]), sr_diff=pk(rg["cm"]["sr"] - rg["non"]["sr"]),
        npr_diff=pk(rg["cm"]["npr"] - rg["non"]["npr"]),
        gaps_per_1000_cm=pk(rg["cm"]["gaps"]), gaps_per_1000_non=pk(rg["non"]["gaps"]),
        gaps_per_1000_diff=pk(rg["cm"]["gaps"] - rg["non"]["gaps"]))
    # ---- P3 gaps
    P3: Dict = {}
    for g, m in G.items():
        d: Dict = dict(gaps_per_1000_frames=pk(1000 * sw("n_gaps", "n", m)),
                       gaps_per_1000_frames_pooled=pk(1000 * dv(s("n_gaps", m), s("n", m))),
                       share_seqs_with_gap=pk(sw((Q["n_gaps"] > 0).astype(float), "has", m)),
                       gap_frame_share=pk(sw("gap_frames", Q["gap_frames"] + Q["n"], m)),
                       n_gaps=int(s("n_gaps", m)[0]), n_gaps_tracker_on_before=int(s("gap_on", m)[0]),
                       reacquired_at_gap_end=pk(dv(s("reac0", m), s("gap_on", m))),
                       reacquisition_failure_rank0=pk(1 - dv(s("reac0", m), s("gap_on", m))),
                       reacquired_within_10=pk(dv(s("reac10", m), s("gap_on", m))),
                       hazard_rank0=pk(dv(s("onset_r0", m), s("risk_r0", m))),
                       pre_gap_box_small_share_lagged=pk(dv(s("gap_pre_q0", m), s("n_gaps", m))),
                       frame_small_share=pk(dv(s("n_q0", m), s("n", m))),
                       reacq_by_gap_len=[dict(L=list(GLEN[k]), n=int(s(f"gap_on_L{k}", m)[0]),
                                              reacq=pk(dv(s(f"reac0_L{k}", m), s(f"gap_on_L{k}", m))))
                                         for k in range(len(GLEN))],
                       pool_all_failures_dSR=pk(sw("loss_fail", "n", m)),
                       pool_small_onset_lag_dSR=pk(sw("loss_small_lag", "n", m)),
                       pool_small_onset_cur_dSR=pk(sw("loss_small", "n", m)),
                       total_headroom_dSR=pk(sw("loss_tot", "n", m)),
                       pool_all_failures_dSR_pooled=pk(dv(s("loss_fail", m), s("n", m))),
                       share_fail_frames_small_onset=pk(dv(s("fpool_small", m), s("fail", m))))
        for Wn in WINS:
            hp = dv(s(f"onset_p1_{Wn}", m), s(f"risk_p1_{Wn}", m))
            ho = dv(s("onset", m) - s(f"onset_post{Wn}", m), s("risk", m) - s(f"risk_post{Wn}", m))
            mh, nmh = mh_ratio(Q, W, m, Wn)
            d[f"W{Wn}"] = dict(hazard_post_gap_r1=pk(hp), hazard_other=pk(ho), hazard_ratio_pooled=pk(dv(hp, ho)),
                               hazard_ratio_MH=pk(mh), n_seq_MH=nmh,
                               share_onsets_post_gap_incl_r0=pk(dv(s(f"onset_post{Wn}", m), s("onset", m))),
                               share_risk_frames_post_gap_incl_r0=pk(dv(s(f"risk_post{Wn}", m), s("risk", m))),
                               share_fail_frames_gap_onset=pk(dv(s(f"fpool_gap{Wn}", m), s("fail", m))),
                               pool_gap_onset_dSR=pk(sw(f"loss_gap{Wn}", "n", m)),
                               pool_gap_onset_dSR_pooled=pk(dv(s(f"loss_gap{Wn}", m), s("n", m))),
                               pool_gap_and_small_dSR=pk(sw(f"loss_gapsmall{Wn}", "n", m)),
                               sr_post_gap=pk(dv(s(f"succ_post{Wn}", m), s(f"post{Wn}", m))),
                               sr_other=pk(dv(s("succ", m) - s(f"succ_post{Wn}", m), s("n", m) - s(f"post{Wn}", m))))
        P3[g] = d
    for Wn in WINS:
        hp = {g: dv(s(f"onset_p1_{Wn}", m), s(f"risk_p1_{Wn}", m)) for g, m in G.items()}
        mh = {g: mh_ratio(Q, W, m, Wn)[0] for g, m in G.items()}
        P3[f"cm_minus_non_W{Wn}"] = dict(
            hazard_post_gap_r1=pk(hp["cm"] - hp["non"]),
            log_MH_ratio_cm_over_non=pk(np.log(dv(mh["cm"], mh["non"]))),
            pool_gap_onset_dSR=pk(sw(f"loss_gap{Wn}", "n", G["cm"]) - sw(f"loss_gap{Wn}", "n", G["non"])))
    P3["cm_minus_non"] = dict(
        gaps_per_1000=pk(1000 * (sw("n_gaps", "n", G["cm"]) - sw("n_gaps", "n", G["non"]))),
        reacquired_at_gap_end=pk(dv(s("reac0", G["cm"]), s("gap_on", G["cm"])) -
                                 dv(s("reac0", G["non"]), s("gap_on", G["non"]))),
        pool_all_failures_dSR=pk(sw("loss_fail", "n", G["cm"]) - sw("loss_fail", "n", G["non"])))
    occ = {}
    for a in ("FOC", "POC", "OV"):
        f = (attz[:, AIX[a]] > 0).astype(float)
        occ[a] = {f"{g}_{x}": pk(dv(s("onset", m * mx), s("risk", m * mx))) for g, m in G.items()
                  for x, mx in ((a, f), ("no" + a, 1 - f))}
    P3["onset_hazard_by_occlusion_tag_pooled"] = occ
    out["P3_gaps"] = P3
    return out


# ----------------------------------------------------------------------------------------------------- driver
def pick(seqs: List[str], cm: Dict[str, bool], limit: int) -> List[str]:
    if limit <= 0 or limit >= len(seqs):
        return seqs
    a = [s for s in seqs if cm[s]]
    b = [s for s in seqs if not cm[s]]
    na = min(len(a), (limit + 1) // 2)
    nb = min(len(b), limit - na)

    def even(x, k):
        return [x[i] for i in np.linspace(0, len(x) - 1, k).round().astype(int)] if k > 0 else []
    return sorted(set(even(a, na) + even(b, nb)))


def med_size(D: Dict, valid: Dict, ss: List[str]):
    if not ss:
        return None
    v = np.concatenate([np.sqrt(D["gt"][s][valid[s]][:, 2] * D["gt"][s][valid[s]][:, 3]) for s in ss])
    return round(float(np.median(v)), 2) if len(v) else None


def groupings(D: Dict, seqs: List[str]) -> Tuple[Dict[str, np.ndarray], np.ndarray, str]:
    """Binary group variables to analyse, bootstrap strata, primary grouping."""
    cm = np.array([float(D["cm"][s]) for s in seqs])
    if D["name"] != "crsot":
        return {"cm": cm}, cm.astype(int), "cm"
    src = np.array([D["source"][s] for s in seqs])
    mov_src = np.isin(src, ("dsec_driving", "ego", "static_ego", "shake"))
    mov = ((cm > 0) | mov_src).astype(float)
    three = np.where(cm > 0, 0, np.where(mov_src, 1, 2))
    return {"mov": mov, "cm": cm}, three, "mov"


def run_dataset(D: Dict, limit: int, B: int, rng) -> Tuple[Dict, Dict]:
    seqs = pick(D["seqs"], D["cm"], limit)
    n = len(seqs)
    cm = np.array([float(D["cm"][s]) for s in seqs])
    att = np.array([np.r_[D["att"][s], np.full(17, np.nan)][:17] for s in seqs])
    valid = {s: valid_gt(D["gt"][s], D["present"][s]) for s in seqs}
    grps, strata, primary = groupings(D, seqs)
    # annotation checks
    chk = dict(n_seq=n, n_cm=int(cm.sum()), cm_list_vs_att_agree=None)
    a0 = att[:, 0]
    if np.isfinite(a0).all():
        chk["cm_list_vs_att_agree"] = float(np.mean((a0 > 0) == (cm > 0)))
    chk["att_missing_seqs"] = int((~np.isfinite(att[:, 0])).sum())
    len_mis = sum(len(D["gt"][s]) != len(D["present"][s]) for s in seqs)
    flagged_abs = sum(int((~D["present"][s][:len(D["gt"][s])]).sum()) for s in seqs)
    abs_with_box = sum(int(((~D["present"][s][:len(D["gt"][s])]) &
                            (D["gt"][s][:len(D["present"][s])][:, 2] > 0)).sum()) for s in seqs)
    pres_no_box = sum(int((D["present"][s][:len(D["gt"][s])] &
                           ~(D["gt"][s][:len(D["present"][s])][:, 2] > 0)).sum()) for s in seqs)
    tot = sum(len(D["gt"][s]) for s in seqs)
    no_eval = [s for s in seqs if eval_mask(valid[s]).sum() == 0]
    contra = [s for s in seqs if (~D["present"][s]).mean() > 0.9 and (D["gt"][s][:, 2] > 0).mean() > 0.9]
    chk.update(frames=tot, absent_flagged=flagged_abs, absent_flag_but_box=abs_with_box,
               present_flag_but_no_box=pres_no_box, gt_absent_len_mismatch=len_mis,
               valid_frames=int(sum(v.sum() for v in valid.values())),
               seqs_without_evaluated_frames=no_eval, seqs_absent_flags_contradict_boxes=contra)
    for k in ("excluded_not_in_official_list", "official_missing_on_disk"):
        if k in D:
            chk[k] = D[k]
    if D["name"] == "crsot":
        src = [D["source"][s] for s in seqs]
        chk["source_by_cm"] = {sname: dict(n=int(sum(x == sname for x in src)),
                                           n_cm=int(sum(D["cm"][s] for s, x in zip(seqs, src) if x == sname)))
                               for sname in ("dsec_driving", "ego", "static_ego", "shake", "other")}
        chk["three_groups"] = dict(cm_tagged=int((strata == 0).sum()), untagged_moving=int((strata == 1).sum()),
                                   untagged_other=int((strata == 2).sum()))
    dims_seq = {}
    if D.get("dims") is not None:
        beyond = 0
        for s in seqs:
            g = D["gt"][s][valid[s]]
            mx = (float((g[:, 0] + g[:, 2]).max()) if len(g) else 0, float((g[:, 1] + g[:, 3]).max()) if len(g) else 0)
            beyond += int(mx[0] > D["dims"][0] + 1 or mx[1] > D["dims"][1] + 1)
            dims_seq[s] = (max(D["dims"][0], mx[0]), max(D["dims"][1], mx[1]))
        chk["seqs_gt_beyond_346x260"] = beyond
    sizes = np.concatenate([np.sqrt(D["gt"][s][1:][valid[s][1:]][:, 2] * D["gt"][s][1:][valid[s][1:]][:, 3])
                            for s in seqs])
    qedges = (0.0,) + tuple(float(x) for x in np.percentile(sizes, [25, 50, 75])) + (1e9,)
    init = np.array([np.sqrt(max(D["gt"][s][0, 2] * D["gt"][s][0, 3], 0)) for s in seqs])
    te = np.percentile(init, [100 / 3, 200 / 3])
    init_t = np.searchsorted(te, init, side="right")
    chk.update(size_quartile_edges=[round(x, 2) for x in qedges[1:-1]], init_tertile_edges=[round(float(x), 2) for x in te],
               size_median_cm=med_size(D, valid, [s for s in seqs if D["cm"][s]]),
               size_median_non=med_size(D, valid, [s for s in seqs if not D["cm"][s]]))
    W = strat_weights(strata, B, rng)
    res, onsets = {}, {}
    for t, tr in D["trk"].items():
        cover = [s for s in seqs if s in tr]
        if len(cover) < max(5, 0.5 * n):
            log(f"{D['name']} {t}: only {len(cover)}/{n} sequences, skipped")
            continue
        lens = np.array([len(tr[s]) - len(D["gt"][s]) for s in cover])
        al = {}
        for align in (("trunc", "shift") if (lens >= 1).mean() > 0.5 else ("trunc",)):
            num = den = 0.0
            for s in cover:
                R, _ = prep_res(tr[s], D["gt"][s], align)
                a_, b_ = mean_iou(R, D["gt"][s], valid[s])
                num += a_
                den += b_
            al[align] = num / max(den, 1)
        best = max(al, key=al.get)
        # per-sequence alignment for sequences without the extra row (only when "shift" won globally)
        Rs, fb = {}, dict(n_seq_no_extra_row=0, chose_trunc=0, chose_shift=0)
        pads = 0
        for s in cover:
            R, p = prep_res(tr[s], D["gt"][s], best)
            if best == "shift" and len(tr[s]) < len(D["gt"][s]) + 1:
                fb["n_seq_no_extra_row"] += 1
                R2, p2 = prep_res(tr[s], D["gt"][s], "trunc")
                i1 = mean_iou(R, D["gt"][s], valid[s])
                i2 = mean_iou(R2, D["gt"][s], valid[s])
                if i2[0] > i1[0]:
                    R, p = R2, p2
                    fb["chose_trunc"] += 1
                else:
                    fb["chose_shift"] += 1
            Rs[s] = R
            pads += p
        # pooled pixel centre-offset distributions per group (for the mechanical null)
        offs = {}
        for s in cover:
            v = eval_mask(valid[s])
            offs[s] = (centres(Rs[s]) - centres(D["gt"][s]))[v]
        pools = {}
        for gn, gv in grps.items():
            for val in (0.0, 1.0):
                ss = [s for s, x in zip(seqs, gv) if x == val and s in offs]
                pools[(gn, val)] = np.vstack([offs[s] for s in ss]) if ss else np.zeros((0, 2))
        rows, ons = [], []
        nrng = np.random.default_rng(12345)
        for i, s in enumerate(seqs):
            if s in Rs:
                npools = {gn: pools[(gn, float(gv[i]))] for gn, gv in grps.items()}
                o = seq_frames(D["gt"][s], valid[s], Rs[s], qedges, dims_seq.get(s), npools, nrng)
                ons.append(np.c_[np.full(len(o["_onsets"]), i), o["_onsets"]])
            else:
                o = None
            rows.append(o)
        keys = [k for k in next(r for r in rows if r is not None) if not k.startswith("_")]
        Q = {k: np.array([r.get(k, 0.0) if r is not None else 0.0 for r in rows]) for k in keys}
        A = {gn: analyse(Q, gv, att, init_t, W, len(qedges) - 1, gn,
                         "CM tag" if gn == "cm" else "moving camera (CM tag OR DSEC/ego/shake source)")
             for gn, gv in grps.items()}
        out_t = dict(A[primary])
        out_t["by_grouping"] = {gn: A[gn] for gn in grps if gn != primary}
        if D["name"] == "crsot":
            out_t["three_groups"] = three_group_block(Q, strata, W)
        out_t["alignment"] = dict(used=best, mean_iou={k: round(v, 4) for k, v in al.items()},
                                  row_len_minus_gt={"min": int(lens.min()), "max": int(lens.max()),
                                                    "share_plus1": float((lens == 1).mean())},
                                  per_seq_fallback=fb, padded_rows=int(pads), n_covered=len(cover))
        out_t["border_frames"] = int(Q["border_frames"].sum())
        res[t] = out_t
        onsets[t] = np.vstack(ons) if ons else np.zeros((0, 8))
        h = out_t["headline"]
        log(f"{D['name']:8s} {t:22s} align={best} [{primary}] SR cm {h['cm']['sr']['est']} non {h['non']['sr']['est']} "
            f"| NPR cm {h['cm']['npr']['est']} non {h['non']['npr']['est']}")
    return dict(checks=chk, trackers=res, seqs=seqs, cm=cm.tolist(), primary_grouping=primary,
                strata=strata.tolist()), onsets


def three_group_block(Q: Dict[str, np.ndarray], strata: np.ndarray, W: np.ndarray) -> Dict:
    A = Agg(Q, W)
    names = ("cm_tagged", "untagged_moving", "untagged_other")
    v = {}
    out: Dict = {"note": "CRSOT: CM-tagged / untagged but moving by source (DSEC, -ego, -shake) / untagged other "
                         "(static candidate, not verified); sequence-weighted"}
    for i, nm in enumerate(names):
        m = (strata == i).astype(float)
        v[nm] = dict(sr=A.sw("succ", "n", m), npr=A.sw("nps", "n", m), fail=A.sw("fail", "n", m),
                     gaps_per_1000=1000 * A.sw("n_gaps", "n", m), hazard=A.sw("onset", "risk", m, KMIN))
        out[nm] = dict(n_seq=int((m * Q["has"]).sum()), **{k: pk(x) for k, x in v[nm].items()})
    for a, b in (("untagged_moving", "untagged_other"), ("cm_tagged", "untagged_other"),
                 ("cm_tagged", "untagged_moving")):
        out[f"{a}_minus_{b}"] = {k: pk(v[a][k] - v[b][k]) for k in v[a]}
    return out


def summarise(res: Dict, grouping: Optional[str] = None) -> Dict:
    """Across trackers of one dataset: how many show each effect with the interval excluding the reference."""
    def get(A):
        return A if grouping is None else A["by_grouping"].get(grouping, {})
    keys = {
        "cm_minus_non_sr": lambda A: A["headline"]["cm_minus_non"]["sr"],
        "cm_minus_non_npr": lambda A: A["headline"]["cm_minus_non"]["npr"],
        "cm_minus_non_fail": lambda A: A["headline"]["cm_minus_non"]["fail"],
        "regression_group_coef_sr": lambda A: A["regression"]["sr"].get("group", {}),
        "regression_group_coef_npr": lambda A: A["regression"]["npr"].get("group", {}),
        "regression_log_size_coef_npr": lambda A: A["regression"]["npr"].get("log_size", {}),
        "cm_effect_size_standardised_sr": lambda A: A["P1_size"]["cm_effect_size_standardised"]["sr"],
        "cm_effect_size_standardised_npr": lambda A: A["P1_size"]["cm_effect_size_standardised"]["npr"],
        "small_minus_large_sr_cm": lambda A: A["P1_size"]["small_minus_large"]["cm"]["sr"],
        "small_minus_large_sr_non": lambda A: A["P1_size"]["small_minus_large"]["non"]["sr"],
        "small_minus_large_npr_cm": lambda A: A["P1_size"]["small_minus_large"]["cm"]["npr"],
        "small_minus_large_npr_non": lambda A: A["P1_size"]["small_minus_large"]["non"]["npr"],
        "small_minus_large_sr_obs_minus_null_cm": lambda A: A["P1_size"]["small_minus_large"]["cm"]["sr_obs_minus_null"],
        "small_minus_large_sr_obs_minus_null_non": lambda A: A["P1_size"]["small_minus_large"]["non"]["sr_obs_minus_null"],
        "small_minus_large_hz_lag_cm": lambda A: A["P1_size"]["small_minus_large"]["cm"]["hz_lag"],
        "did_small_large_x_cm_sr": lambda A: A["P1_size"]["did_small_large_x_cm"]["sr"],
        "did_small_large_x_cm_npr": lambda A: A["P1_size"]["did_small_large_x_cm"]["npr"],
        "did_small_large_x_cm_sr_obs_minus_null": lambda A: A["P1_size"]["did_small_large_x_cm"]["sr_obs_minus_null"],
        "cm_x_FM_interaction": lambda A: A["cm_x_attribute"].get("FM", {}).get("interaction", {}),
        "hazard_ratio_MH_W30_all": lambda A: A["P3_gaps"]["all"]["W30"]["hazard_ratio_MH"],
        "hazard_ratio_pooled_W30_all": lambda A: A["P3_gaps"]["all"]["W30"]["hazard_ratio_pooled"],
        "reacq_failure_rank0_all": lambda A: A["P3_gaps"]["all"]["reacquisition_failure_rank0"],
        "cm_minus_non_gaps_per_1000": lambda A: A["P3_gaps"]["cm_minus_non"]["gaps_per_1000"],
        "regression_group_coef_gaps_per_1000": lambda A: A["regression"]["gaps_per_1000"].get("group", {}),
        "cm_minus_non_log_MH_W30": lambda A: A["P3_gaps"]["cm_minus_non_W30"]["log_MH_ratio_cm_over_non"],
        "cm_minus_non_reacq": lambda A: A["P3_gaps"]["cm_minus_non"]["reacquired_at_gap_end"],
        "pool_gap_onset_dSR_W30_all": lambda A: A["P3_gaps"]["all"]["W30"]["pool_gap_onset_dSR"],
        "pool_all_failures_dSR_all": lambda A: A["P3_gaps"]["all"]["pool_all_failures_dSR"],
    }
    out = {}
    for k, f in keys.items():
        neg = pos = span = 0
        ref = 1.0 if "ratio" in k and "log" not in k else 0.0
        ests = []
        for A0 in res.values():
            A = get(A0)
            if not A:
                continue
            try:
                v = f(A)
            except KeyError:
                continue
            if not v or v.get("est") is None:
                continue
            ests.append(v["est"])
            ci = v.get("ci")
            if ci is None:
                span += 1
            elif ci[1] < ref:
                neg += 1
            elif ci[0] > ref:
                pos += 1
            else:
                span += 1
        out[k] = dict(n=len(ests), reference=ref, ci_below_ref=neg, ci_above_ref=pos, ci_spans_ref=span,
                      median_est=float(np.median(ests)) if ests else None)
    return out


def rgb_vs_event(D: Dict, out: Dict, B: int, rng) -> Dict:
    """CRSOT: non-_RGB variant minus _RGB variant (modality of the non-_RGB variant not documented), paired by
    sequence; difference on group 1 minus group 0 for the moving variable and the CM tag."""
    seqs = out["seqs"]
    grps, strata, _ = groupings(D, seqs)
    W = strat_weights(strata, B, rng)
    res = {"note": "non-_RGB variant minus _RGB variant; modality of the non-_RGB variant is not documented"}
    for rgb, ev in RGB_E_PAIRS:
        if rgb not in D["trk"] or ev not in D["trk"]:
            continue
        both = [s for s in seqs if s in D["trk"][rgb] and s in D["trk"][ev]]
        if len(both) < 5:
            continue
        qedges = (0.0, 1e9)
        srd, has = np.zeros(len(seqs)), np.zeros(len(seqs))
        for i, s in enumerate(seqs):
            if s not in both:
                continue
            v = valid_gt(D["gt"][s], D["present"][s])
            sr, nn = [], 0
            for t in (rgb, ev):
                R, _ = prep_res(D["trk"][t][s], D["gt"][s], "trunc")
                o = seq_frames(D["gt"][s], v, R, qedges)
                sr.append(o["sr"] if "sr" in o else (o["succ"] / o["n"] if o["n"] else 0.0))
                nn = o["n"]
            if nn > 0:
                srd[i], has[i] = sr[1] - sr[0], 1.0
        r = dict(n=int(has.sum()), gain_all=pk(dv(W @ srd, W @ has)))
        for gn, gv in grps.items():
            c = dv(W @ (srd * gv), W @ (has * gv))
            nn_ = dv(W @ (srd * (1 - gv)), W @ (has * (1 - gv)))
            r[gn] = dict(gain_group1=pk(c), gain_group0=pk(nn_), did=pk(c - nn_))
        res[f"{ev}_minus_{rgb}"] = r
    return res


_MDT = {1: "i1", 2: "u1", 3: "i2", 4: "u2", 5: "i4", 6: "u4", 7: "f4", 9: "f8", 12: "i8", 13: "u8", 16: "u1"}


def _mat_elems(buf: bytes, pos: int, end: int):
    import struct
    import zlib
    while pos + 8 <= end:
        t, nb = struct.unpack_from("<II", buf, pos)
        if t >> 16:                                  # small data element
            yield t & 0xFFFF, buf[pos + 4:pos + 4 + (t >> 16)]
            pos += 8
            continue
        data = buf[pos + 8:pos + 8 + nb]
        pos += 8 + nb + (0 if t == 15 else (-nb) % 8)     # top-level compressed elements are not padded
        if t == 15:
            dd = zlib.decompress(data)
            yield from _mat_elems(dd, 0, len(dd))
        else:
            yield t, data


def _mat_matrix(data: bytes):
    import struct
    sub = list(_mat_elems(data, 0, len(data)))
    cls = struct.unpack_from("<I", sub[0][1], 0)[0] & 0xFF
    dims = tuple(np.frombuffer(sub[1][1], "<i4").tolist())
    name = sub[2][1].decode(errors="replace")
    if cls == 1:                                     # cell
        vals = [_mat_matrix(d)[1] for t, d in sub[3:] if t == 14]
        arr = np.empty(len(vals), object)
        arr[:] = vals
        return name, arr.reshape(dims, order="F")
    if cls == 4:                                     # char
        t, d = sub[3]
        return name, "".join(chr(c) for c in np.frombuffer(d, "<" + _MDT[t]))
    t, d = sub[3]
    return name, np.frombuffer(d, "<" + _MDT[t]).astype(np.float64).reshape(dims, order="F")


def loadmat5(path: str) -> Dict:
    """Minimal MATLAB v5 reader (numeric, char, cell; little endian; zlib-compressed elements)."""
    with open(path, "rb") as f:
        buf = f.read()
    if buf[126:128] != b"IM":
        raise ValueError("not a little-endian MAT v5 file")
    out = {}
    for t, d in _mat_elems(buf, 128, len(buf)):
        if t == 14:
            k, v = _mat_matrix(d)
            out[k] = v
    return out


def coesot_seqlevel(B: int, rng, limit: int) -> Dict:
    """29 trackers, per-sequence official curves from the toolkit's tmp_mat, renormalised by present share."""
    try:
        from scipy.io import loadmat
    except Exception:  # noqa: BLE001
        loadmat = loadmat5
    out: Dict = {}
    fo = COT + "/tmp_mat/aveSuccessRatePlot_29alg_overlap_OPE.mat"
    fe = COT + "/tmp_mat/aveSuccessRatePlot_29alg_error_OPE.mat"
    try:
        mo, me = loadmat(fo), loadmat(fe)
    except Exception as e:  # noqa: BLE001
        return {"error": f"loadmat: {e}"}
    if "ave_success_rate_plot" not in mo or "ave_success_rate_plot" not in me:
        return {"error": "variable missing"}
    ov, er = np.asarray(mo["ave_success_rate_plot"], float), np.asarray(me["ave_success_rate_plot"], float)
    names = [str(np.ravel(x)[0]) if np.size(x) else "?" for x in np.ravel(mo["name_tracker_all"])]
    order = lines(COT + "/sequence_evaluation_config/COESOT_testing_subset.txt")
    out["shape"] = list(ov.shape)
    out["error_shape"] = list(er.shape)
    out["n_order"] = len(order)
    if ov.shape[1] != len(order):
        out["error"] = "sequence count != COESOT_testing_subset.txt"
        return out
    pr_ok = er.ndim == 3 and er.shape[2] == 51
    out["precision_index_20_is_20px"] = bool(pr_ok)
    out["precision_note"] = ("error thresholds 0:50 (index 20 = 20 px if norm_dst = false, the toolkit default; the "
                             "file name does not record norm_dst)")
    root = COT + "/annos/coesot_anno"
    cml = set(lines(COR + "/COESOT_test_CM_sequences.txt"))
    pres_v, pres_p, init, att, logsz = [], [], [], [], []
    for s in order:
        g = parse_rows(rd(f"{root}/{s}/groundtruth.txt"))
        a = parse_vals(rd(f"{root}/{s}/absent.txt"))
        p = a[:len(g)] == 1
        v = valid_gt(g, p)
        pres_v.append(v.sum() / len(g))
        pres_p.append(p.sum() / len(g))
        init.append(np.sqrt(max(g[0, 2] * g[0, 3], 0)))
        sz = np.sqrt(g[v][:, 2] * g[v][:, 3])
        logsz.append(np.log(max(np.median(sz), 1e-3)) if len(sz) else np.nan)
        pp = f"{COT}/annos/att/{s}.txt"
        att.append(parse_vals(rd(pp))[:17] if os.path.exists(pp) else np.full(17, np.nan))
    pres_v, pres_p, init, att, logsz = map(np.array, (pres_v, pres_p, init, att, logsz))
    cm = np.array([float(s in cml) for s in order])
    viol = int((ov[:, :, 0] > pres_v[None, :] + 1e-6).sum())
    rp = np.random.default_rng(1).permutation(len(order))
    viol_perm = int((ov[:, rp, 0] > pres_v[None, :] + 1e-6).sum())
    out["order_check"] = dict(violations=viol, violations_shuffled=viol_perm, cells=int(ov.shape[0] * ov.shape[1]))
    missing = ov[:, :, 0] <= 0                       # frame 1 always has IoU 1, so 0 = no result (toolkit 'break')
    out["missing_cells"] = int(missing.sum())
    out["missing_by_tracker"] = {nm: int(missing[k].sum()) for k, nm in enumerate(names) if missing[k].any()}
    sel = np.arange(len(order))
    if 0 < limit < len(order):
        sel = np.array(sorted(order.index(s) for s in pick(order, {s: s in cml for s in order}, limit)))
    ov, er, cm, init, att, pres_p, logsz, missing = (ov[:, sel], er[:, sel], cm[sel], init[sel], att[sel],
                                                    pres_p[sel], logsz[sel], missing[:, sel])
    te = np.percentile(init, [100 / 3, 200 / 3])
    it = np.searchsorted(te, init, side="right")
    W = strat_weights(cm.astype(int), B, rng)
    attz = np.nan_to_num(att, nan=0.0)
    fm = (attz[:, AIX["FM"]] > 0).astype(float)
    m0 = ((attz[:, AIX["OV"]] == 0) & (attz[:, AIX["FOC"]] == 0)).astype(float)
    cols = ["const", "group", "log_size"] + list(REG_ATT)
    Xm = np.column_stack([np.ones(len(cm)), cm, logsz - np.nanmedian(logsz)] +
                         [(attz[:, AIX[a]] > 0).astype(float) for a in REG_ATT])
    T = {}
    for k, nm in enumerate(names):
        ok = (~missing[k]) & (pres_p > 0)
        hm = ok.astype(float)
        sr_raw = ov[k].mean(1)
        sr = np.where(ok, sr_raw / np.maximum(pres_p, 1e-9), 0.0)
        pr = np.where(ok, er[k][:, 20] / np.maximum(pres_p, 1e-9), 0.0) if pr_ok else np.zeros(len(cm))
        sr_raw = np.where(ok, sr_raw, 0.0)

        def mn(x, m):
            return dv(W @ (x * m * hm), W @ (m * hm))
        r = {g: (mn(sr, m), mn(pr, m), mn(sr_raw, m)) for g, m in (("cm", cm), ("non", 1 - cm))}
        cells = {(g, x): mn(sr, m * mx) for g, m in (("cm", cm), ("non", 1 - cm)) for x, mx in (("FM", fm), ("noFM", 1 - fm))}
        tert = {t3: {g: mn(sr, m * (it == t3)) for g, m in (("cm", cm), ("non", 1 - cm))} for t3 in range(3)}
        wt = np.array([(it == t3).mean() for t3 in range(3)])
        reg = wls_boot(sr, Xm, cols, ok, W)
        T[nm] = dict(n_missing=int(missing[k].sum()),
                     sr_cm=pk(r["cm"][0]), sr_non=pk(r["non"][0]), sr_diff=pk(r["cm"][0] - r["non"][0]),
                     pr_diff=pk(r["cm"][1] - r["non"][1]) if pr_ok else None,
                     sr_diff_raw_official=pk(r["cm"][2] - r["non"][2]),
                     sr_diff_OV0_FOC0=pk(mn(sr, cm * m0) - mn(sr, (1 - cm) * m0)),
                     regression_cm_coef=reg.get("group", {}), regression_log_size_coef=reg.get("log_size", {}),
                     cm_x_fm_interaction=pk((cells[("cm", "FM")] - cells[("non", "FM")]) -
                                            (cells[("cm", "noFM")] - cells[("non", "noFM")])),
                     cm_effect_init_size_standardised=pk(sum(wt[t3] * (tert[t3]["cm"] - tert[t3]["non"]) for t3 in range(3))),
                     cm_effect_by_init_tertile=[pk(tert[t3]["cm"] - tert[t3]["non"]) for t3 in range(3)],
                     small_minus_large_init_cm=pk(tert[0]["cm"] - tert[2]["cm"]),
                     small_minus_large_init_non=pk(tert[0]["non"] - tert[2]["non"]),
                     did_small_large_init_x_cm=pk((tert[0]["cm"] - tert[2]["cm"]) - (tert[0]["non"] - tert[2]["non"])))
    out["n_seq"] = int(len(sel))
    out["n_cm"] = int(cm.sum())
    out["n_OV0_FOC0"] = {"cm": int((cm * m0).sum()), "non": int(((1 - cm) * m0).sum())}
    out["n_fm"] = {"cm": int((cm * fm).sum()), "non": int(((1 - cm) * fm).sum())}
    out["init_tertile_edges"] = [round(float(x), 2) for x in te]
    out["note"] = ("sr / pr renormalised by present-frame share (toolkit divides by all frames); IoU-scale size "
                   "contrasts here have no null correction (no per-frame data)")
    out["trackers"] = T
    out["summary"] = summarise_seqlevel(T)
    return out


def summarise_seqlevel(T: Dict) -> Dict:
    out = {}
    for k in ("sr_diff", "sr_diff_raw_official", "sr_diff_OV0_FOC0", "regression_cm_coef", "regression_log_size_coef",
              "cm_x_fm_interaction", "cm_effect_init_size_standardised", "small_minus_large_init_cm",
              "small_minus_large_init_non", "did_small_large_init_x_cm"):
        e = [v[k] for v in T.values() if v.get(k) and v[k].get("est") is not None]
        out[k] = dict(n=len(e), ci_below_0=sum(1 for v in e if v.get("ci") and v["ci"][1] < 0),
                      ci_above_0=sum(1 for v in e if v.get("ci") and v["ci"][0] > 0),
                      median_est=float(np.median([v["est"] for v in e])) if e else None)
    return out


def fmt(v) -> str:
    if not v or v.get("est") is None:
        return "NA"
    ci = v.get("ci")
    return f"{v['est']:.3f}" + (f" [{ci[0]:.3f},{ci[1]:.3f}]" if ci else "")


def text_block(L: List[str], t: str, A: Dict) -> None:
    h, p1, p3, rg = A["headline"], A["P1_size"], A["P3_gaps"], A["regression"]
    L.append(f"-- {t} [{A['group_var']}] n_seq {A['n_seq']}")
    L.append(f"   SR g1 {fmt(h['cm']['sr'])} g0 {fmt(h['non']['sr'])} diff {fmt(h['cm_minus_non']['sr'])}; NPR diff "
             f"{fmt(h['cm_minus_non']['npr'])}; fail diff {fmt(h['cm_minus_non']['fail'])}")
    L.append(f"   regression coef(group): SR {fmt(rg['sr'].get('group'))} NPR {fmt(rg['npr'].get('group'))} "
             f"gaps/1000 {fmt(rg['gaps_per_1000'].get('group'))}; coef(log size) NPR {fmt(rg['npr'].get('log_size'))} "
             f"SR {fmt(rg['sr'].get('log_size'))}")
    r0 = A["restricted_OV0_FOC0"]
    L.append(f"   OV=FOC=0 (n {r0['n_cm']}/{r0['n_non']}): SR diff {fmt(r0['sr_diff'])} gaps/1000 diff {fmt(r0['gaps_per_1000_diff'])}")
    for g in ("cm", "non"):
        L.append(f"   P1[{g}] q SR " + " | ".join(fmt(x["sr"]) for x in p1["quartile"][g]))
        L.append(f"   P1[{g}] q NPR " + " | ".join(fmt(x["npr"]) for x in p1["quartile"][g]))
        L.append(f"   P1[{g}] q SRnull " + " | ".join(fmt(x["sr_null"]) for x in p1["quartile"][g]))
        L.append(f"   P1[{g}] q hz_lag " + " | ".join(fmt(x["hz_lag"]) for x in p1["quartile"][g]))
    c = p1["cm_effect_size_standardised"]
    L.append(f"   P1 group effect raw SR {fmt(c['raw_sr'])} size-std SR {fmt(c['sr'])} NPR raw {fmt(c['raw_npr'])} "
             f"size-std {fmt(c['npr'])}")
    for g in ("cm", "non"):
        x = p1["small_minus_large"][g]
        L.append(f"   P1 small-large[{g}] SR {fmt(x['sr'])} null {fmt(x['sr_null'])} obs-null {fmt(x['sr_obs_minus_null'])} "
                 f"NPR {fmt(x['npr'])} hz_lag {fmt(x['hz_lag'])} hz_lag_nb {fmt(x['hz_lag_noborder'])}")
    x = p1["did_small_large_x_cm"]
    L.append(f"   P1 DiD SR {fmt(x['sr'])} null {fmt(x['sr_null'])} obs-null {fmt(x['sr_obs_minus_null'])} NPR {fmt(x['npr'])} "
             f"hz_lag {fmt(x['hz_lag'])}")
    for g in ("all", "cm", "non"):
        w = p3[g]["W30"]
        L.append(f"   P3[{g}] gaps/1000 {fmt(p3[g]['gaps_per_1000_frames'])} reacq-fail r0 {fmt(p3[g]['reacquisition_failure_rank0'])} "
                 f"(n {p3[g]['n_gaps_tracker_on_before']}) hz post r1-29 {fmt(w['hazard_post_gap_r1'])} other "
                 f"{fmt(w['hazard_other'])} MH {fmt(w['hazard_ratio_MH'])} (n {w['n_seq_MH']}) pooled {fmt(w['hazard_ratio_pooled'])}")
        L.append(f"          pools dSR: gap-onset {fmt(w['pool_gap_onset_dSR'])} small-onset(lag) "
                 f"{fmt(p3[g]['pool_small_onset_lag_dSR'])} all-fail {fmt(p3[g]['pool_all_failures_dSR'])}; "
                 f"onsets post-gap {fmt(w['share_onsets_post_gap_incl_r0'])} vs risk {fmt(w['share_risk_frames_post_gap_incl_r0'])}")
    d = p3["cm_minus_non"]
    L.append(f"   P3 g1-g0 gaps/1000 {fmt(d['gaps_per_1000'])} reacq {fmt(d['reacquired_at_gap_end'])} logMH "
             f"{fmt(p3['cm_minus_non_W30']['log_MH_ratio_cm_over_non'])}")


def text_summary(out: Dict) -> str:
    L = []
    for name in ("visevent", "coesot", "crsot"):
        if name not in out:
            continue
        r = out[name]
        L.append(f"== {name}  {json.dumps(r['checks'])}")
        for t, A in r["trackers"].items():
            text_block(L, t, A)
            for gn, B_ in A.get("by_grouping", {}).items():
                text_block(L, t, B_)
            if "three_groups" in A:
                tg = A["three_groups"]
                L.append("   3 groups SR: " + " ".join(f"{k} {fmt(tg[k]['sr'])} (n {tg[k]['n_seq']})"
                                                       for k in ("cm_tagged", "untagged_moving", "untagged_other")))
                L.append(f"   untagged_moving - other: SR {fmt(tg['untagged_moving_minus_untagged_other']['sr'])} "
                         f"NPR {fmt(tg['untagged_moving_minus_untagged_other']['npr'])} gaps "
                         f"{fmt(tg['untagged_moving_minus_untagged_other']['gaps_per_1000'])}")
        L.append(f"   ACROSS TRACKERS {json.dumps(r.get('summary_across_trackers'))}")
        if "summary_across_trackers_cm_tag" in r:
            L.append(f"   ACROSS TRACKERS (CM tag) {json.dumps(r['summary_across_trackers_cm_tag'])}")
        if "rgb_vs_event" in r:
            for k, v in r["rgb_vs_event"].items():
                if isinstance(v, dict):
                    L.append(f"   {k}: gain all {fmt(v['gain_all'])} " + " ".join(
                        f"{gn}: g1 {fmt(v[gn]['gain_group1'])} g0 {fmt(v[gn]['gain_group0'])} DiD {fmt(v[gn]['did'])}"
                        for gn in ("mov", "cm") if gn in v))
    if "coesot_seqlevel_29" in out:
        c = out["coesot_seqlevel_29"]
        L.append(f"== coesot 29-tracker seq level: {json.dumps({k: c.get(k) for k in ('shape', 'error_shape', 'order_check', 'missing_cells', 'n_seq', 'n_cm', 'n_OV0_FOC0', 'n_fm', 'error')})}")
        for t, v in c.get("trackers", {}).items():
            L.append(f"   {t:16s} SR cm {fmt(v['sr_cm'])} non {fmt(v['sr_non'])} diff {fmt(v['sr_diff'])} raw {fmt(v['sr_diff_raw_official'])} "
                     f"OV0FOC0 {fmt(v['sr_diff_OV0_FOC0'])} reg {fmt(v['regression_cm_coef'])} size-std "
                     f"{fmt(v['cm_effect_init_size_standardised'])} CMxFM {fmt(v['cm_x_fm_interaction'])}")
        L.append(f"   SUMMARY {json.dumps(c.get('summary'))}")
    return "\n".join(L) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0, help="sequences per dataset (smoke)")
    ap.add_argument("--max-trackers", type=int, default=0, help="CRSOT trackers (smoke)")
    ap.add_argument("--boot", type=int, default=1000)
    ap.add_argument("--datasets", default="visevent,coesot,crsot,coesot_mat")
    ap.add_argument("--out", default="measure/claim_check/m3_sot.json")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    np.seterr(all="ignore")
    rng = np.random.default_rng(a.seed)
    ds = a.datasets.split(",")
    out: Dict = dict(args=vars(a), fail_iou=FAIL, gap_windows=list(WINS), abs_edges=list(ABS_EDGES[:-1]),
                     kmin=KMIN, lag=LAG, null_draws=NULL_M)
    onz: Dict[str, np.ndarray] = {}
    vz = zipfile.ZipFile(VCZ) if ("visevent" in ds or "coesot" in ds) else None
    for name in ("visevent", "coesot", "crsot"):
        if name not in ds:
            continue
        log(f"loading {name}")
        if name == "visevent":
            D = load_visevent(vz)
        elif name == "coesot":
            D = load_coesot(vz)
        else:
            with zipfile.ZipFile(CRZ) as cz:
                D = load_crsot(cz, a.max_trackers)
        log(f"{name}: {len(D['seqs'])} seqs, trackers {[(t, len(v)) for t, v in D['trk'].items()]}")
        r, ons = run_dataset(D, a.limit, a.boot, rng)
        r["summary_across_trackers"] = summarise(r["trackers"])
        if name == "crsot":
            r["summary_across_trackers_cm_tag"] = summarise(r["trackers"], "cm")
            r["rgb_vs_event"] = rgb_vs_event(D, r, a.boot, rng)
        out[name] = r
        for t, v in ons.items():
            onz[f"{name}__{t}"] = v
        del D
    if "coesot_mat" in ds:
        log("coesot 29-tracker sequence-level curves")
        out["coesot_seqlevel_29"] = coesot_seqlevel(a.boot, rng, a.limit)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, "w") as f:
        json.dump(out, f, indent=1)
    txt = text_summary(out)
    with open(a.out.replace(".json", "_summary.txt"), "w") as f:
        f.write(txt)
    print(txt, flush=True)
    np.savez_compressed(a.out.replace(".json", "_onsets.npz"),
                        **{k.replace("/", "_"): v for k, v in onz.items()},
                        columns=np.array(["seq_index", "frame", "size", "size_quartile", "evaluated_frames_since_gap_end",
                                          "lagged_size", "lagged_quartile", "border"]))
    log(f"wrote {a.out}")


if __name__ == "__main__":
    main()

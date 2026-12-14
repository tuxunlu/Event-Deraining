"""Claim check M2 (EVIMO2): preconditions of P2 (low-event objects) and P3 (gaps) under camera motion.  Measurement only
(CPU, no detector, no model).

    cd adaptive_perception/hosts && sbatch --parsable -J cc_ev2 --mem=32G --time=6:00:00 --cpus-per-task=4 cpu_job.sbatch \
        ../../.claude/worktrees/event-extent-check/adaptive_perception/hosts/claim_check_evimo2.py --out evimo2_m2.json
    smoke: ... claim_check_evimo2.py --limit 3 --boot 50 --out evimo2_m2_smoke.json

Data: EVIMO2 samsung_mono/imo (21 train + 8 eval sequences, 640x480, handheld camera, Vicon poses, ~60 Hz depth and
object masks for the Vicon-tracked objects only; the room is untracked and has no depth).  Loaders, geometry and the
event -> depth-frame assignment are reused from evimo2_census.py (same directory): every event takes the mask of the
nearest depth frame within 1/120 s.

Per object per depth frame (object = labelled mask id with >= 25 px):
  ev        events on the mask pixels in the frame's event window (TIGHT mask; up to +-8.3 ms from the mask instant)
  ev_ad     events on the mask dilated by a SPEED-ADAPTIVE guard g = ceil(max(obj_speed, bg_speed) * win / 2), clipped to
            1..20 px (the census band_r rule), other labelled objects excluded.  ev_bbox_ad: box widened by g.
            ring_ad: pixels g..g+12 px from the mask, not on another labelled object.  dil_px_ad = dilated mask area.
  ev_s      SHORT-WINDOW check: events within +-2.5 ms of the mask instant on the mask dilated by ceil(speed * 2.5 ms)
            (1..20 px); ev_bbox_s: box widened by the same; counts scaled to 50 ms.
  ev_dil, ev_bbox, ev_bbox_dil, ring (fixed G = 3 px guard, 3..15 px ring) are kept for comparison with the first run.
  scr       signal-to-clutter = object events / events in its box (tight: ev/ev_bbox; adaptive: ev_ad/ev_bbox_ad; short)
  contrast  shape-free clutter measure: log10((ev_ad/dil_px_ad + 1e-3) / (ring_ev_ad/ring_px_ad + 1e-3))
  obj_speed median over mask pixels (with depth) of the object's image speed, from its pose change relative to the
            camera (central difference, as the census).  < 20 px/s: the object is (nearly) still in the image.
  rel_ring  median over mask pixels of |object flow - mean background flow next to the box|.  Background flow = mean flow
            of static depth pixels (never-moving tracked objects and mask-0 pixels with depth) in the 6-40 px annulus
            when >= 20 exist (src 1), else the rotation-only flow of the 3-15 px ring (src 2; ignores translation
            parallax).  Object and background flow use the SAME neighbour frames (one-sided if only one has the pose).
  bg_speed  |mean background flow| at the box (same source).
  resid     median |object flow - flow of a static point at the object's own pixel and depth| (world motion).
  class     2 = moving in the world (smoothed world speed > 5 cm/s), 1 = moves at some time but stopped now,
            0 = never-moving tracked object.  HEADLINE class for P2/P3 = moving (the tracking target).
Per frame (camera): omega (deg/s), camera translation speed (m/s), median rotation flow over the image (px/s, depth-free;
PRIMARY camera-motion variable), median background flow of static depth pixels (px/s).

50 ms windows: non-overlapping bins floor(ts / 50 ms); per object the frame counts are summed and scaled to 50 ms by the
summed frame event-window length (windows with < 30 ms of the object's frames are dropped and counted).  Camera values =
mean over the bin's frames.  Low-event: ev50 < 50 and < 200; low SCR: scr < 0.5 (windows with events in the box).
Camera-motion terciles: (a) global cut points of the window rotation flow over all object windows (primary); (b) the
same cut points computed within each sequence; (c) global terciles of camera translation speed.
Standardisation "at fixed size and relative speed", done two ways, both within the analysed CLASS:
  strata    class-specific terciles of mask area x terciles of rel_ring (or obj_speed); a camera tercile's value =
            sum over strata of (stratum share) x (stratum-tercile mean), over strata with >= 5 windows in every tercile.
            The standardised mean speed / area per tercile is reported, so residual confounding is visible; the share of
            low-event windows inside support is reported (a std low-event share is uninformative when it is small).
  regr      regression standardisation over all class windows: y ~ 1 + z(log area, log speed, squares, product) + T2 + T3
            (weighted OLS for means, ridge logistic for shares), predictions averaged with the tercile set to each level.
Low-event stretches: per object, a sliding 50 ms count (adaptive mask) at every depth frame (frames within +-25 ms,
scaled to 50 ms); presence segments break when the object is absent (or < 25 px) for > 50 ms; a run is a maximal
stretch of consecutive frames below the threshold; length = last - first frame time + the segment's median frame
spacing.  Runs touching a segment start or end are flagged censored.  Run lengths are LOWER BOUNDS of tracker gaps: a
run also ends where the mask drops below 25 px or the object leaves the image.  Segment ends are counted by reason
(box at the image border / sequence end / interior = mask < 25 px, occlusion or pose loss).
Intervals: per-sequence bootstrap (29 sequences resampled with replacement) 95% percentile interval, and a scene-level
bootstrap (clusters = sceneN prefix, 7 scenes) as the honest wider interval; the fraction of NaN draws is reported and
items with > 5% NaN draws are flagged."""
from __future__ import annotations

import os

for v_ in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(v_, "1")

import argparse  # noqa: E402
import glob  # noqa: E402
import json  # noqa: E402
import multiprocessing as mp  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from typing import Any, Callable, Dict, List, Tuple  # noqa: E402

import numpy as np  # noqa: E402

SHARED_HOSTS = "/fs/nexus-scratch/tuxunlu/git/event-based-deraining/adaptive_perception/hosts"
for p_ in (SHARED_HOSTS, os.path.dirname(os.path.abspath(__file__))):
    if p_ not in sys.path:
        sys.path.insert(0, p_)
import evimo2_census as ec  # noqa: E402

ROOT = ec.ROOT
OUT_DIR = "/fs/nexus-projects/DVS_Encodings/adaptive_perception/real/host_runs/measure/claim_check"
MIN_OBJ_PX = 25
G, RR = 3, 15
G_MIN, G_MAX = 1, 20
SHORT_HALF = 0.0025
FR_IN, FR_OUT = 6, 40                      # annulus of static depth pixels for the background flow at the box
MAX_FLOW_PX = 1500
MIN_RING_STATIC = 20
SUB = 4                                    # sub-grid step for the per-frame camera statistics
WIN = 0.050
MIN_COVER = 0.030
LOW_EV = (50.0, 200.0)
LOW_SCR = 0.5
SLOW = 20.0
RUN_L_MS = (100.0, 250.0, 500.0)
MIN_CELL = 5
N_BOOT = 1000
NAN_FLAG = 0.05
QS = (0.05, 0.25, 0.5, 0.75, 0.95)
EPS_D = 1e-3

OCOLS = ("n", "ts", "win", "obj", "cls", "area", "ev", "ev_dil", "ev_bbox", "ev_bbox_dil", "ring_ev", "ring_px",
         "obj_speed", "rel_ring", "resid", "ring_src", "bbox_px", "depth",
         "g_ad", "ev_ad", "ev_bbox_ad", "ring_ev_ad", "ring_px_ad", "dil_px_ad", "ev_s", "ev_bbox_s", "win_s",
         "bg_speed", "border")
FCOLS = ("ts", "win", "omega", "vcam", "rot_med", "bg_static", "ev", "has_flow")


# ============================================================================ one sequence
def seq_rows(job: Tuple[str, str]) -> Dict[str, Any]:
    d, split = job
    t0 = time.time()
    if ec.CODE_DIR not in sys.path:
        sys.path.append(ec.CODE_DIR)
    from real import evimo2_data as e2
    name = os.path.basename(d.rstrip("/"))
    info = np.load(os.path.join(d, "dataset_info.npz"), allow_pickle=True)
    meta = info["meta"].item()
    frames: List[Dict] = list(meta["frames"])
    cam = ec.Cam(meta["meta"])
    H, W = cam.H, cam.W
    depth = np.load(os.path.join(d, "dataset_depth.npz"))
    mask = np.load(os.path.join(d, "dataset_mask.npz"))
    t = np.load(os.path.join(d, "dataset_events_t.npy"))
    xy = np.load(os.path.join(d, "dataset_events_xy.npy"), mmap_mode="r")

    objects = sorted({int(k) for f in frames for k in f if k.isdigit()})
    kidx = {o: k for k, o in enumerate(objects)}
    tabs = e2.object_tables(frames, 1, objects)
    mov = tabs["speed_frame"] > e2.SPEED_MPS
    ever = mov.any(1) if len(objects) else np.zeros(0, bool)
    ever_ids = np.array([o for o, k in kidx.items() if ever[k]] + [-1])

    mset, dset = set(mask.files), set(depth.files)
    gt = [i for i in range(len(frames)) if f"mask_{i:010d}" in mset and f"depth_{i:010d}" in dset]
    fts = np.array([frames[i]["ts"] for i in gt], np.float64)
    lo_t = fts - ec.FRAME_HALF; hi_t = fts + ec.FRAME_HALF
    if len(gt) > 1:
        mid = 0.5 * (fts[1:] + fts[:-1])
        lo_t[1:] = np.maximum(lo_t[1:], mid); hi_t[:-1] = np.minimum(hi_t[:-1], mid)
    b_lo = np.searchsorted(t, lo_t.astype(np.float32), "left"); b_hi = np.searchsorted(t, hi_t.astype(np.float32), "left")
    slo_t = np.maximum(fts - SHORT_HALF, lo_t); shi_t = np.minimum(fts + SHORT_HALF, hi_t)
    s_lo = np.searchsorted(t, slo_t.astype(np.float32), "left"); s_hi = np.searchsorted(t, shi_t.astype(np.float32), "left")

    sl = (slice(None, None, SUB), slice(None, None, SUB))
    gxn, gyn, gu, gv = cam.xn[sl], cam.yn[sl], cam.u[sl], cam.v[sl]
    zero3 = np.zeros(3)
    orows: List[List[float]] = []
    frows: List[List[float]] = []
    cnt = {"unknown_obj_frames": 0, "obj_frames_no_pose": 0, "obj_frames_few_depth_px": 0, "frames_no_flow": 0,
           "ring_src_rot": 0, "small_mask_frames": 0}

    def counts(a_lo: int, a_hi: int) -> np.ndarray:
        ex = np.asarray(xy[a_lo:a_hi, 0]).astype(np.int64); ey = np.asarray(xy[a_lo:a_hi, 1]).astype(np.int64)
        inb = (ex < W) & (ey < H)
        return np.bincount(ey[inb] * W + ex[inb], minlength=H * W).astype(np.float64).reshape(H, W)

    for n, i in enumerate(gt):
        f = frames[i]
        ts = float(f["ts"])
        win = float(hi_t[n] - lo_t[n])
        win_s = float(max(shi_t[n] - slo_t[n], 0.0))
        oid = (mask[f"mask_{i:010d}"] // 1000).astype(np.int64)
        Zmm = depth[f"depth_{i:010d}"]
        valid = Zmm > 0
        Z = np.where(valid, Zmm.astype(np.float64) / 1000.0, 1.0)
        N = counts(int(b_lo[n]), int(b_hi[n]))
        Ns = counts(int(s_lo[n]), int(s_hi[n]))
        js = [j for j in (i - 1, i + 1) if 0 <= j < len(frames) and "cam" in frames[j]
              and ec.DT_MIN < abs(frames[j]["ts"] - ts) < ec.DT_MAX] if "cam" in f else []
        static_px = valid & ~np.isin(oid, ever_ids)
        rels = []
        if js:
            rels = [ec.rel_cam(f, frames[j]) + (float(frames[j]["ts"]),) for j in js]
            rrels = [(R, zero3, tj) for R, _, tj in rels]
            ru, rv = cam.flow(rrels, ts, gxn, gyn, np.ones_like(gxn), gu, gv)
            rot_med = float(np.median(np.hypot(ru, rv)))
            sm = static_px[sl]
            if sm.sum() >= 20:
                bu, bv = cam.flow(rels, ts, gxn[sm], gyn[sm], Z[sl][sm], gu[sm], gv[sm])
                bg_static = float(np.median(np.hypot(bu, bv)))
            else:
                bg_static = float("nan")
            if len(js) == 2:
                fa, fb = frames[js[0]], frames[js[1]]
            else:
                fa, fb = (f, frames[js[0]]) if js[0] > i else (frames[js[0]], f)
            Ra, ta = ec.Rt(fa["cam"]); Rb, tb = ec.Rt(fb["cam"])
            dtp = float(fb["ts"] - fa["ts"])
            omega = float(np.degrees(np.arccos(np.clip((np.trace(Rb @ Ra.T) - 1) / 2, -1, 1)))) / dtp
            vcam = float(np.linalg.norm(tb - ta)) / dtp
        else:
            rot_med = bg_static = omega = vcam = float("nan")
            cnt["frames_no_flow"] += 1
        frows.append([ts, win, omega, vcam, rot_med, bg_static, float(N.sum()), float(bool(js))])

        ids, cnts_ = np.unique(oid, return_counts=True)
        for o, npx in zip(ids.tolist(), cnts_.tolist()):
            if o == 0:
                continue
            if npx < MIN_OBJ_PX:
                cnt["small_mask_frames"] += 1
                continue
            k = kidx.get(o)
            if k is None:
                cnt["unknown_obj_frames"] += 1
                continue
            m = oid == o
            ys, xs = np.nonzero(m)
            y0, y1, x0, x1 = int(ys.min()), int(ys.max()) + 1, int(xs.min()), int(xs.max()) + 1
            cy0, cy1 = max(0, y0 - FR_OUT - 1), min(H, y1 + FR_OUT + 1)
            cx0, cx1 = max(0, x0 - FR_OUT - 1), min(W, x1 + FR_OUT + 1)
            mc = m[cy0:cy1, cx0:cx1]
            Nc = N[cy0:cy1, cx0:cx1]
            Nsc = Ns[cy0:cy1, cx0:cx1]
            oc = oid[cy0:cy1, cx0:cx1]
            other = (oc > 0) & ~mc
            mcf = mc.astype(np.float64)
            cls = 2.0 if (ever[k] and mov[k, i]) else (1.0 if ever[k] else 0.0)
            mv = m & valid
            dep = float(np.median(Z[mv])) if mv.any() else float("nan")
            key = str(o)
            obj_speed = rel_ring = resid = src = bg_speed = float("nan")
            jo = [j for j in js if key in frames[j]] if key in f else []
            if not jo:
                cnt["obj_frames_no_pose"] += 1
            elif mv.sum() < 5:
                cnt["obj_frames_few_depth_px"] += 1
            else:
                py, px = np.nonzero(mv)
                if py.size > MAX_FLOW_PX:
                    sel = np.linspace(0, py.size - 1, MAX_FLOW_PX).astype(np.int64)
                    py, px = py[sel], px[sel]
                a = (cam.xn[py, px], cam.yn[py, px], Z[py, px], cam.u[py, px], cam.v[py, px])
                relo = [ec.rel_obj(f, frames[j], key) + (float(frames[j]["ts"]),) for j in jo]
                ou, ov = cam.flow(relo, ts, *a)
                rl = [r for r, j in zip(rels, js) if j in jo]          # same neighbour set as the object flow
                b_u, b_v = cam.flow(rl, ts, *a)
                obj_speed = float(np.median(np.hypot(ou, ov)))
                resid = float(np.median(np.hypot(ou - b_u, ov - b_v)))
                rs = (ec.box(mcf, FR_OUT) > 0.5) & ~(ec.box(mcf, FR_IN) > 0.5) & static_px[cy0:cy1, cx0:cx1] & ~mc
                ry, rx = np.nonzero(rs)
                if ry.size > MAX_FLOW_PX:
                    sel = np.linspace(0, ry.size - 1, MAX_FLOW_PX).astype(np.int64)
                    ry, rx = ry[sel], rx[sel]
                if ry.size >= MIN_RING_STATIC:
                    ry, rx = ry + cy0, rx + cx0
                    fu, fv = cam.flow(rl, ts, cam.xn[ry, rx], cam.yn[ry, rx], Z[ry, rx], cam.u[ry, rx], cam.v[ry, rx])
                    src = 1.0
                else:
                    ring0 = (ec.box(mcf, RR) > 0.5) & ~(ec.box(mcf, G) > 0.5) & ~other
                    ry, rx = np.nonzero(ring0)
                    ry, rx = ry + cy0, rx + cx0
                    fu, fv = cam.flow([(R, zero3, tj) for R, _, tj in rl], ts, cam.xn[ry, rx], cam.yn[ry, rx],
                                      np.ones(ry.size), cam.u[ry, rx], cam.v[ry, rx])
                    src = 2.0
                    cnt["ring_src_rot"] += 1
                if fu.size:
                    mu_, mv_ = float(fu.mean()), float(fv.mean())
                    rel_ring = float(np.median(np.hypot(ou - mu_, ov - mv_)))
                    bg_speed = float(np.hypot(mu_, mv_))
            sp = [v for v in (obj_speed, bg_speed) if np.isfinite(v)]
            if not sp and np.isfinite(rot_med):
                sp = [rot_med]
            if sp:
                g_ad = int(np.clip(np.ceil(max(sp) * win / 2.0), G_MIN, G_MAX))
                g_s = int(np.clip(np.ceil(max(sp) * SHORT_HALF), G_MIN, G_MAX))
            else:
                g_ad, g_s = G, G_MIN
            # fixed 3 px guard (first run)
            ev = float(Nc[mc].sum())
            ev_bbox = float(N[y0:y1, x0:x1].sum())
            ev_bbox_dil = float(N[max(0, y0 - G):min(H, y1 + G), max(0, x0 - G):min(W, x1 + G)].sum())
            dg = ec.box(mcf, G) > 0.5
            ring = (ec.box(mcf, RR) > 0.5) & ~dg & ~other
            ev_dil = float(Nc[dg].sum())
            ring_ev, ring_px = float(Nc[ring].sum()), float(ring.sum())
            # speed-adaptive guard
            da_full = ec.box(mcf, g_ad) > 0.5
            da = da_full & ~other
            ringa = (ec.box(mcf, g_ad + RR - G) > 0.5) & ~da_full & ~other
            ev_ad = float(Nc[da].sum())
            ev_bbox_ad = float(N[max(0, y0 - g_ad):min(H, y1 + g_ad), max(0, x0 - g_ad):min(W, x1 + g_ad)].sum())
            ring_ev_ad, ring_px_ad = float(Nc[ringa].sum()), float(ringa.sum())
            # short event window
            ds = (ec.box(mcf, g_s) > 0.5) & ~other
            ev_s = float(Nsc[ds].sum())
            ev_bbox_s = float(Ns[max(0, y0 - g_s):min(H, y1 + g_s), max(0, x0 - g_s):min(W, x1 + g_s)].sum())
            border = float(y0 <= 1 or x0 <= 1 or y1 >= H - 1 or x1 >= W - 1)
            orows.append([n, ts, win, o, cls, float(npx), ev, ev_dil, ev_bbox, ev_bbox_dil, ring_ev, ring_px,
                          obj_speed, rel_ring, resid, src, float((y1 - y0) * (x1 - x0)), dep,
                          float(g_ad), ev_ad, ev_bbox_ad, ring_ev_ad, ring_px_ad, float(da.sum()), ev_s, ev_bbox_s,
                          win_s, bg_speed, border])
    return {"name": name, "split": split, "obj": np.array(orows, np.float64).reshape(-1, len(OCOLS)),
            "frm": np.array(frows, np.float64).reshape(-1, len(FCOLS)), "cnt": cnt, "time_s": time.time() - t0}


# ============================================================================ windows and runs
def C(name: str) -> int:
    return OCOLS.index(name)


WCOLS = ("obj", "bin", "cls", "area", "bbox_px", "ev", "ev_dil", "ev_bbox", "ev_bbox_dil", "ring_ev", "ring_px",
         "obj_speed", "rel_ring", "resid", "ring_depth_frac", "cover", "cam_rot", "omega", "vcam", "bg_static",
         "g_ad", "ev_ad", "ev_bbox_ad", "ring_ev_ad", "ring_px_ad", "dil_px_ad", "ev_s", "ev_bbox_s", "bg_speed",
         "border_frac")


def W_(name: str) -> int:
    return WCOLS.index(name)


def windows(r: Dict[str, Any]) -> Tuple[np.ndarray, int]:
    """Per (object, 50 ms bin) rows: seq-local values; returns array with WCOLS and the number of dropped windows."""
    O, F = r["obj"], r["frm"]
    if not O.size:
        return np.zeros((0, len(WCOLS))), 0
    fb = np.floor(F[:, 0] / WIN).astype(np.int64)
    camv = {}
    for b in np.unique(fb):
        m = (fb == b) & (F[:, 7] > 0)
        camv[int(b)] = [float(np.nanmean(F[m, c])) if m.any() and np.isfinite(F[m, c]).any() else float("nan")
                        for c in (4, 2, 3, 5)]
    ob = np.floor(O[:, C("ts")] / WIN).astype(np.int64)
    key = O[:, C("obj")].astype(np.int64) * 10_000_000 + ob
    order = np.argsort(key, kind="stable")
    ks, starts = np.unique(key[order], return_index=True)
    out = []
    drop = 0
    for s, e in zip(starts, list(starts[1:]) + [order.size]):
        idx = order[s:e]
        R = O[idx]
        cover = float(R[:, C("win")].sum())
        if cover < MIN_COVER:
            drop += 1
            continue
        sc = WIN / cover
        cover_s = float(R[:, C("win_s")].sum())
        sc_s = WIN / cover_s if cover_s > 0 else float("nan")
        cls = float(np.round(np.median(R[:, C("cls")])))
        nm = lambda c: float(np.nanmean(R[:, C(c)])) if np.isfinite(R[:, C(c)]).any() else float("nan")  # noqa: E731
        src = R[:, C("ring_src")]
        fs = np.isfinite(src)
        rdf = float(np.mean(src[fs] == 1.0)) if fs.any() else float("nan")
        cv = camv.get(int(ob[idx[0]]), [float("nan")] * 4)
        sm = lambda c, k=sc: float(R[:, C(c)].sum() * k)  # noqa: E731
        out.append([R[0, C("obj")], float(ob[idx[0]]), cls, nm("area"), nm("bbox_px"),
                    sm("ev"), sm("ev_dil"), sm("ev_bbox"), sm("ev_bbox_dil"), sm("ring_ev"), nm("ring_px"),
                    nm("obj_speed"), nm("rel_ring"), nm("resid"), rdf, cover, *cv,
                    nm("g_ad"), sm("ev_ad"), sm("ev_bbox_ad"), sm("ring_ev_ad"), nm("ring_px_ad"), nm("dil_px_ad"),
                    sm("ev_s", sc_s), sm("ev_bbox_s", sc_s), nm("bg_speed"), nm("border")])
    return np.array(out, np.float64).reshape(-1, len(WCOLS)), drop


RCOLS = ("thr", "length_ms", "censored", "cam_rot_mean", "cls", "area_mean")
FLCOLS_FIXED = ("win", "cam_rot", "cls", "area")
SEGCOLS = ("cls", "reason", "length_ms", "cam_rot_mean", "area_last")   # reason 0 interior, 1 border, 2 sequence end


def runs(r: Dict[str, Any]) -> Tuple[List[List[float]], np.ndarray, List[List[float]]]:
    """Low-event runs per object on the ADAPTIVE-mask count.  Returns run rows (RCOLS), per object-frame rows
    (win, cam_rot, cls, area, flags in_run_ge_L for each thr x L) for the time shares, and segment rows (SEGCOLS)."""
    O, F = r["obj"], r["frm"]
    nfl = len(FLCOLS_FIXED) + len(LOW_EV) * len(RUN_L_MS)
    if not O.size:
        return [], np.zeros((0, nfl)), []
    camf = dict(zip(F[:, 0].tolist(), F[:, 4].tolist()))
    t_end = float(F[:, 0].max()); t_beg = float(F[:, 0].min())
    rr: List[List[float]] = []
    segs: List[List[float]] = []
    fl_all = []
    for o in np.unique(O[:, C("obj")]):
        R = O[O[:, C("obj")] == o]
        R = R[np.argsort(R[:, C("ts")])]
        ts, wn, ev, ar = R[:, C("ts")], R[:, C("win")], R[:, C("ev_ad")], R[:, C("area")]
        cr = np.array([camf.get(x, np.nan) for x in ts.tolist()])
        lo = np.searchsorted(ts, ts - WIN / 2 - 1e-9, "left"); hi = np.searchsorted(ts, ts + WIN / 2 + 1e-9, "right")
        ce, cw = np.concatenate([[0], np.cumsum(ev)]), np.concatenate([[0], np.cumsum(wn)])
        rate = (ce[hi] - ce[lo]) * WIN / np.maximum(cw[hi] - cw[lo], 1e-9)
        seg_break = np.concatenate([[True], np.diff(ts) > WIN])
        seg_id = np.cumsum(seg_break) - 1
        flags = np.zeros((ts.size, len(LOW_EV) * len(RUN_L_MS)), bool)
        for s in np.unique(seg_id):
            sidx = np.nonzero(seg_id == s)[0]
            dt = float(np.median(np.diff(ts[sidx]))) if sidx.size > 1 else 1.0 / 60.0
            last = sidx[-1]
            reason = 2.0 if ts[last] >= t_end - WIN else (1.0 if R[last, C("border")] > 0 else 0.0)
            segs.append([float(np.round(np.median(R[sidx, C("cls")]))), reason,
                         (ts[last] - ts[sidx[0]]) * 1000.0 + dt * 1000.0,
                         float(np.nanmean(cr[sidx])) if np.isfinite(cr[sidx]).any() else float("nan"),
                         float(ar[last])])
            for ti, thr in enumerate(LOW_EV):
                low = rate[sidx] < thr
                k = 0
                while k < sidx.size:
                    if not low[k]:
                        k += 1
                        continue
                    e = k
                    while e + 1 < sidx.size and low[e + 1]:
                        e += 1
                    a, b = sidx[k], sidx[e]
                    L = (ts[b] - ts[a]) * 1000.0 + dt * 1000.0
                    cens = float(k == 0 or e == sidx.size - 1)
                    mcr = float(np.nanmean(cr[a:b + 1])) if np.isfinite(cr[a:b + 1]).any() else float("nan")
                    rr.append([thr, L, cens, mcr, float(np.round(np.median(R[a:b + 1, C("cls")]))),
                               float(np.mean(ar[a:b + 1]))])
                    for li, Lm in enumerate(RUN_L_MS):
                        if L >= Lm:
                            flags[a:b + 1, ti * len(RUN_L_MS) + li] = True
                    k = e + 1
        fl_all.append(np.column_stack([wn, cr, R[:, C("cls")], ar, flags.astype(np.float64)]))
    _ = t_beg
    return rr, (np.concatenate(fl_all) if fl_all else np.zeros((0, nfl))), segs


# ============================================================================ statistics
def tercile(x: np.ndarray, cuts: np.ndarray) -> np.ndarray:
    t = np.full(x.shape, -1, np.int64)
    ok = np.isfinite(x)
    t[ok] = np.searchsorted(cuts, x[ok], "right")
    return t


def qbin(x: np.ndarray, edges: np.ndarray) -> np.ndarray:
    b = np.full(x.shape, -1, np.int64)
    ok = np.isfinite(x)
    b[ok] = np.searchsorted(edges, x[ok], "right")
    return b


def by_ter(ter: np.ndarray, val: np.ndarray, sel: np.ndarray, w: np.ndarray) -> np.ndarray:
    m = sel & (ter >= 0) & np.isfinite(val)
    num = np.bincount(ter[m], w[m] * val[m], 3); den = np.bincount(ter[m], w[m], 3)
    with np.errstate(invalid="ignore", divide="ignore"):
        return num / den


def std_ter(ter: np.ndarray, val: np.ndarray, sel: np.ndarray, strat: np.ndarray, nS: int, ok_s: np.ndarray,
            w: np.ndarray) -> np.ndarray:
    m = sel & (ter >= 0) & (strat >= 0) & np.isfinite(val)
    cell = strat[m] * 3 + ter[m]
    num = np.bincount(cell, w[m] * val[m], nS * 3).reshape(nS, 3)
    den = np.bincount(cell, w[m], nS * 3).reshape(nS, 3)
    ok = ok_s & (den > 0).all(1)
    if not ok.any():
        return np.full(3, np.nan)
    pi = den[ok].sum(1) / den[ok].sum()
    return (pi[:, None] * num[ok] / den[ok]).sum(0)


def design(area: np.ndarray, speed: np.ndarray) -> np.ndarray:
    la = np.log10(area); ls = np.log10(speed + 1.0)
    Zm = np.column_stack([la, ls, la * la, ls * ls, la * ls])
    return (Zm - Zm.mean(0)) / (Zm.std(0) + 1e-12)


def reg_std(y: np.ndarray, Zm: np.ndarray, tr: np.ndarray, w: np.ndarray, logit: bool) -> np.ndarray:
    """Regression standardisation: fit y ~ 1 + Zm + [T2, T3] (weighted), average predictions with the tercile set."""
    if y.size < 20 or w.sum() <= 0:
        return np.full(3, np.nan)
    n = y.size
    D = np.column_stack([np.ones(n), Zm, (tr == 1).astype(float), (tr == 2).astype(float)])
    p_ = D.shape[1]
    lam = 1e-3 * np.ones(p_); lam[0] = 1e-8
    if not logit:
        A = D.T @ (D * w[:, None]) + np.diag(lam * max(w.sum(), 1.0) * 1e-3)
        b = np.linalg.solve(A, D.T @ (w * y))
    else:
        b = np.zeros(p_)
        L = np.diag(lam * max(w.sum(), 1.0) * 1e-3)
        for _ in range(30):
            eta = np.clip(D @ b, -30, 30)
            pr = 1.0 / (1.0 + np.exp(-eta))
            gr = D.T @ (w * (y - pr)) - L @ b
            Hm = D.T @ (D * (w * pr * (1 - pr))[:, None]) + L
            try:
                st = np.linalg.solve(Hm, gr)
            except np.linalg.LinAlgError:
                return np.full(3, np.nan)
            b += st
            if np.abs(st).max() < 1e-6:
                break
    out = []
    for j in range(3):
        Dj = D.copy(); Dj[:, -2] = float(j == 1); Dj[:, -1] = float(j == 2)
        pr = Dj @ b
        if logit:
            pr = 1.0 / (1.0 + np.exp(-np.clip(pr, -30, 30)))
        out.append(float((w * pr).sum() / w.sum()))
    return np.array(out)


def wquant(x: np.ndarray, w: np.ndarray, q: float) -> float:
    m = (w > 0) & np.isfinite(x)
    if not m.any():
        return float("nan")
    o = np.argsort(x[m])
    xs, cw = x[m][o], np.cumsum(w[m][o])
    return float(xs[min(np.searchsorted(cw, q * cw[-1], "left"), xs.size - 1)])


# bootstrap structure (set in main; inherited by forked workers)
NSEQ = 0
SCENE_OF_SEQ = np.zeros(0, np.int64)
NSCENE = 0


def boot_items(items: Dict[str, Callable[[np.ndarray], np.ndarray]], boot: int, seed: int = 0) -> Dict[str, Any]:
    """items: name -> f(cw) with cw = per-sequence weight vector, returning a 3-vector (per tercile).  Returns point +
    sequence-bootstrap CI (main) + scene-cluster bootstrap CI + NaN-draw fractions."""
    pts = {k: np.asarray(f(np.ones(NSEQ)), float) for k, f in items.items()}
    res = {}
    for mode in ("seq", "scene"):
        rng = np.random.default_rng(seed)
        bs = {k: [] for k in items}
        for _ in range(boot):
            if mode == "seq":
                cw = np.bincount(rng.integers(NSEQ, size=NSEQ), minlength=NSEQ).astype(np.float64)
            else:
                cs = np.bincount(rng.integers(NSCENE, size=NSCENE), minlength=NSCENE).astype(np.float64)
                cw = cs[SCENE_OF_SEQ]
            for k, f in items.items():
                bs[k].append(np.asarray(f(cw), float))
        res[mode] = {k: (np.array(v).reshape(-1, 3) if boot else np.zeros((0, 3))) for k, v in bs.items()}

    def ci(v):
        if not v.size or not np.isfinite(v).any():
            return [float("nan")] * 2
        return [float(np.nanpercentile(v, 2.5)), float(np.nanpercentile(v, 97.5))]

    out = {}
    for k in items:
        p = pts[k]
        B, Bs = res["seq"][k], res["scene"][k]
        o = {f"T{j + 1}": [float(p[j])] + ci(B[:, j]) for j in range(3)}
        o["T3-T1"] = [float(p[2] - p[0])] + ci(B[:, 2] - B[:, 0])
        o["scene_ci"] = {**{f"T{j + 1}": ci(Bs[:, j]) for j in range(3)}, "T3-T1": ci(Bs[:, 2] - Bs[:, 0])}
        nf = {m_: float(np.mean(~np.isfinite(X[:, 2] - X[:, 0]))) if X.size else float("nan")
              for m_, X in (("seq", B), ("scene", Bs))}
        o["nan_draw_frac_T3-T1"] = nf
        o["flag_nan"] = bool(any(np.isfinite(v) and v > NAN_FLAG for v in nf.values()))
        out[k] = o
    return out


def analyse(Wt: np.ndarray, seq: np.ndarray, ter: np.ndarray, boot: int) -> Dict[str, Any]:
    g = lambda c: Wt[:, W_(c)]  # noqa: E731
    area, osp, rrg = g("area"), g("obj_speed"), g("rel_ring")
    ev, evb = g("ev"), g("ev_bbox")
    eva, evba = g("ev_ad"), g("ev_bbox_ad")
    evs, evbs = g("ev_s"), g("ev_bbox_s")
    with np.errstate(invalid="ignore", divide="ignore"):
        scr = np.where(evb > 0, ev / evb, np.nan)
        scr_a = np.where(evba > 0, eva / evba, np.nan)
        scr_s = np.where(evbs > 0, evs / evbs, np.nan)
        ring_d = np.where(g("ring_px_ad") > 0, g("ring_ev_ad") / g("ring_px_ad"), np.nan)
        obj_d = np.where(g("dil_px_ad") > 0, eva / g("dil_px_ad"), np.nan)
        contrast = np.log10((obj_d + EPS_D) / (ring_d + EPS_D))
    lev, leva, levs = np.log10(ev + 1.0), np.log10(eva + 1.0), np.log10(evs + 1.0)
    low_a200, low_a50 = (eva < 200).astype(float), (eva < 50).astype(float)
    lscr_a = np.where(np.isfinite(scr_a), (scr_a < LOW_SCR).astype(float), np.nan)
    lscr = np.where(np.isfinite(scr), (scr < LOW_SCR).astype(float), np.nan)
    lscr_s = np.where(np.isfinite(scr_s), (scr_s < LOW_SCR).astype(float), np.nan)
    depth_ring = g("ring_depth_frac") >= 0.5
    res: Dict[str, Any] = {}
    for cname, csel in (("moving", g("cls") == 2), ("not_moving", g("cls") < 2), ("all", np.ones(len(Wt), bool))):
        base = csel & (ter >= 0)
        if not base.any():
            res[cname] = {"empty": True}
            continue

        def edges(x):
            xs = x[csel & np.isfinite(x)]
            return np.quantile(xs, [1 / 3, 2 / 3]) if xs.size >= 9 else np.array([np.inf, np.inf])
        sz_e, rs_e, os_e = edges(area), edges(rrg), edges(osp)
        sz, rsb, osb = qbin(area, sz_e), qbin(rrg, rs_e), qbin(osp, os_e)
        strat_r = np.where((sz >= 0) & (rsb >= 0), sz * 3 + rsb, -1)
        strat_o = np.where((sz >= 0) & (osb >= 0), sz * 3 + osb, -1)
        nS = 9

        def support(strat, sel):
            return np.array([all(((strat == s) & sel & (ter == j)).sum() >= MIN_CELL for j in range(3))
                             for s in range(nS)])
        okr, oko, okr_d = support(strat_r, base), support(strat_o, base), support(strat_r, base & depth_ring)
        # regression designs (rows with finite speed)
        rows_o = base & np.isfinite(osp) & (area > 0)
        rows_r = base & np.isfinite(rrg) & (area > 0)
        Zo = design(area[rows_o], osp[rows_o]) if rows_o.sum() > 20 else None
        Zr = design(area[rows_r], rrg[rows_r]) if rows_r.sum() > 20 else None

        def reg(y, rows, Zm, logit):
            if Zm is None:
                return lambda cw: np.full(3, np.nan)
            fy = np.isfinite(y[rows])
            yy, Z2, tt, sq = y[rows][fy], Zm[fy], ter[rows][fy], seq[rows][fy]
            return lambda cw: reg_std(yy, Z2, tt, cw[sq], logit)

        B = lambda f: (lambda cw: f(cw[seq]))  # noqa: E731
        bt = lambda v, s: B(lambda w: by_ter(ter, v, s, w))  # noqa: E731
        sr = lambda v, s=base: B(lambda w: std_ter(ter, v, s, strat_r, nS, okr, w))  # noqa: E731
        so = lambda v, s=base: B(lambda w: std_ter(ter, v, s, strat_o, nS, oko, w))  # noqa: E731
        sd = lambda v, s=base & depth_ring: B(lambda w: std_ter(ter, v, s, strat_r, nS, okr_d, w))  # noqa: E731
        slow_o = osp < SLOW
        slow_r = rrg < SLOW
        fin_o, fin_r = np.isfinite(osp), np.isfinite(rrg)
        items = {
            "n_windows": B(lambda w: np.bincount(ter[base], w[base], 3)),
            # low-event shares (P2 headline uses the adaptive mask)
            "low_ev_lt50_adaptive": bt(low_a50, base),
            "low_ev_lt200_adaptive": bt(low_a200, base),
            "low_ev_lt50_tight": bt((ev < 50).astype(float), base),
            "low_ev_lt200_tight": bt((ev < 200).astype(float), base),
            "low_ev_lt200_short2.5ms": bt((evs < 200).astype(float), base),
            "low_scr_lt0.5_adaptive": bt(lscr_a, base),
            "low_scr_lt0.5_tight": bt(lscr, base),
            "low_scr_lt0.5_short2.5ms": bt(lscr_s, base),
            "low_ev200_and_low_scr_adaptive": bt(np.where(np.isfinite(scr_a), low_a200 * lscr_a, np.nan), base),
            "bbox_without_events": bt((evb == 0).astype(float), base),
            # means
            "mean_log10_ev_adaptive": bt(leva, base),
            "mean_log10_ev_tight": bt(lev, base),
            "mean_log10_ev_short2.5ms": bt(levs, base),
            "mean_scr_adaptive": bt(scr_a, base),
            "mean_scr_tight": bt(scr, base),
            "mean_scr_short2.5ms": bt(scr_s, base),
            "mean_log10_contrast_adaptive": bt(contrast, base),
            "mean_ring_density_adaptive": bt(ring_d, base),
            "mean_obj_density_adaptive": bt(obj_d, base),
            "mean_log10_area": bt(np.log10(area), base),
            "mean_obj_speed": bt(osp, base),
            "mean_rel_ring": bt(rrg, base),
            "mean_bg_speed": bt(g("bg_speed"), base),
            "mean_guard_px": bt(g("g_ad"), base),
            "mean_ring_depth_frac": bt(g("ring_depth_frac"), base),
            # slow (moving with the camera / silenced)
            "share_obj_speed_lt20": bt(slow_o.astype(float), base & fin_o),
            "share_rel_ring_lt20": bt(slow_r.astype(float), base & fin_r),
            "n_obj_speed_lt20": B(lambda w: np.bincount(ter[base & slow_o], w[base & slow_o], 3)),
            "n_rel_ring_lt20": B(lambda w: np.bincount(ter[base & slow_r], w[base & slow_r], 3)),
            "mean_log10_ev_adaptive_obj_speed_lt20": bt(leva, base & slow_o),
            "low_ev_lt200_adaptive_obj_speed_lt20": bt(low_a200, base & slow_o),
            "mean_log10_ev_adaptive_obj_speed_ge20": bt(leva, base & fin_o & ~slow_o),
            "mean_log10_ev_adaptive_rel_ring_lt20": bt(leva, base & slow_r),
            "low_ev_lt200_adaptive_rel_ring_lt20": bt(low_a200, base & slow_r),
            "mean_log10_ev_adaptive_rel_ring_ge20": bt(leva, base & fin_r & ~slow_r),
            # stratified at fixed size x rel_ring (class-specific terciles)
            "std_sizeXrel_mean_log10_ev_adaptive": sr(leva),
            "std_sizeXrel_low_ev_lt200_adaptive": sr(low_a200),
            "std_sizeXrel_mean_scr_adaptive": sr(scr_a),
            "std_sizeXrel_low_scr_adaptive": sr(lscr_a),
            "std_sizeXrel_mean_log10_contrast": sr(contrast),
            "std_sizeXrel_mean_scr_tight": sr(scr),
            "std_sizeXrel_mean_rel_ring": sr(rrg),
            "std_sizeXrel_mean_log10_area": sr(np.log10(area)),
            "std_sizeXrel_depthring_mean_log10_ev_adaptive": sd(leva),
            "std_sizeXrel_depthring_mean_scr_adaptive": sd(scr_a),
            "std_sizeXrel_depthring_mean_rel_ring": sd(rrg),
            # stratified at fixed size x object image speed
            "std_sizeXobjspeed_mean_log10_ev_adaptive": so(leva),
            "std_sizeXobjspeed_low_ev_lt200_adaptive": so(low_a200),
            "std_sizeXobjspeed_mean_scr_adaptive": so(scr_a),
            "std_sizeXobjspeed_low_scr_adaptive": so(lscr_a),
            "std_sizeXobjspeed_mean_log10_contrast": so(contrast),
            "std_sizeXobjspeed_mean_scr_tight": so(scr),
            "std_sizeXobjspeed_mean_obj_speed": so(osp),
            "std_sizeXobjspeed_mean_log10_area": so(np.log10(area)),
            # regression standardisation (all class windows, extrapolating)
            "reg_objspeed_mean_log10_ev_adaptive": reg(leva, rows_o, Zo, False),
            "reg_objspeed_mean_scr_adaptive": reg(scr_a, rows_o, Zo, False),
            "reg_objspeed_mean_log10_contrast": reg(contrast, rows_o, Zo, False),
            "reg_objspeed_low_ev_lt200_adaptive": reg(low_a200, rows_o, Zo, True),
            "reg_objspeed_low_scr_adaptive": reg(lscr_a, rows_o, Zo, True),
            "reg_rel_mean_log10_ev_adaptive": reg(leva, rows_r, Zr, False),
            "reg_rel_mean_scr_adaptive": reg(scr_a, rows_r, Zr, False),
            "reg_rel_low_ev_lt200_adaptive": reg(low_a200, rows_r, Zr, True),
            "reg_rel_low_scr_adaptive": reg(lscr_a, rows_r, Zr, True),
        }
        r = boot_items(items, boot)

        def insup(strat, ok, sel):
            s_ = sel & base
            return float(np.isin(strat[s_], np.nonzero(ok)[0]).mean()) if s_.any() else float("nan")
        r["support"] = {"class_edges": {"size_px": sz_e.tolist(), "rel_ring_pxs": rs_e.tolist(),
                                        "obj_speed_pxs": os_e.tolist()},
                        "strata_size_x_rel_ring_used": int(okr.sum()), "strata_size_x_obj_speed_used": int(oko.sum()),
                        "strata_size_x_rel_ring_depthring_used": int(okr_d.sum()),
                        "share_windows_in_support_rel": insup(strat_r, okr, np.ones_like(base)),
                        "share_windows_in_support_obj": insup(strat_o, oko, np.ones_like(base)),
                        "share_low_ev200_windows_in_support_rel": insup(strat_r, okr, eva < 200),
                        "share_low_ev200_windows_in_support_obj": insup(strat_o, oko, eva < 200),
                        "share_low_ev50_windows_in_support_rel": insup(strat_r, okr, eva < 50),
                        "share_low_scr_windows_in_support_obj": insup(strat_o, oko, lscr_a == 1),
                        "n_low_ev200_windows": int((base & (eva < 200)).sum()),
                        "n_low_ev50_windows": int((base & (eva < 50)).sum()),
                        "regression_rows_objspeed": int(rows_o.sum()), "regression_rows_rel": int(rows_r.sum())}
        r["ev50_adaptive_quantiles"] = {f"T{j + 1}": [float(v) for v in np.quantile(eva[base & (ter == j)], QS)]
                                        if (base & (ter == j)).any() else [] for j in range(3)}
        r["scr_adaptive_quantiles"] = {f"T{j + 1}": [float(v) for v in np.nanquantile(scr_a[base & (ter == j)], QS)]
                                       if np.isfinite(scr_a[base & (ter == j)]).any() else [] for j in range(3)}
        res[cname] = r
    return res


def run_stats(RR_: np.ndarray, rseq: np.ndarray, FL: np.ndarray, fseq: np.ndarray, SG: np.ndarray, sgseq: np.ndarray,
              cuts: np.ndarray, boot: int) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    rter = tercile(RR_[:, 3], cuts) if RR_.size else np.zeros(0, np.int64)
    fter = tercile(FL[:, 1], cuts) if FL.size else np.zeros(0, np.int64)
    nfix = len(FLCOLS_FIXED)
    for cname, cr_sel, cf_sel in (("moving", RR_[:, 4] == 2, FL[:, 2] == 2), ("all", np.ones(len(RR_), bool),
                                                                               np.ones(len(FL), bool))):
        fa = FL[cf_sel, 3]
        sz_e = np.quantile(fa, [1 / 3, 2 / 3]) if fa.size >= 9 else np.array([np.inf, np.inf])
        rsz = qbin(RR_[:, 5], sz_e); fsz = qbin(FL[:, 3], sz_e)
        for ti, thr in enumerate(LOW_EV):
            rsel = cr_sel & (RR_[:, 0] == thr)
            d: Dict[str, Any] = {"size_edges_px": sz_e.tolist()}
            for j in range(3):
                m = rsel & (rter == j)
                L, Lu = RR_[m, 1], RR_[m & (RR_[:, 2] == 0), 1]
                d[f"T{j + 1}"] = {"n_runs": int(m.sum()), "n_uncensored": int(Lu.size),
                                 "length_ms_q": [float(v) for v in np.quantile(L, QS)] if L.size else [],
                                 "length_ms_q_uncensored": [float(v) for v in np.quantile(Lu, QS)] if Lu.size else []}
            items: Dict[str, Callable] = {}

            def lenq(q, extra=None, rs=rsel):
                sel = rs if extra is None else rs & extra
                return lambda cw: np.array([wquant(RR_[:, 1], cw[rseq] * (sel & (rter == j)), q) for j in range(3)])

            def rate_ge(Lm, extra_r=None, extra_f=None, rs=rsel, fs0=cf_sel):
                sr_ = rs & (RR_[:, 1] >= Lm) & (rter >= 0)
                sf_ = fs0 & (fter >= 0)
                if extra_r is not None:
                    sr_ = sr_ & extra_r; sf_ = sf_ & extra_f

                def f(cw):
                    num = np.bincount(rter[sr_], cw[rseq][sr_], 3)
                    den = np.bincount(fter[sf_], (cw[fseq] * FL[:, 0])[sf_], 3)
                    with np.errstate(invalid="ignore", divide="ignore"):
                        return num / den * 60.0
                return f

            def tshare(col, extra_f=None, fs0=cf_sel):
                m = fs0 & (fter >= 0) if extra_f is None else fs0 & (fter >= 0) & extra_f

                def f(cw):
                    w = cw[fseq] * FL[:, 0]
                    num = np.bincount(fter[m], (w * FL[:, col])[m], 3); den = np.bincount(fter[m], w[m], 3)
                    with np.errstate(invalid="ignore", divide="ignore"):
                        return num / den
                return f
            items["len_median_ms"] = lenq(0.5)
            items["len_p75_ms"] = lenq(0.75)
            items["len_median_ms_uncensored"] = lenq(0.5, RR_[:, 2] == 0)
            items["runs_ge100ms_per_object_min"] = rate_ge(100.0)
            items["runs_ge250ms_per_object_min"] = rate_ge(250.0)
            for li, Lm in enumerate(RUN_L_MS):
                col = nfix + ti * len(RUN_L_MS) + li
                items[f"time_share_in_runs_ge{int(Lm)}ms"] = tshare(col)
            items["object_seconds"] = (lambda cw, fs=cf_sel: np.bincount(fter[fs & (fter >= 0)],
                                                                        (cw[fseq] * FL[:, 0])[fs & (fter >= 0)], 3))
            col100 = nfix + ti * len(RUN_L_MS)
            for s in range(3):
                items[f"size{s + 1}_time_share_in_runs_ge100ms"] = tshare(col100, fsz == s)
                items[f"size{s + 1}_len_median_ms"] = lenq(0.5, rsz == s)
                items[f"size{s + 1}_runs_ge100ms_per_object_min"] = rate_ge(100.0, rsz == s, fsz == s)
            d["boot"] = boot_items(items, boot)
            out[f"thr{int(thr)}_{cname}"] = d
    # segment ends
    sgter = tercile(SG[:, 3], cuts) if SG.size else np.zeros(0, np.int64)
    seg: Dict[str, Any] = {}
    for cname, sel in (("moving", SG[:, 0] == 2), ("all", np.ones(len(SG), bool))):
        e = {}
        for j in range(3):
            m = sel & (sgter == j)
            e[f"T{j + 1}"] = {"n_segments": int(m.sum()),
                             "interior_end": int((m & (SG[:, 1] == 0)).sum()),
                             "border_end": int((m & (SG[:, 1] == 1)).sum()),
                             "sequence_end": int((m & (SG[:, 1] == 2)).sum()),
                             "segment_length_ms_q": [float(v) for v in np.quantile(SG[m, 2], QS)] if m.any() else []}
        m = sel
        e["all_terciles"] = {"n_segments": int(m.sum()), "interior_end": int((m & (SG[:, 1] == 0)).sum()),
                             "border_end": int((m & (SG[:, 1] == 1)).sum()),
                             "sequence_end": int((m & (SG[:, 1] == 2)).sum())}
        seg[cname] = e
    out["segment_ends"] = seg
    return out


def no_nan(v):
    if isinstance(v, float):
        return v if np.isfinite(v) else None
    if isinstance(v, dict):
        return {k: no_nan(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [no_nan(x) for x in v]
    if isinstance(v, np.generic):
        return no_nan(v.item())
    if isinstance(v, np.ndarray):
        return no_nan(v.tolist())
    return v


def is_pct(k: str) -> bool:
    return (("low_ev" in k or "low_scr" in k or k.startswith("share_") or "bbox_without" in k or "time_share" in k)
            and "log10" not in k)


def fmt(r, scale=100.0, f="{:.1f}"):
    return f"{f.format(r[0] * scale)} [{f.format(r[1] * scale)}, {f.format(r[2] * scale)}]"


def report_items(d: Dict[str, Any], indent: str = "    ") -> None:
    for k, v in d.items():
        if not isinstance(v, dict) or "T1" not in v or "scene_ci" not in v:
            continue
        sc, ff = (100.0, "{:.1f}") if is_pct(k) else (1.0, "{:.3f}")
        if k.startswith("n_") or k == "object_seconds":
            sc, ff = 1.0, "{:.0f}"
        s = v["scene_ci"]["T3-T1"]
        sstr = f"[{ff.format(s[0] * sc)}, {ff.format(s[1] * sc)}]" if s[0] is not None and np.isfinite(s[0]) else "[nan]"
        flag = " NANFLAG" if v.get("flag_nan") else ""
        print(f"{indent}{k:46s} {'%' if sc == 100.0 else ' '} T1 {fmt(v['T1'], sc, ff)}  T2 {fmt(v['T2'], sc, ff)}  "
              f"T3 {fmt(v['T3'], sc, ff)}  T3-T1 {fmt(v['T3-T1'], sc, ff)} scene {sstr}{flag}")


def report(tag: str, res: Dict[str, Any]) -> None:
    print(f"\n=== {tag}")
    for cname, r in res.items():
        if r.get("empty"):
            print(f"  [{cname}] empty")
            continue
        n = r["n_windows"]
        print(f"  [{cname}] windows T1/T2/T3 = {n['T1'][0]:.0f}/{n['T2'][0]:.0f}/{n['T3'][0]:.0f}; support {r['support']}")
        report_items(r)
        print(f"    ev50 adaptive quantiles {r['ev50_adaptive_quantiles']}")


# ============================================================================ main
_G: Dict[str, Any] = {}


def task(name: str) -> Tuple[str, Dict[str, Any]]:
    t0 = time.time()
    if name == "runs":
        o = run_stats(_G["RR"], _G["rseq"], _G["FL"], _G["fseq"], _G["SG"], _G["sgseq"], _G["cuts_rot"], _G["boot"])
    else:
        o = analyse(_G["Wt"], _G["seq"], _G["ter"][name], _G["boot"])
    print(f"  task {name} done in {time.time() - t0:.0f} s", flush=True)
    return name, o


def main() -> None:
    global NSEQ, SCENE_OF_SEQ, NSCENE
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0, help="first N sequences (eval first, then train)")
    ap.add_argument("--seqs", default="")
    ap.add_argument("--out", default="evimo2_m2.json")
    ap.add_argument("--workers", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", "1")))
    ap.add_argument("--boot", type=int, default=N_BOOT)
    a = ap.parse_args()
    jobs = [(d, sp) for sp in ("eval", "train") for d in sorted(glob.glob(os.path.join(ROOT, sp, "*/")))]
    if a.seqs:
        jobs = [j for j in jobs if any(s in j[0] for s in a.seqs.split(","))]
    if a.limit:
        jobs = jobs[:a.limit]
    print(f"{len(jobs)} sequences, {a.workers} workers", flush=True)
    t0 = time.time()
    rs: List[Dict[str, Any]] = []
    if a.workers > 1 and len(jobs) > 1:
        with mp.get_context("fork").Pool(min(a.workers, len(jobs))) as pl:
            for r in pl.imap_unordered(seq_rows, jobs):
                print(f"  done {r['name']} ({r['split']}) {len(r['frm'])} frames {len(r['obj'])} obj-frames "
                      f"in {r['time_s']:.0f} s {r['cnt']}", flush=True)
                rs.append(r)
    else:
        for j in jobs:
            r = seq_rows(j)
            print(f"  done {r['name']} ({r['split']}) {len(r['frm'])} frames {len(r['obj'])} obj-frames "
                  f"in {r['time_s']:.0f} s {r['cnt']}", flush=True)
            rs.append(r)
    order = {os.path.basename(j[0].rstrip("/")): k for k, j in enumerate(jobs)}
    rs.sort(key=lambda r: order[r["name"]])
    nseq = len(rs)
    scenes = sorted({r["name"].split("_")[0] for r in rs})
    NSEQ = nseq
    SCENE_OF_SEQ = np.array([scenes.index(r["name"].split("_")[0]) for r in rs], np.int64)
    NSCENE = len(scenes)

    Ws, seqs, drops, RRs, rseqs, FLs, fseqs, SGs, sgseqs = [], [], 0, [], [], [], [], [], []
    for si, r in enumerate(rs):
        w, dr = windows(r)
        Ws.append(w); seqs.append(np.full(len(w), si)); drops += dr
        rr, fl, sg = runs(r)
        RRs.append(np.array(rr, np.float64).reshape(-1, len(RCOLS))); rseqs.append(np.full(len(rr), si))
        FLs.append(fl); fseqs.append(np.full(len(fl), si))
        SGs.append(np.array(sg, np.float64).reshape(-1, len(SEGCOLS))); sgseqs.append(np.full(len(sg), si))
    Wt = np.concatenate(Ws); seq = np.concatenate(seqs)
    RR_ = np.concatenate(RRs); rseq = np.concatenate(rseqs)
    FL = np.concatenate(FLs); fseq = np.concatenate(fseqs)
    SG = np.concatenate(SGs); sgseq = np.concatenate(sgseqs)
    print(f"{len(Wt)} object windows ({drops} dropped, < {MIN_COVER * 1000:.0f} ms cover), {len(RR_)} runs, "
          f"{len(FL)} object frames, {len(SG)} segments; {nseq} sequences in {NSCENE} scenes {scenes}", flush=True)
    for cl in (0, 1, 2):
        print(f"  class {cl}: {(Wt[:, W_('cls')] == cl).sum()} windows", flush=True)

    camr, vc = Wt[:, W_("cam_rot")], Wt[:, W_("vcam")]
    fin = np.isfinite(camr)
    cuts_rot = np.quantile(camr[fin], [1 / 3, 2 / 3])
    cuts_v = np.quantile(vc[np.isfinite(vc)], [1 / 3, 2 / 3])
    ter_g = tercile(camr, cuts_rot)
    ter_v = tercile(vc, cuts_v)
    ter_s = np.full(len(Wt), -1, np.int64)
    cuts_seq = {}
    for si in range(nseq):
        m = (seq == si) & fin
        if m.sum() >= 9:
            c = np.quantile(camr[m], [1 / 3, 2 / 3])
            cuts_seq[rs[si]["name"]] = c.tolist()
            ter_s[m] = tercile(camr[m], c)
    print(f"cuts: rotation flow px/s {cuts_rot}, camera speed m/s {cuts_v}", flush=True)

    _G.update({"Wt": Wt, "seq": seq, "ter": {"rot_global": ter_g, "rot_within_seq": ter_s, "vcam_global": ter_v},
               "RR": RR_, "rseq": rseq, "FL": FL, "fseq": fseq, "SG": SG, "sgseq": sgseq, "cuts_rot": cuts_rot,
               "boot": a.boot})
    names = ["rot_global", "rot_within_seq", "vcam_global", "runs"]
    t1 = time.time()
    if a.workers > 1:
        with mp.get_context("fork").Pool(min(a.workers, len(names))) as pl:
            done = dict(pl.map(task, names, chunksize=1))
    else:
        done = dict(task(nm) for nm in names)
    print(f"statistics in {time.time() - t1:.0f} s", flush=True)
    out_res = {k: done[k] for k in names[:3]}
    rstat = done["runs"]
    for tag in names[:3]:
        report(tag, out_res[tag])
    print("\n=== low-event runs, adaptive-mask count (terciles of rotation flow, global cuts)")
    for k, d in rstat.items():
        if k == "segment_ends":
            continue
        print(f"  [{k}] size edges {d['size_edges_px']}")
        for j in range(3):
            e = d[f"T{j + 1}"]
            print(f"    T{j + 1}: runs {e['n_runs']} (uncensored {e['n_uncensored']}), length ms q "
                  f"{[round(x) for x in e['length_ms_q']]}, uncensored q {[round(x) for x in e['length_ms_q_uncensored']]}")
        report_items(d["boot"], "      ")
    print(f"  segment ends: {json.dumps(rstat['segment_ends'])}")

    per_seq = {}
    for si, r in enumerate(rs):
        m = seq == si
        ev = Wt[m, W_("ev_ad")]
        mm = m & (Wt[:, W_("cls")] == 2)
        per_seq[r["name"]] = {"split": r["split"], "windows": int(m.sum()), "moving_windows": int(mm.sum()),
                              "cnt": r["cnt"], "time_s": r["time_s"],
                              "cam_rot_median": float(np.nanmedian(camr[m])) if np.isfinite(camr[m]).any() else None,
                              "low_ev_lt50_adaptive": float(np.mean(ev < 50)) if m.any() else None,
                              "low_ev_lt200_adaptive": float(np.mean(ev < 200)) if m.any() else None,
                              "moving_low_ev_lt200_adaptive": float(np.mean(Wt[mm, W_("ev_ad")] < 200))
                              if mm.any() else None,
                              "ev50_adaptive_median": float(np.median(ev)) if m.any() else None}
    print("\nper sequence:", json.dumps(no_nan(per_seq)))
    os.makedirs(OUT_DIR, exist_ok=True)
    out = {"config": {"root": ROOT, "limit": a.limit, "seqs": a.seqs, "boot": a.boot, "n_sequences": nseq,
                      "scenes": scenes, "min_obj_px": MIN_OBJ_PX, "guard_px": G, "guard_adaptive_px": [G_MIN, G_MAX],
                      "short_half_s": SHORT_HALF, "ring_px": RR, "win_s": WIN, "min_cover_s": MIN_COVER,
                      "low_ev": list(LOW_EV), "low_scr": LOW_SCR, "slow_pxs": SLOW, "run_L_ms": list(RUN_L_MS),
                      "min_cell": MIN_CELL, "nan_flag": NAN_FLAG},
           "definitions": __doc__,
           "cuts": {"rot_global_pxs": cuts_rot.tolist(), "vcam_global_mps": cuts_v.tolist(), "rot_within_seq": cuts_seq},
           "n_windows": int(len(Wt)), "dropped_windows": int(drops), "n_runs": int(len(RR_)),
           "windows": out_res, "runs": rstat, "per_sequence": per_seq,
           "window_table": {"cols": list(WCOLS) + ["seq"], "seq_names": [r["name"] for r in rs],
                            "rows": np.column_stack([Wt, seq]).tolist()},
           "run_table": {"cols": list(RCOLS) + ["seq"], "rows": np.column_stack([RR_, rseq]).tolist()},
           "segment_table": {"cols": list(SEGCOLS) + ["seq"], "rows": np.column_stack([SG, sgseq]).tolist()}}
    path = os.path.join(OUT_DIR, a.out)
    tmp = f"{path}.{os.getpid()}.tmp"
    with open(tmp, "w") as fh:
        json.dump(no_nan(out), fh, allow_nan=False)
    os.replace(tmp, path)
    print(f"\nwrote {path} ({os.path.getsize(path) / 1e6:.1f} MB) in {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()

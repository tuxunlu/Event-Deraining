"""Event-extent check: is the box-quality loss a detector fault or a labelling convention?  Measurement only (CPU).

    RVT_DATA=rvt_etram sbatch -J ext_etram --mem=32G --time=6:00:00 cpu_job.sbatch event_extent.py --dataset etram \
        --run etram_tespec_s0 --out measure/loc/ext_etram_tespec_s0.json
    (640x360 run: also ETRAM_RES=half)
    sbatch -J ext_1mpx --mem=32G --time=10:00:00 cpu_job.sbatch event_extent.py --dataset onempx --run onempx_tespec \
        --out measure/loc/ext_onempx_tespec.json

For every HIT (GT box matched by a detection >= 0.3 at IoU >= 0.5, as loc_breakdown.py), in the label's own 50 ms window
(the window that ends at the label time; the counts the detector saw last):
    region   union of GT and detected box, widened by a quarter of its longer side per side
    ring     that union widened by three quarters of its longer side, minus the region; background = median count per
             ring cell
    E        counts in the region minus background (>= 0), cells of OTHER labelled boxes at that time (outside the GT
             box) set to 0
    event box  the 5-95% weighted quantiles of E along x and along y (also 10-90%)
Per hit: IoU(GT, event box), IoU(det, event box), IoU(det, GT); share of E inside each box (event recall) and share of
each box's cells with E > 0 (fill); signed side errors of GT and of det against the event box (positive = the box
reaches beyond the events), normalised by the event box side.  Hits with E mass < MIN_MASS are counted, not scored
(silent objects have no event extent).

Control: the detection reflected through the GT box (same error size, direction unrelated to the events).
    sens   = IoU(GT, E) - IoU(reflected, E): can the event box see an error of the detector's size at all?
    toward = IoU(det, E) - IoU(reflected, E): > 0 when the detector's errors lean toward the events.
Reading: d = IoU(GT, E) - IoU(det, E).  d > 0: the label follows the events and the detector does not (detector
fault, worth attacking).  d < 0: the detector follows the events and the label does not (labelling convention; no
event model can recover it).  Reported per group, for all hits and for loose hits (IoU(det, GT) < 0.75), with a
per-sequence bootstrap interval of the mean d."""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from typing import Dict, List

import numpy as np

SHARED_HOSTS = "/fs/nexus-scratch/tuxunlu/git/event-based-deraining/adaptive_perception/hosts"   # ledger, loaders
for p_ in (SHARED_HOSTS, os.path.dirname(os.path.abspath(__file__))):
    if p_ not in sys.path:
        sys.path.insert(0, p_)
import first_detection_ledger as fl  # noqa: E402

RUNS, TAU = fl.RUNS, fl.TAU
MIN_MASS = 10.0
QS = (0.05, 0.10)
N_BOOT = 1000
COLS = ("iou_gt_e", "iou_det_e", "iou_det_gt", "rec_gt", "rec_det", "fill_gt", "fill_det",
        "gL", "gR", "gT", "gB", "dL", "dR", "dT", "dB", "iou_gt_e10", "iou_det_e10", "mass", "iou_ref_e", "iou_ref_e10",
        "iou_ref_gt")


def iou1(a, b) -> float:
    iw = min(a[2], b[2]) - max(a[0], b[0]); ih = min(a[3], b[3]) - max(a[1], b[1])
    if iw <= 0 or ih <= 0:
        return 0.0
    i = iw * ih
    return float(i / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i))


def wq(c: np.ndarray, q: float) -> float:
    """Weighted quantile position (in cell-edge units) of a 1-D mass profile c over cells 0..n-1."""
    cs = np.cumsum(c)
    t = q * cs[-1]
    i = min(int(np.searchsorted(cs, t, "left")), len(c) - 1)
    prev = cs[i - 1] if i > 0 else 0.0
    return i + (t - prev) / max(c[i], 1e-9)


def cell_frac(box, y0, x0, shape) -> np.ndarray:
    """(h, w) fraction of each region cell covered by box (x0, y0, x1, y1 in grid units)."""
    h, w = shape
    xs = np.arange(w) + x0; ys = np.arange(h) + y0
    fx = np.clip(np.minimum(xs + 1, box[2]) - np.maximum(xs, box[0]), 0, 1)
    fy = np.clip(np.minimum(ys + 1, box[3]) - np.maximum(ys, box[1]), 0, 1)
    return fy[:, None] * fx[None, :]


def reflect(g, d):
    """The detection mirrored through the GT box: centre 2 c_g - c_d, log size 2 log s_g - log s_d.  Same error size
    as the detection (IoU to GT about equal), direction unrelated to the events: the instrument's control."""
    gw, gh, dw, dh = g[2] - g[0], g[3] - g[1], d[2] - d[0], d[3] - d[1]
    cx = (g[0] + g[2]) - (d[0] + d[2]) / 2; cy = (g[1] + g[3]) - (d[1] + d[3]) / 2
    rw, rh = gw * gw / max(dw, 1e-6), gh * gh / max(dh, 1e-6)
    return (cx - rw / 2, cy - rh / 2, cx + rw / 2, cy + rh / 2)


def measure(S: np.ndarray, g, d, others: List) -> np.ndarray:
    H, W = S.shape
    out = np.full(len(COLS), np.nan)
    r = reflect(g, d)
    U = (min(g[0], d[0], r[0]), min(g[1], d[1], r[1]), max(g[2], d[2], r[2]), max(g[3], d[3], r[3]))
    side = max(U[2] - U[0], U[3] - U[1])

    def clip(b, m):
        return (int(np.clip(np.floor(b[0] - m), 0, W - 1)), int(np.clip(np.floor(b[1] - m), 0, H - 1)),
                int(np.clip(np.ceil(b[2] + m), 1, W)), int(np.clip(np.ceil(b[3] + m), 1, H)))
    rx0, ry0, rx1, ry1 = clip(U, 0.25 * side)
    ox0, oy0, ox1, oy1 = clip(U, 0.75 * side)
    if rx1 <= rx0 or ry1 <= ry0:
        return out
    outer = S[oy0:oy1, ox0:ox1].astype(np.float64)
    inner = np.zeros(outer.shape, bool); inner[ry0 - oy0:ry1 - oy0, rx0 - ox0:rx1 - ox0] = True
    ring = outer[~inner]
    bg = float(np.median(ring)) if ring.size else 0.0
    E = np.maximum(outer[inner].reshape(ry1 - ry0, rx1 - rx0) - bg, 0.0)
    if others:
        gin = cell_frac(g, ry0, rx0, E.shape) > 0
        for b in others:
            om = cell_frac(b, ry0, rx0, E.shape) > 0
            E[om & ~gin] = 0.0
    mass = float(E.sum())
    out[COLS.index("mass")] = mass
    if mass < MIN_MASS:
        return out
    px, py = E.sum(0), E.sum(1)
    boxes = {q: (rx0 + wq(px, q), ry0 + wq(py, q), rx0 + wq(px, 1 - q), ry0 + wq(py, 1 - q)) for q in QS}
    e = boxes[0.05]
    ew, eh = max(e[2] - e[0], 1e-6), max(e[3] - e[1], 1e-6)
    fg, fd = cell_frac(g, ry0, rx0, E.shape), cell_frac(d, ry0, rx0, E.shape)
    on = E > 0
    v = {"iou_gt_e": iou1(g, e), "iou_det_e": iou1(d, e), "iou_det_gt": iou1(d, g),
         "rec_gt": float((E * fg).sum() / mass), "rec_det": float((E * fd).sum() / mass),
         "fill_gt": float((on * fg).sum() / max(fg.sum(), 1e-9)), "fill_det": float((on * fd).sum() / max(fd.sum(), 1e-9)),
         "gL": (e[0] - g[0]) / ew, "gR": (g[2] - e[2]) / ew, "gT": (e[1] - g[1]) / eh, "gB": (g[3] - e[3]) / eh,
         "dL": (e[0] - d[0]) / ew, "dR": (d[2] - e[2]) / ew, "dT": (e[1] - d[1]) / eh, "dB": (d[3] - e[3]) / eh,
         "iou_gt_e10": iou1(g, boxes[0.10]), "iou_det_e10": iou1(d, boxes[0.10]), "mass": mass,
         "iou_ref_e": iou1(r, e), "iou_ref_e10": iou1(r, boxes[0.10]), "iou_ref_gt": iou1(r, g)}
    for k, x in v.items():
        out[COLS.index(k)] = x
    return out


def stats(v: np.ndarray) -> Dict:
    v = v[np.isfinite(v)]
    if len(v) == 0:
        return {"n": 0}
    return {"n": int(len(v)), "mean": float(v.mean()), "median": float(np.median(v)),
            "p25": float(np.percentile(v, 25)), "p75": float(np.percentile(v, 75))}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=("etram", "onempx"))
    ap.add_argument("--run", required=True)
    ap.add_argument("--split", default="test")
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    t0 = time.time()
    ds = fl.Etram(a.run, a.split) if a.dataset == "etram" else fl.OneMpx(a.run, a.split)
    ho = ds.ho
    seqs = ds.seqs()
    if a.limit:
        seqs = seqs[:a.limit]
    out_path = a.out if os.path.isabs(a.out) else os.path.join(RUNS, a.out)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    print(f"{a.dataset} {a.run}: {len(seqs)} sequences, grid {ds.H}x{ds.W}, out {out_path}", flush=True)
    C: Dict[str, List[np.ndarray]] = {k: [] for k in ("seq", "size", "cls", "speed", "M")}
    for si, s in enumerate(seqs):
        L = ds.load(s)
        m = L["m"]
        ga, gte, win, speed, dtf = L["ga"], L["ga"][m], L["win"][m], L["speed"][m], L["dtf"]
        mi = ho.match_idx(gte, dtf, TAU)
        h = np.nonzero(mi >= 0)[0]
        if len(h) == 0:
            continue
        G, D, A = ho.xyxy(gte[h]), ho.xyxy(dtf[mi[h]]), ho.xyxy(ga)
        o = np.argsort(ga["t"], kind="stable")
        at_t = {int(ga["t"][o[p]]): o[p:q] for p, q in fl.groups(ga["t"][o])}
        need = np.zeros(int(win[h].max()) + 1, bool); need[win[h]] = True
        hw = win[h]
        oh = np.argsort(hw, kind="stable")
        by_w = {int(hw[oh[p]]): oh[p:q] for p, q in fl.groups(hw[oh])}
        M = np.full((len(h), len(COLS)), np.nan)
        for w, S in ds.windows(s, need):
            for k in by_w.get(w, ()):
                i = h[k]
                oth = [A[j] for j in at_t.get(int(gte["t"][i]), ()) if ga["track_id"][j] != gte["track_id"][i]]
                M[k] = measure(S, G[k], D[k], oth)
        C["seq"].append(np.full(len(h), si)); C["size"].append(np.sqrt(gte["w"][h].astype(np.float64) * gte["h"][h]))
        C["cls"].append(gte["class_id"][h].astype(np.int64)); C["speed"].append(speed[h]); C["M"].append(M)
        if si % 10 == 9 or si + 1 == len(seqs):
            print(f"{si + 1}/{len(seqs)} sequences {time.time() - t0:.0f} s", flush=True)

    X = {k: np.concatenate(v) for k, v in C.items()}
    M = X["M"]
    col = {k: M[:, j] for j, k in enumerate(COLS)}
    scored = np.isfinite(col["iou_gt_e"])
    dlt = col["iou_gt_e"] - col["iou_det_e"]
    sens = col["iou_gt_e"] - col["iou_ref_e"]          # instrument sensitivity to an error of the detector's size
    tow = col["iou_det_e"] - col["iou_ref_e"]          # > 0: detector errors lean toward the events
    fin = np.isfinite(X["speed"])
    stat = fin & (X["speed"] < fl.STAT_SPEED)
    movm = fin & ~stat
    szb = np.digitize(X["size"], ds.size_edges)
    small = X["size"] < (ds.size_edges[0] if a.dataset == "etram" else 32.0)   # < 24 px at 320x180 / < 32 px at 640x360
    G_ = {"all": np.ones(len(dlt), bool), "stationary": stat, "moving": movm}
    for b, nm in enumerate(ds.size_names):
        G_[f"size {nm}"] = szb == b
    for c, nm in enumerate(ds.classes):
        G_[nm] = X["cls"] == c
    for c, nm in enumerate(ds.classes):
        G_[f"small {nm}"] = small & (X["cls"] == c)
    G_["small moving"] = small & movm
    seq_ids = np.unique(X["seq"])
    rng = np.random.default_rng(0)
    res: Dict = {"dataset": a.dataset, "run": a.run, "grid": [ds.H, ds.W], "sequences": len(seqs), "hits": int(len(dlt)),
                 "scored": int(scored.sum()), "min_mass": MIN_MASS, "groups": {}}
    print(f"hits {len(dlt)}, with event mass >= {MIN_MASS}: {int(scored.sum())}", flush=True)
    print(f"{'group':26s} {'sub':5s} {'n':>7s} {'scored':>6s} | IoU(GT,E) IoU(det,E) IoU(det,GT) | d mean [95%]          "
          f"det closer | >=.75: GT~E det~E det~GT | rec GT/det  fill GT/det", flush=True)
    for gname, gm in G_.items():
        for sub, sm in (("all", np.ones(len(dlt), bool)), ("loose", col["iou_det_gt"] < 0.75)):
            mk = gm & sm
            sc = mk & scored
            r: Dict = {"n": int(mk.sum()), "scored": int(sc.sum()),
                       "scored_share": float(sc.sum() / mk.sum()) if mk.any() else None}
            if sc.sum() >= 30:
                for k in COLS:
                    r[k] = stats(col[k][sc])
                r["d"] = stats(dlt[sc])
                r["det_closer_share"] = float((dlt[sc] < 0).mean())
                r["sens"] = stats(sens[sc]); r["toward"] = stats(tow[sc])
                r["toward_share"] = float((tow[sc] > 0).mean())
                for k in ("iou_gt_e", "iou_det_e", "iou_det_gt"):
                    r[f"{k}_ge075"] = float((col[k][sc] >= 0.75).mean())
                by = [v for v in (np.nonzero(sc & (X["seq"] == q))[0] for q in seq_ids) if len(v)]
                if len(by) > 1:
                    bs, bsn, bt = [], [], []
                    for _ in range(N_BOOT):
                        ix = np.concatenate([by[j] for j in rng.integers(0, len(by), len(by))])
                        bs.append(dlt[ix].mean()); bsn.append(sens[ix].mean()); bt.append(tow[ix].mean())
                    for nm_, v_ in (("d_mean_ci", bs), ("sens_mean_ci", bsn), ("toward_mean_ci", bt)):
                        r[nm_] = [float(np.percentile(v_, 2.5)), float(np.percentile(v_, 97.5))]
                ci = r.get("d_mean_ci", [float("nan")] * 2)
                cs_, ct_ = r.get("sens_mean_ci", [float("nan")] * 2), r.get("toward_mean_ci", [float("nan")] * 2)
                print(f"{gname:26s} {sub:5s} {r['n']:7d} {r['scored_share']:6.2f} | {r['iou_gt_e']['median']:9.3f} "
                      f"{r['iou_det_e']['median']:10.3f} {r['iou_det_gt']['median']:11.3f} | {r['d']['mean']:+.3f} "
                      f"[{ci[0]:+.3f}, {ci[1]:+.3f}] {r['det_closer_share']:6.3f} | {r['iou_gt_e_ge075']:.3f} "
                      f"{r['iou_det_e_ge075']:.3f} {r['iou_det_gt_ge075']:.3f} | {r['rec_gt']['median']:.2f}/"
                      f"{r['rec_det']['median']:.2f} {r['fill_gt']['median']:.2f}/{r['fill_det']['median']:.2f} | refl IoU(E) {r['iou_ref_e']['median']:.3f} "
                      f"sens {r['sens']['mean']:+.3f} [{cs_[0]:+.3f}, {cs_[1]:+.3f}] toward {r['toward']['mean']:+.3f} "
                      f"[{ct_[0]:+.3f}, {ct_[1]:+.3f}] ({r['toward_share']:.2f})", flush=True)
            res["groups"][f"{gname}|{sub}"] = r
    sm = small & scored
    res["sides_small"] = {k: stats(col[k][sm]) for k in ("gL", "gR", "gT", "gB", "dL", "dR", "dT", "dB")}
    print("side errors vs event box, median (positive = box reaches beyond the events), small hits:", flush=True)
    print("  " + "  ".join(f"{k} {v.get('median', float('nan')):+.3f}" for k, v in res["sides_small"].items()), flush=True)
    json.dump(fl.clean(res), open(out_path, "w"), indent=1)
    print(f"wrote {out_path} | {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()

"""EVIMO2 geometry census (MECHANISMS.md Part 3 step 1): can EVIMO2 test H1 / H4, CRW-2 G0, XAM G-A1 proxy, the
POC / OCM conflict share.  Measurement only (CPU, no model).

    cd adaptive_perception/hosts && sbatch -J ev2cen --mem=32G --time=4:00:00 --cpus-per-task=16 cpu_job.sbatch \
        ../../.claude/worktrees/event-extent-check/adaptive_perception/hosts/evimo2_census.py --out census.json
    smoke: ... evimo2_census.py --limit 2 --out census_smoke.json        (--inspect prints the on-disk layout)

Data (samsung_mono/imo, official split: 21 train, 8 eval; 640x480, radtan distortion, events in distorted pixels):
    dataset_info.npz meta['frames'][i]: 'ts', 'cam' pose (X_world = R X_cam + t; first camera pose is the origin), one
    entry per Vicon object (pose IN THE CAMERA FRAME, X_cam = R X_obj + t; z forward), 'gt_frame' when a depth / mask
    frame exists; dataset_depth.npz depth_<i> uint16 mm along the optical axis (0 = no model there);
    dataset_mask.npz mask_<i> = 1000 * object id; keys are the POSITION i in meta['frames'] (as real/evimo2_data.py).
    dataset_events_{t,xy,p}.npy: t float32 s, xy uint16.  About 60 Hz depth frames.

Definitions (where MECHANISMS.md leaves one open the simplest is taken and marked CHOSEN):
  frame flow     At depth frame i every flow is a CENTRAL difference over the previous and the next entry of
                 meta['frames'] (one-sided when a neighbour is missing or its spacing is outside 4-50 ms), so it is the
                 velocity at the frame time, the centre of the frame's event window.  A 3-D point is moved by the
                 relative pose and re-projected through the distortion model; flow = pixel displacement / time, px/s.
  background     P = Z * unproject(pixel);  total = proj(R P + t) - pixel;  rotation part = proj(R unproject(pixel)) -
                 pixel (depth-free, defined at every pixel);  translation part = total - rotation part (CHOSEN: the
                 finite-step decomposition, exact by construction; the sanity block reports how far the independent
                 translation-only displacement proj(P + t) - pixel is from it).
  classes        An object is a MOVER if its world speed ever exceeds 5 cm/s, and is MOVING at a frame when the speed
                 smoothed over +-2 frames exceeds 5 cm/s there (real/evimo2_data.object_tables, the training label).
                 Pixel classes: imo = valid depth on a mover that is moving at this frame; stopped = on a mover that is
                 not moving now; static = valid depth and not on a mover (never-moving objects, and mask-0 pixels that
                 have depth); unlabelled = no depth.  "Mover event mass" = events on imo pixels.  Stopped movers are in
                 neither pool.
  mover flow     From the object's pose change relative to the camera (object poses are usable), same central
                 difference.  RESIDUAL = mover flow - background flow of a static point at that pixel and depth.  On
                 static and stopped pixels the residual is 0 by construction; the pose-derived residual of never-moving
                 objects is reported as the Vicon noise floor.
  events         Each event takes the values of its pixel in the nearest depth frame (within 1/120 s, else
                 unlabelled).  All event shares are sums of per-pixel values weighted by the frame's event counts.
                 LIMIT OF THE LABEL: inside the +-8.3 ms window an edge travels speed * 8.3 ms, so near a mover's
                 boundary mover events land on static / no-depth pixels and the reverse.  Sensitivity rows: mover
                 events of the mask INTERIOR only (mask eroded by r = ceil(max(median mover image speed, median
                 background speed at the object) * window / 2), clipped to 1-20 px, per object) and static events
                 AWAY from movers (outside every moving mask dilated by the same r).  Also, the moving label is a
                 backward difference smoothed over +-2 frames with missing poses as 0 (read-only upstream), so next
                 to a pose dropout a slow object can be labelled stopped for a few frames.
                 Events on a mover with no usable pose pair, on an unknown mask id, and on mask pixels without
                 depth are counted separately (the first two are in no pool; the third is part of "no depth").
  H1 dwell       Background displacement in 100 ms = background speed at the event * 0.1 s (CHOSEN: speed at the
                 nearest frame times the horizon, not an integrated path); above 7 px means above 70 px/s.  For mover
                 events the background speed is that of a static point at the mover's own pixel and depth (primary);
                 the speed of the surround's mean flow (annulus below) is the secondary variant.
  H4             A frame exceeds one stride-8 cell when the MEDIAN over all pixels of the rotation flow speed times
                 the tick (50 ms, 5 ms) is above 8 px (CHOSEN: median over the image; the p95 pixel is also given).
                 The report says "per tick" without fixing the tick, so a verdict is given for each.
  CRW-2 G0       Surround = STATIC pixels in the annulus 6 <= r <= 40 px around the pixel, each pixel weight 1
                 (CHOSEN: geometry, not event-weighted), at least 50 static pixels.  mu, C = mean and covariance of
                 their background flow;  sigma_iso = sqrt(trace C / 2);  ridge = principal axis of C;  sigma_across =
                 sqrt(small eigenvalue).  d = mover flow - mu.
                   full flow:  |d| <= 2 sigma_iso  and  |d . e_across| > 2 sigma_across
                   normal:     d_n = n (n . d) (the offset an edge of normal n can see; CHOSEN), same two tests on d_n
                   normal, directional sigma (secondary): |n.d| <= 2 sigma_iso and |n.d| > 2 sqrt(n' C n)
                 n = edge normal = direction of the gradient of the per-pixel LATEST-TIMESTAMP surface of the frame's
                 own events (both polarities), least-squares plane over 5x5 with at least 6 event pixels (CHOSEN; not
                 the mask boundary).  Denominators: all mover event mass (full), mover event mass with a normal
                 (normal); events without a surround cannot be in the numerator, so these are lower bounds and the
                 shares CONDITIONAL on a surround are printed next to them.  Also with a noise floor sigma0 = 5
                 and 20 px/s added in quadrature to both sigmas (robustness, not the bar).
                 Parallax-offset static events: static events with |background flow - mu| > 2 sigma_iso.
                 Bars: pass 20% and 10%, kill under 10% and 5%, scored on the full-flow and on the normal-projected
                 number (the report puts the bar on the normal-projected one).  Each part is scored on its own and
                 the gate is "pass" when both parts pass, "kill" when both are under their kill lines.
  XAM G-A1 proxy Blocks = fixed 5x5 px grid; a mover block has at least 13 imo pixels.  Expected background count of a
                 block in 50 ms = (events per static pixel per second, in this frame, of static pixels whose background
                 speed is in the same speed bin as the block; bins 0-10-20-40-80-160-320-inf px/s, bins under 200
                 static pixels take the nearest populated bin) * 25 px * 0.05 s.  The block's speed is the mean
                 background speed of its imo pixels at their own depth.  Approximation: the occluded background is
                 assumed to be as textured as the frame's static pixels of that speed, and as near as the mover.
                 Secondary: the event rate of the static pixels in the block's own 6-40 px annulus.  Unit: block-frames.
                 Check on the approximation: the share of the same frames' static-majority blocks, and of their
                 no-depth-majority blocks (the untracked room a mover often occludes), whose OWN event count in the
                 frame window, scaled to 50 ms, is at least 3 (a one-window estimate, so it is noisy per block).
  conflict       (POC / OCM; the report gives only "the mover looks farther by parallax than the surface it occludes".)
                 CHOSEN: e = direction of the surround's mean translation flow, b = its length;  a = (translation flow
                 of a static point at the mover's pixel and depth) . e;  c = (mover flow - rotation flow) . e.
                 Depth order says mover nearer when a > b; motion order says nearer when c > b, and exists only when
                 c > 0 (a static point cannot have negative parallax; such a mover is found by motion alone).
                 Conflict (the 10% line) = (a - b)(c - b) < 0 and c > 0, over imo events with a surround and
                 b > 1 px/s.  Also: the same without c > 0 ("any sign"); the strict class, where the mover's
                 derotated flow is also within 15 degrees of e (it could be a static point's); the one-sided share
                 (nearer but looks farther, any sign); a 5 px/s margin on both differences; and the mover's boundary
                 band (within 3 px of its mask edge).
  pool sizes     Seconds with a moving object = summed event-window length of frames with at least 25 imo pixels;
                 mover events per 50 ms = imo events of the frames in each 50 ms window, scaled to 50 ms;
                 "actually moving" = median residual speed over the object's mask above 5 px/s.
Sanity (every --san-step-th frame): undistortion round trip; decomposition gap; the FFT annulus mean / covariance
against a direct sum at sampled pixels; depth consistency of warped static
pixels under the assumed pose convention, its inverse and no motion (next frame and 6 frames ahead), and for static
pixels more than 250 px from the principal point the same under "depth = z along the optical axis" (assumed) against
"depth = Euclidean range"; mask identity of
warped mover pixels under the object-pose convention, its inverse, camera-only and no motion; end-point error against
the locally generated dataset_flow.npz (10 ms displacement; unknown provenance), also for the far static pixels under
both depth readings; on all frames the share of events whose time-surface gradient points along the predicted flow.

Reported overall, eval alone, train alone, per sequence, with a per-sequence bootstrap 95% interval (pooled ratio over
resampled sequences) for the headline shares."""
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
import zlib  # noqa: E402
from collections import defaultdict  # noqa: E402
from typing import Any, Dict, List, Optional, Sequence, Tuple  # noqa: E402

import numpy as np  # noqa: E402

CODE_DIR = "/fs/nexus-scratch/tuxunlu/git/event-based-deraining/adaptive_perception"   # real/evimo2_data.py
ROOT = "/fs/nexus-projects/DVS_Encodings/EVIMO2/samsung_mono/imo"
OUT_DIR = "/fs/nexus-projects/DVS_Encodings/adaptive_perception/real/host_runs/measure/evimo2"

FRAME_HALF = 1.0 / 120.0            # event -> frame assignment radius (as evimo2_data)
DT_MIN, DT_MAX = 0.004, 0.050       # accepted spacing to a neighbouring pose
H1_HORIZON, H1_DISP = 0.100, 7.0    # H1: 7 px in 100 ms
H1_SPEED = H1_DISP / H1_HORIZON
H4_CELL, H4_TICKS = 8.0, (0.050, 0.005)
R_IN, R_OUT, MIN_SUP, NSIG = 6, 40, 50, 2.0
SIGMA0 = (0, 5, 20)
BLOCK, XAM_TICK, XAM_COUNT, XAM_MAJ = 5, 0.050, 3.0, 13
XAM_EDGES = np.array([10.0, 20.0, 40.0, 80.0, 160.0, 320.0])
XAM_MIN_PX = 200
MOVING_PX_S, MIN_OBJ_PX = 5.0, 25
WIN50 = 0.050
SIGN_MIN_SPEED = 30.0
UNLAB, STATIC, IMO, STOPPED, NOPOSE, UNKOBJ = 0, 1, 2, 3, 4, 5
BAND_MIN, BAND_MAX = 1, 20          # boundary band (px) for the interior / away-from-mover sensitivity rows
FAR_PX = 250.0                      # sanity: depth-reading check on static pixels this far from the principal point
SP_STEP, SP_NB = 2.0, 2001          # speed histograms: 2 px/s bins to 4000 px/s, last bin = overflow
SG_STEP, SG_NB = 1.0, 2001          # offset |d| histogram, 1 px/s bins to 2000 px/s
SF_STEP, SF_NB = 0.02, 10001        # surround sigma histograms, 0.02 px/s bins to 200 px/s
XC_STEP, XC_NB = 0.5, 4001          # G-A1 expected / observed count histograms, 0.5 bins to 2000
CF_ALONG = float(np.tan(np.radians(15.0)))   # conflict, strict: mover travels within 15 deg of the epipolar direction
QS = (0.05, 0.25, 0.5, 0.75, 0.95)
N_BOOT = 2000


# ============================================================================ geometry
def quat_R(q: Dict[str, float]) -> np.ndarray:
    w, x, y, z = q["w"], q["x"], q["y"], q["z"]
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def Rt(node: Dict[str, Any]) -> Tuple[np.ndarray, np.ndarray]:
    p = node["pos"]
    return quat_R(p["q"]), np.array([p["t"]["x"], p["t"]["y"], p["t"]["z"]])


def rel_cam(fi: Dict, fj: Dict, conv: str = "wc") -> Tuple[np.ndarray, np.ndarray]:
    """Transform taking camera-i coordinates of a WORLD-FIXED point to camera-j coordinates.  conv 'wc': the stored
    pose is X_world = R X_cam + t (assumed); 'cw': the inverse reading (sanity only); 'id': no motion."""
    if conv == "id":
        return np.eye(3), np.zeros(3)
    Ri, ti = Rt(fi["cam"]); Rj, tj = Rt(fj["cam"])
    if conv == "wc":
        return Rj.T @ Ri, Rj.T @ (ti - tj)
    R = Rj @ Ri.T
    return R, tj - R @ ti


def rel_obj(fi: Dict, fj: Dict, key: str, conv: str = "co") -> Tuple[np.ndarray, np.ndarray]:
    """Transform taking camera-i coordinates of a point FIXED ON OBJECT key to camera-j coordinates.  conv 'co': the
    stored pose is X_cam = R X_obj + t (assumed); 'oc': the inverse reading (sanity only)."""
    Ri, ti = Rt(fi[key]); Rj, tj = Rt(fj[key])
    if conv == "co":
        R = Rj @ Ri.T
        return R, tj - R @ ti
    return Rj.T @ Ri, Rj.T @ (ti - tj)


class Cam:
    """Pinhole + radtan (OpenCV order k1, k2, p1, p2).  xn, yn: undistorted normalised coordinates of every pixel."""

    def __init__(self, mm: Dict[str, Any]):
        self.fx, self.fy, self.cx, self.cy = mm["fx"], mm["fy"], mm["cx"], mm["cy"]
        self.k1, self.k2, self.p1, self.p2 = mm["k1"], mm["k2"], mm["p1"], mm["p2"]
        self.W, self.H = int(mm["res_x"]), int(mm["res_y"])
        assert mm.get("dist_model", "radtan") == "radtan" and not mm.get("k3") and not mm.get("k4"), mm
        self.v, self.u = np.meshgrid(np.arange(self.H, dtype=np.float64), np.arange(self.W, dtype=np.float64),
                                     indexing="ij")
        xd, yd = (self.u - self.cx) / self.fx, (self.v - self.cy) / self.fy
        x, y = xd.copy(), yd.copy()
        for _ in range(40):
            r2 = x * x + y * y
            rad = 1 + self.k1 * r2 + self.k2 * r2 * r2
            x, y = ((xd - 2 * self.p1 * x * y - self.p2 * (r2 + 2 * x * x)) / rad,
                    (yd - self.p1 * (r2 + 2 * y * y) - 2 * self.p2 * x * y) / rad)
        self.xn, self.yn = x, y
        uu, vv = self.project(x, y, np.ones_like(x))
        self.undist_err = float(np.max(np.hypot(uu - self.u, vv - self.v)))

    def project(self, X, Y, Z):
        x, y = X / Z, Y / Z
        r2 = x * x + y * y
        rad = 1 + self.k1 * r2 + self.k2 * r2 * r2
        xd = x * rad + 2 * self.p1 * x * y + self.p2 * (r2 + 2 * x * x)
        yd = y * rad + self.p1 * (r2 + 2 * y * y) + 2 * self.p2 * x * y
        return self.fx * xd + self.cx, self.fy * yd + self.cy

    def disp(self, R, t, xn, yn, Z, u, v):
        """Pixel displacement (du, dv) and new depth of the points Z * (xn, yn, 1) under X -> R X + t."""
        X, Y = xn * Z, yn * Z
        X2 = R[0, 0] * X + R[0, 1] * Y + R[0, 2] * Z + t[0]
        Y2 = R[1, 0] * X + R[1, 1] * Y + R[1, 2] * Z + t[1]
        Z2 = R[2, 0] * X + R[2, 1] * Y + R[2, 2] * Z + t[2]
        u2, v2 = self.project(X2, Y2, Z2)
        return u2 - u, v2 - v, Z2

    def flow(self, rels: Sequence[Tuple[np.ndarray, np.ndarray, float]], ts: float, xn, yn, Z, u, v):
        """px/s.  rels: one (R, t, t_neighbour) per neighbour, each taking frame-i camera coordinates to the
        neighbour's.  Two neighbours (previous, next): central difference; one: one-sided."""
        if len(rels) == 2:
            (R0, t0, tm), (R1, t1, tp) = rels
            a = self.disp(R0, t0, xn, yn, Z, u, v); b = self.disp(R1, t1, xn, yn, Z, u, v)
            return (b[0] - a[0]) / (tp - tm), (b[1] - a[1]) / (tp - tm)
        R, t, tj = rels[0]
        a = self.disp(R, t, xn, yn, Z, u, v)
        return a[0] / (tj - ts), a[1] / (tj - ts)


def next_fast(n: int) -> int:
    while True:
        m = n
        for p in (2, 3, 5):
            while m % p == 0:
                m //= p
        if m == 1:
            return n
        n += 1


class Annulus:
    """Sums over the annulus R_IN <= r <= R_OUT around every pixel (zero outside the image), by FFT."""

    def __init__(self, H: int, W: int, r_in: int, r_out: int):
        self.H, self.W = H, W
        self.fh, self.fw = next_fast(H + r_out), next_fast(W + r_out)
        k = np.zeros((self.fh, self.fw))
        off = [(dy, dx) for dy in range(-r_out, r_out + 1) for dx in range(-r_out, r_out + 1)
               if r_in * r_in <= dy * dy + dx * dx <= r_out * r_out]
        self.dy, self.dx = np.array([o[0] for o in off]), np.array([o[1] for o in off])
        k[self.dy % self.fh, self.dx % self.fw] = 1.0
        self.area = len(off)
        self.Kf = np.fft.rfft2(k)

    def __call__(self, stack: np.ndarray) -> np.ndarray:
        pad = np.zeros((stack.shape[0], self.fh, self.fw))
        pad[:, :self.H, :self.W] = stack
        return np.fft.irfft2(np.fft.rfft2(pad) * self.Kf, s=(self.fh, self.fw))[:, :self.H, :self.W]


def box(a: np.ndarray, r: int) -> np.ndarray:
    """Sum over the (2r+1)^2 window around every pixel (zero outside), last two axes."""
    H, W = a.shape[-2:]
    c = np.zeros(a.shape[:-2] + (H + 1, W + 1))
    c[..., 1:, 1:] = a.cumsum(-2).cumsum(-1)
    y0 = np.clip(np.arange(H) - r, 0, H)[:, None]; y1 = np.clip(np.arange(H) + r + 1, 0, H)[:, None]
    x0 = np.clip(np.arange(W) - r, 0, W)[None, :]; x1 = np.clip(np.arange(W) + r + 1, 0, W)[None, :]
    return c[..., y1, x1] - c[..., y0, x1] - c[..., y1, x0] + c[..., y0, x0]


def ts_normals(Ts: np.ndarray, has: np.ndarray, X: np.ndarray, Y: np.ndarray, r: int = 2, min_n: int = 6):
    """Least-squares plane t = a x + b y + c over the (2r+1)^2 window of event pixels.  Ts in ms.  Returns
    ok, nx, ny (unit gradient = edge normal, pointing where the edge arrives later) and |gradient| in ms/px."""
    V = has.astype(np.float64)
    Tm = np.where(has, Ts, 0.0)
    B = box(np.stack([V, V * X, V * Y, V * X * X, V * X * Y, V * Y * Y, Tm, Tm * X, Tm * Y]), r)
    n = B[0]
    inv = 1.0 / np.maximum(n, 1.0)
    mx, my, mt = B[1] * inv, B[2] * inv, B[6] * inv
    cxx, cxy, cyy = B[3] * inv - mx * mx, B[4] * inv - mx * my, B[5] * inv - my * my
    cxt, cyt = B[7] * inv - mx * mt, B[8] * inv - my * mt
    det = cxx * cyy - cxy * cxy
    ok = has & (n >= min_n - 0.5) & (det > 0.05)
    dets = np.where(ok, det, 1.0)
    a = (cyy * cxt - cxy * cyt) / dets
    b = (cxx * cyt - cxy * cxt) / dets
    g = np.hypot(a, b)
    ok &= g > 1e-3
    gs = np.where(ok, g, 1.0)
    return ok, a / gs, b / gs, g


# ============================================================================ accumulators
class Acc:
    def __init__(self):
        self.S: Dict[str, float] = defaultdict(float)
        self.Hh: Dict[str, np.ndarray] = {}

    def hist(self, name: str, vals: np.ndarray, w: Optional[np.ndarray], step: float = SP_STEP, nb: int = SP_NB,
             lo: float = 0.0) -> None:
        if vals.size == 0:
            return
        k = np.clip(((vals - lo) / step).astype(np.int64), 0, nb - 1)
        h = np.bincount(k, weights=w, minlength=nb).astype(np.float64)
        self.Hh[name] = self.Hh[name] + h if name in self.Hh else h


def hq(h, step: float, qs: Sequence[float] = QS, lo: float = 0.0) -> List[float]:
    h = np.asarray(h, np.float64)
    c = np.cumsum(h)
    if h.size == 0 or c[-1] <= 0:
        return [float("nan")] * len(qs)
    out = []
    for q in qs:
        k = min(int(np.searchsorted(c, q * c[-1])), h.size - 1)
        prev = c[k - 1] if k else 0.0
        out.append(float(lo + (k + (q * c[-1] - prev) / max(h[k], 1e-12)) * step))
    return out


# ============================================================================ sanity
def sanity_frame(cam: Cam, frames: List[Dict], gt: List[int], n: int, depth, mask, flowz, flow_t, kidx, ever,
                 cls: np.ndarray, Z: np.ndarray, oid: np.ndarray, vu, vv, san: Dict[str, List],
                 rels: Sequence[Tuple[np.ndarray, np.ndarray, float]] = ()) -> None:
    i = gt[n]
    f = frames[i]
    ts = float(f["ts"])
    ever_ids = np.array([o for o, k in kidx.items() if ever[k]] + [-1])
    sub = np.zeros(cls.shape, bool)
    sub[::3, ::3] = True
    st = (cls == STATIC) & sub
    far = np.hypot(cam.u - cam.cx, cam.v - cam.cy) > FAR_PX
    nrm = np.sqrt(1.0 + cam.xn * cam.xn + cam.yn * cam.yn)
    # (a) decomposition: independent translation-only displacement against total - rotation, forward step
    if i + 1 < len(frames) and "cam" in frames[i + 1] and DT_MIN < frames[i + 1]["ts"] - f["ts"] < DT_MAX and st.any():
        R, t = rel_cam(f, frames[i + 1])
        dt = frames[i + 1]["ts"] - f["ts"]
        a = (cam.xn[st], cam.yn[st], Z[st], cam.u[st], cam.v[st])
        tot = cam.disp(R, t, *a); rot = cam.disp(R, np.zeros(3), a[0], a[1], np.ones_like(a[2]), a[3], a[4])
        tr = cam.disp(np.eye(3), t, *a)
        gap = np.hypot(tot[0] - rot[0] - tr[0], tot[1] - rot[1] - tr[1]) / dt
        san["decomp_gap_med_pxs"].append(float(np.median(gap))); san["decomp_gap_max_pxs"].append(float(gap.max()))
        san["decomp_total_med_pxs"].append(float(np.median(np.hypot(tot[0], tot[1]) / dt)))
    # (b) depth consistency of warped static pixels / mask identity of warped mover pixels
    for tag, step in (("1", 1), ("6", 6)):
        if n + step >= len(gt):
            continue
        j = gt[n + step]
        fj = frames[j]
        if "cam" not in fj:
            continue
        Zj = depth[f"depth_{j:010d}"].astype(np.float64) / 1000.0
        oj = (mask[f"mask_{j:010d}"] // 1000).astype(np.int64)
        if st.any():
            for conv in ("wc", "cw", "id"):
                R, t = rel_cam(f, fj, conv)
                du, dv, Z2 = cam.disp(R, t, cam.xn[st], cam.yn[st], Z[st], cam.u[st], cam.v[st])
                u2 = np.rint(cam.u[st] + du).astype(np.int64); v2 = np.rint(cam.v[st] + dv).astype(np.int64)
                ins = (u2 >= 0) & (u2 < cam.W) & (v2 >= 0) & (v2 < cam.H)
                zj = Zj[v2[ins], u2[ins]]
                okj = (zj > 0) & ~np.isin(oj[v2[ins], u2[ins]], ever_ids)
                if okj.sum() >= 100:
                    err = np.abs(Z2[ins][okj] - zj[okj]) * 1000.0
                    san[f"warp{tag}_{conv}_med_mm"].append(float(np.median(err)))
                    san[f"warp{tag}_{conv}_lt10mm"].append(float((err < 10.0).mean()))
                    if conv == "wc":
                        san[f"warp{tag}_shift_med_px"].append(float(np.median(np.hypot(du, dv))))
            # depth reading: z along the optical axis (assumed) against Euclidean range, far from the principal point
            sf = st & far
            if sf.sum() >= 100:
                R, t = rel_cam(f, fj, "wc")
                xs, ys, zs = cam.xn[sf], cam.yn[sf], Z[sf]
                for rd in ("z", "range"):
                    zz = zs / nrm[sf] if rd == "range" else zs
                    X, Y = xs * zz, ys * zz
                    X2 = R[0, 0] * X + R[0, 1] * Y + R[0, 2] * zz + t[0]
                    Y2 = R[1, 0] * X + R[1, 1] * Y + R[1, 2] * zz + t[1]
                    Z2 = R[2, 0] * X + R[2, 1] * Y + R[2, 2] * zz + t[2]
                    uu, vv_ = cam.project(X2, Y2, Z2)
                    u2 = np.rint(uu).astype(np.int64); v2 = np.rint(vv_).astype(np.int64)
                    ins = (u2 >= 0) & (u2 < cam.W) & (v2 >= 0) & (v2 < cam.H)
                    zj = Zj[v2[ins], u2[ins]]
                    okj = (zj > 0) & ~np.isin(oj[v2[ins], u2[ins]], ever_ids)
                    if okj.sum() >= 100:
                        pred = np.sqrt(X2 * X2 + Y2 * Y2 + Z2 * Z2) if rd == "range" else Z2
                        err = np.abs(pred[ins][okj] - zj[okj]) * 1000.0
                        san[f"farwarp{tag}_{rd}_med_mm"].append(float(np.median(err)))
                        san[f"farwarp{tag}_{rd}_lt2mm"].append(float((err < 2.0).mean()))
                        if rd == "z":
                            san[f"farwarp{tag}_radial_shift_med_px"].append(float(np.median(np.abs(
                                np.hypot(uu - cam.cx, vv_ - cam.cy) - np.hypot(cam.u[sf] - cam.cx, cam.v[sf] - cam.cy)))))
        for o in np.unique(oid[cls == IMO]):
            key = str(int(o))
            m = (cls == IMO) & (oid == o) & sub
            if key not in fj or key not in f or m.sum() < 30:
                continue
            for conv in ("co", "oc", "cam", "id"):
                R, t = rel_cam(f, fj, "wc" if conv == "cam" else "id") if conv in ("cam", "id") else \
                    rel_obj(f, fj, key, conv)
                du, dv, Z2 = cam.disp(R, t, cam.xn[m], cam.yn[m], Z[m], cam.u[m], cam.v[m])
                u2 = np.rint(cam.u[m] + du).astype(np.int64); v2 = np.rint(cam.v[m] + dv).astype(np.int64)
                ins = (u2 >= 0) & (u2 < cam.W) & (v2 >= 0) & (v2 < cam.H)
                if ins.sum() < 30:
                    continue
                same = oj[v2[ins], u2[ins]] == o
                san[f"objwarp{tag}_{conv}_same"].append(float(same.mean()))
                if same.sum() >= 30:
                    err = np.abs(Z2[ins][same] - Zj[v2[ins], u2[ins]][same]) * 1000.0
                    san[f"objwarp{tag}_{conv}_med_mm"].append(float(np.median(err)))
    # (c) end-point error against dataset_flow.npz (displacement over [t, t_end])
    key = f"flow_{i:010d}"
    if flowz is not None and key in flowz.files and flow_t is not None:
        tt, te = flow_t
        q = int(np.argmin(np.abs(tt - f["ts"])))
        if abs(tt[q] - f["ts"]) < 1e-4:
            ref = flowz[key].astype(np.float64)
            dtr = float(te[q] - tt[q])
            fin = np.isfinite(ref).all(-1)
            for name, m in (("static", cls == STATIC), ("imo", cls == IMO)):
                san[f"ref_{name}_finite"].append(float(fin[m].mean()) if m.any() else float("nan"))
                m = m & fin
                if m.sum() < 100:
                    continue
                mu_, mv_ = vu[m] * dtr, vv[m] * dtr
                mag = np.median(np.hypot(ref[m][:, 0], ref[m][:, 1]))
                san[f"ref_{name}_mag_px"].append(float(mag))
                san[f"ref_{name}_epe_px"].append(float(np.median(np.hypot(mu_ - ref[m][:, 0], mv_ - ref[m][:, 1]))))
                san[f"ref_{name}_epe_swapped_px"].append(
                    float(np.median(np.hypot(mu_ - ref[m][:, 1], mv_ - ref[m][:, 0]))))
                san[f"ref_{name}_epe_negated_px"].append(
                    float(np.median(np.hypot(mu_ + ref[m][:, 0], mv_ + ref[m][:, 1]))))
                san[f"ref_{name}_epe_zero_px"].append(float(mag))
            m = (cls == STATIC) & far & fin
            if m.sum() >= 100 and rels:
                a = (cam.xn[m], cam.yn[m])
                for rd in ("z", "range"):
                    zz = Z[m] / nrm[m] if rd == "range" else Z[m]
                    pu, pv = cam.flow(rels, ts, a[0], a[1], zz, cam.u[m], cam.v[m])
                    san[f"reffar_{rd}_epe_px"].append(
                        float(np.median(np.hypot(pu * dtr - ref[m][:, 0], pv * dtr - ref[m][:, 1]))))
                san["reffar_mag_px"].append(float(np.median(np.hypot(ref[m][:, 0], ref[m][:, 1]))))


# ============================================================================ one sequence
def census_seq(job: Tuple[str, str, int]) -> Dict[str, Any]:
    d, split, san_step = job
    t_start = time.time()
    if CODE_DIR not in sys.path:
        sys.path.append(CODE_DIR)
    from real import evimo2_data as e2          # the training harness's IMO label
    name = os.path.basename(d.rstrip("/"))
    info = np.load(os.path.join(d, "dataset_info.npz"), allow_pickle=True)
    meta = info["meta"].item()
    frames: List[Dict] = list(meta["frames"])
    cam = Cam(meta["meta"])
    H, W = cam.H, cam.W
    depth = np.load(os.path.join(d, "dataset_depth.npz"))
    mask = np.load(os.path.join(d, "dataset_mask.npz"))
    fpath = os.path.join(d, "dataset_flow.npz")
    flowz = np.load(fpath) if os.path.exists(fpath) else None
    flow_t = (np.asarray(flowz["t"]), np.asarray(flowz["t_end"])) if flowz is not None and "t" in flowz.files else None
    t = np.load(os.path.join(d, "dataset_events_t.npy"))                       # float32 s, sorted
    xy = np.load(os.path.join(d, "dataset_events_xy.npy"), mmap_mode="r")
    NEV = int(t.shape[0])

    objects = sorted({int(k) for f in frames for k in f if k.isdigit()})
    kidx = {o: k for k, o in enumerate(objects)}
    tabs = e2.object_tables(frames, 1, objects)
    mov = tabs["speed_frame"] > e2.SPEED_MPS                                   # (K, n_frames)
    ever = mov.any(1) if len(objects) else np.zeros(0, bool)

    mset, dset = set(mask.files), set(depth.files)
    gt = [i for i in range(len(frames)) if f"mask_{i:010d}" in mset and f"depth_{i:010d}" in dset]
    fts = np.array([frames[i]["ts"] for i in gt], np.float64)
    lo_t = fts - FRAME_HALF; hi_t = fts + FRAME_HALF
    if len(gt) > 1:
        mid = 0.5 * (fts[1:] + fts[:-1])
        lo_t[1:] = np.maximum(lo_t[1:], mid); hi_t[:-1] = np.minimum(hi_t[:-1], mid)
    b_lo = np.searchsorted(t, lo_t.astype(np.float32), "left"); b_hi = np.searchsorted(t, hi_t.astype(np.float32), "left")

    ann = Annulus(H, W, R_IN, R_OUT)
    Xc, Yc = cam.u - W / 2.0, cam.v - H / 2.0
    A = Acc()
    S = A.S
    S["ev_total"] = float(NEV)
    S["ev_noframe"] = float(NEV - int((b_hi - b_lo).sum()))
    S["duration_s"] = float(t[-1] - t[0]) if NEV else 0.0
    S["n_frames_gt"] = float(len(gt))
    fr: Dict[str, List[float]] = defaultdict(list)
    objrec: List[List[float]] = []          # movers: frame n, id, px, events, median residual px/s, median depth m, moving, has pose pair
    static_res: List[float] = []            # never-moving objects: median pose-derived residual px/s (noise floor)
    san: Dict[str, List[float]] = defaultdict(list)
    zero3 = np.zeros(3)
    BH, BW = H // BLOCK, W // BLOCK

    for n, i in enumerate(gt):
        f = frames[i]
        ts = float(f["ts"])
        lo, hi = int(b_lo[n]), int(b_hi[n])
        win = float(hi_t[n] - lo_t[n])
        js = [j for j in (i - 1, i + 1) if 0 <= j < len(frames) and "cam" in frames[j]
              and DT_MIN < abs(frames[j]["ts"] - ts) < DT_MAX] if "cam" in f else []
        if not js:
            S["frames_noflow"] += 1; S["ev_noflow"] += hi - lo
            continue
        S["fr_flow"] += 1; S["fr_central"] += len(js) == 2; S["sec_flow"] += win
        Zmm = depth[f"depth_{i:010d}"]
        oid = (mask[f"mask_{i:010d}"] // 1000).astype(np.int64)
        valid = Zmm > 0
        Z = np.where(valid, Zmm.astype(np.float64) / 1000.0, 1.0)
        ex = np.asarray(xy[lo:hi, 0]).astype(np.int64); ey = np.asarray(xy[lo:hi, 1]).astype(np.int64)
        inb = (ex < W) & (ey < H)
        eidx = ey[inb] * W + ex[inb]
        N = np.bincount(eidx, minlength=H * W).astype(np.float64).reshape(H, W)
        Tsf = np.full(H * W, -np.inf)
        np.maximum.at(Tsf, eidx, (t[lo:hi][inb].astype(np.float64) - ts) * 1000.0)
        has = N > 0
        nok, nx, ny, gmag = ts_normals(Tsf.reshape(H, W), has, Xc, Yc)

        rels = [rel_cam(f, frames[j]) + (float(frames[j]["ts"]),) for j in js]
        ru, rv = cam.flow([(R, zero3, tj) for R, _, tj in rels], ts, cam.xn, cam.yn, np.ones((H, W)), cam.u, cam.v)
        bu, bv = cam.flow(rels, ts, cam.xn, cam.yn, Z, cam.u, cam.v)
        tu, tv = bu - ru, bv - rv
        resu = np.zeros((H, W)); resv = np.zeros((H, W))
        cls = np.zeros((H, W), np.uint8)
        static = valid.copy()
        imo_objs: List[int] = []
        band_r: Dict[int, int] = {}
        for o in np.unique(oid[valid]):
            o = int(o)
            if o == 0:
                continue
            m = (oid == o) & valid
            npx = int(m.sum())
            k = kidx.get(o)
            if k is None:
                static &= ~m; cls[m] = UNKOBJ
                S["px_unknown_obj"] += npx; S["ev_unknown_obj"] += float(N[m].sum())
                continue
            key = str(o)
            jo = [j for j in js if key in frames[j]] if key in f else []
            res_med = float("nan")
            if jo:
                relo = [rel_obj(f, frames[j], key) + (float(frames[j]["ts"]),) for j in jo]
                a = (cam.xn[m], cam.yn[m], Z[m], cam.u[m], cam.v[m])
                ou, ov = cam.flow(relo, ts, *a)
                if jo == js:
                    b_u, b_v = bu[m], bv[m]
                else:
                    b_u, b_v = cam.flow([r for r, j in zip(rels, js) if j in jo], ts, *a)
                res_med = float(np.median(np.hypot(ou - b_u, ov - b_v)))
            if ever[k]:
                static &= ~m
                if jo and mov[k, i]:
                    cls[m] = IMO; resu[m] = ou - b_u; resv[m] = ov - b_v
                    imo_objs.append(o)
                    edge_sp = max(float(np.median(np.hypot(ou, ov))), float(np.median(np.hypot(b_u, b_v))))
                    band_r[o] = int(np.clip(np.ceil(edge_sp * win / 2.0), BAND_MIN, BAND_MAX))
                elif jo:
                    cls[m] = STOPPED
                else:
                    cls[m] = NOPOSE
                    S["px_mover_nopose"] += npx; S["ev_mover_nopose"] += float(N[m].sum())
                objrec.append([n, o, npx, float(N[m].sum()), res_med, float(np.median(Z[m])), float(mov[k, i]),
                               float(bool(jo)), ts])
            elif jo and npx >= MIN_OBJ_PX:
                static_res.append(res_med)
        cls[static] = STATIC
        S["px_static_mask0"] += float((static & (oid == 0)).sum())
        vu, vv = bu + resu, bv + resv                       # the flow an event at this pixel actually has
        ist, imo, stp = cls == STATIC, cls == IMO, cls == STOPPED
        bsp, rsp, tsp = np.hypot(bu, bv), np.hypot(ru, rv), np.hypot(tu, tv)
        # boundary-band sensitivity: mover interior (mask eroded by r) and static pixels away from every moving mask
        interior = np.zeros((H, W), bool); nearmv = np.zeros((H, W), bool)
        for o in imo_objs:
            r = band_r[o]
            bx = box((imo & (oid == o)).astype(np.float64), r)
            interior |= imo & (oid == o) & (bx > (2 * r + 1) ** 2 - 0.5)
            nearmv |= bx > 0.5
            A.hist("band_r", np.array([float(r)]), None, 1.0, BAND_MAX + 2)
        sfar = ist & ~nearmv
        for nm, m in (("imo_int", interior), ("static_far", sfar)):
            S[f"ev_{nm}"] += float(N[m].sum()); S[f"px_{nm}"] += float(m.sum())
            S[f"ev_{nm}_bg_gt"] += float(N[m][bsp[m] > H1_SPEED].sum())

        # ---- classes, H1, speed distributions
        S["ev_unlab_nodepth"] += float(N[cls == UNLAB].sum()); S["px_unlab"] += float((cls == UNLAB).sum())
        S["ev_mask_nodepth"] += float(N[(oid > 0) & ~valid].sum())
        S["ev_inframe"] += float(N.sum())
        for nm, m in (("static", ist), ("imo", imo), ("stopped", stp)):
            w = N[m]
            S[f"ev_{nm}"] += float(w.sum()); S[f"px_{nm}"] += float(m.sum())
            over = bsp[m] > H1_SPEED
            S[f"ev_{nm}_bg_gt"] += float(w[over].sum()); S[f"px_{nm}_bg_gt"] += float(over.sum())
            A.hist(f"bg_{nm}", bsp[m], w); A.hist(f"rot_{nm}", rsp[m], w); A.hist(f"trans_{nm}", tsp[m], w)
            A.hist(f"bgpx_{nm}", bsp[m], None)
        A.hist("depth_static", Z[ist], N[ist], 0.02, 251); A.hist("depth_imo", Z[imo], N[imo], 0.02, 251)
        S["ev_static_rotdom"] += float(N[ist][tsp[ist] < 0.25 * rsp[ist]].sum())
        S["ev_static_transdom"] += float(N[ist][rsp[ist] < 0.25 * tsp[ist]].sum())
        if imo.any():
            A.hist("res_imo", np.hypot(resu[imo], resv[imo]), N[imo]); A.hist("v_imo", np.hypot(vu[imo], vv[imo]), N[imo])
            S["ev_imo_res_gt5"] += float(N[imo][np.hypot(resu[imo], resv[imo]) > MOVING_PX_S].sum())

        # ---- H4 and per-frame record
        rq = np.percentile(rsp, [50, 95])
        for tick in H4_TICKS:
            tg = f"{int(round(tick * 1000))}ms"
            S[f"fr_rot_{tg}"] += float(rq[0] * tick > H4_CELL); S[f"fr_rotp95_{tg}"] += float(rq[1] * tick > H4_CELL)
        n_imo_px = int(imo.sum())
        has_imo = n_imo_px >= MIN_OBJ_PX
        if has_imo:
            S["fr_imo"] += 1; S["sec_imo"] += win
            for tick in H4_TICKS:
                S[f"fr_imo_rot_{int(round(tick * 1000))}ms"] += float(rq[0] * tick > H4_CELL)
        if len(js) == 2:
            fa, fb = frames[js[0]], frames[js[1]]
        else:
            fa, fb = (f, frames[js[0]]) if js[0] > i else (frames[js[0]], f)
        Ra, ta = Rt(fa["cam"]); Rb, tb = Rt(fb["cam"])
        dtp = float(fb["ts"] - fa["ts"])
        ang = float(np.degrees(np.arccos(np.clip((np.trace(Rb @ Ra.T) - 1) / 2, -1, 1)))) / dtp
        fr["ts"].append(ts); fr["win"].append(win); fr["rot_med"].append(float(rq[0])); fr["rot_p95"].append(float(rq[1]))
        fr["bg_med_static"].append(float(np.median(bsp[ist])) if ist.any() else float("nan"))
        fr["trans_med_static"].append(float(np.median(tsp[ist])) if ist.any() else float("nan"))
        fr["omega_dps"].append(ang); fr["vcam_mps"].append(float(np.linalg.norm(tb - ta)) / dtp)
        fr["imo_px"].append(n_imo_px); fr["ev_imo"].append(float(N[imo].sum())); fr["ev"].append(float(N.sum()))
        fr["static_px"].append(int(ist.sum()))

        # ---- G-A1 secondary: do this frame's own background blocks reach 3 events per 50 ms (their single-window count
        #      scaled to 50 ms)?  Static-majority blocks, and no-depth-majority blocks (the untracked room).
        if n_imo_px:
            cnt50 = N[:BH * BLOCK, :BW * BLOCK].reshape(BH, BLOCK, BW, BLOCK).sum((1, 3)) * XAM_TICK / win
            for nm, m in (("static", ist), ("nodepth", cls == UNLAB)):
                mbk = m[:BH * BLOCK, :BW * BLOCK].reshape(BH, BLOCK, BW, BLOCK).sum((1, 3)) >= XAM_MAJ
                S[f"xam_bg_{nm}_blocks"] += float(mbk.sum()); S[f"xam_bg_{nm}_ge3"] += float((cnt50[mbk] >= XAM_COUNT).sum())

        # ---- event sign check (sanity, all frames)
        gb = nx * bu + ny * bv
        m = ist & nok & (bsp > SIGN_MIN_SPEED)
        S["sgn_static_den"] += float(N[m].sum()); S["sgn_static_pos"] += float(N[m & (gb > 0)].sum())
        m2 = m & (np.abs(gb) > SIGN_MIN_SPEED)
        if m2.any():
            A.hist("nspeed_log2ratio", np.log2(1000.0 / gmag[m2] / np.abs(gb[m2])), N[m2], 0.1, 81, -4.0)
        gvm = nx * vu + ny * vv
        m = imo & nok & (np.hypot(vu, vv) > SIGN_MIN_SPEED)
        S["sgn_imo_den"] += float(N[m].sum()); S["sgn_imo_pos"] += float(N[m & (gvm > 0)].sum())
        m = imo & nok & (bsp > SIGN_MIN_SPEED)
        S["sgn_imo_bg_den"] += float(N[m].sum()); S["sgn_imo_bg_pos"] += float(N[m & (gb > 0)].sum())

        # ---- surround statistics (annulus of static pixels)
        if ist.any():
            Wst = ist.astype(np.float64)
            u0, v0 = float(bu[ist].mean()), float(bv[ist].mean())
            du, dv = np.where(ist, bu - u0, 0.0), np.where(ist, bv - v0, 0.0)
            c = ann(np.stack([Wst, du, dv, du * du, du * dv, dv * dv, np.where(ist, tu, 0.0), np.where(ist, tv, 0.0),
                              Wst * N]))
            nsup = np.rint(c[0])
            sup = nsup >= MIN_SUP
            inv = 1.0 / np.maximum(nsup, 1.0)
            mu_u, mu_v = c[1] * inv, c[2] * inv
            cxx = np.maximum(c[3] * inv - mu_u * mu_u, 0.0); cyy = np.maximum(c[5] * inv - mu_v * mu_v, 0.0)
            cxy = c[4] * inv - mu_u * mu_v
            mu_u = mu_u + u0; mu_v = mu_v + v0
            mtu, mtv = c[6] * inv, c[7] * inv
            rate_loc = np.maximum(c[8], 0.0) * inv / win
            tr2 = 0.5 * (cxx + cyy)
            rad = np.sqrt((0.5 * (cxx - cyy)) ** 2 + cxy * cxy)
            lam2 = np.maximum(tr2 - rad, 0.0)
            th = 0.5 * np.arctan2(2 * cxy, cxx - cyy)
            e2x, e2y = -np.sin(th), np.cos(th)
            dux, dvy = vu - mu_u, vv - mu_v
            dmag = np.hypot(dux, dvy)
            dacr = np.abs(dux * e2x + dvy * e2y)
            pn = nx * dux + ny * dvy                         # offset seen along the edge normal
            pn_acr = np.abs(pn) * np.abs(nx * e2x + ny * e2y)
            ncn = np.maximum(nx * nx * cxx + 2 * nx * ny * cxy + ny * ny * cyy, 0.0)
            apn = np.abs(pn)
            for nm, m in (("imo", imo), ("static", ist)):
                w = N[m]
                sup_, nok_, dm_, da_, ap_, pa_ = sup[m], nok[m], dmag[m], dacr[m], apn[m], pn_acr[m]
                t2_, l2_, nc_ = tr2[m], lam2[m], ncn[m]
                mk = {"den": np.ones(w.size, bool), "sup": sup_, "nrm": nok_, "nrm_sup": sup_ & nok_}
                for s0 in SIGMA0:
                    siso = np.sqrt(t2_ + s0 * s0); sacr = np.sqrt(l2_ + s0 * s0)
                    inside = sup_ & (dm_ <= NSIG * siso)
                    acr = da_ > NSIG * sacr
                    inn = sup_ & nok_ & (ap_ <= NSIG * siso)
                    mk[f"within_s{s0}"] = inside
                    mk[f"beyond_s{s0}"] = sup_ & ~inside
                    mk[f"beyond_across_s{s0}"] = sup_ & acr
                    mk[f"full_s{s0}"] = inside & acr
                    mk[f"norm_within_s{s0}"] = inn
                    mk[f"norm_s{s0}"] = inn & (pa_ > NSIG * sacr)
                    mk[f"normdir_s{s0}"] = inn & (ap_ > NSIG * np.sqrt(nc_ + s0 * s0))
                for kk, q in mk.items():
                    S[f"g0_{nm}_ev_{kk}"] += float(w[q].sum()); S[f"g0_{nm}_px_{kk}"] += float(q.sum())
                sel = interior[m] if nm == "imo" else sfar[m]       # boundary-band sensitivity rows
                for kk in ("den", "sup", "nrm", "nrm_sup", "within_s0", "beyond_s0", "full_s0", "norm_s0"):
                    S[f"g0_{nm}_ev_in_{kk}"] += float(w[mk[kk] & sel].sum())
            ms = imo & sup
            if ms.any():
                w = N[ms]
                A.hist("sig_iso_imo", np.sqrt(tr2[ms]), w, SF_STEP, SF_NB)
                A.hist("sig_across_imo", np.sqrt(lam2[ms]), w, SF_STEP, SF_NB)
                A.hist("d_imo", dmag[ms], w, SG_STEP, SG_NB)
                A.hist("aspect_imo", np.sqrt(lam2[ms] / np.maximum(tr2[ms] + rad[ms], 1e-12)), w, 0.02, 51)
                A.hist("supfrac_imo", nsup[ms] / ann.area, w, 0.02, 51)
                mus = np.hypot(mu_u[ms], mu_v[ms])
                S["ev_imo_sur_den"] += float(w.sum()); S["ev_imo_sur_gt"] += float(w[mus > H1_SPEED].sum())
                # ---- depth order against motion order (POC / OCM)
                bb = np.hypot(mtu, mtv)
                mc = ms & (bb > 1.0)
                if mc.any():
                    ex_, ey_ = mtu[mc] / bb[mc], mtv[mc] / bb[mc]
                    a_ = tu[mc] * ex_ + tv[mc] * ey_
                    c_ = a_ + resu[mc] * ex_ + resv[mc] * ey_
                    p_ = (tu[mc] + resu[mc]) * (-ey_) + (tv[mc] + resv[mc]) * ex_     # across the epipolar direction
                    b_ = bb[mc]
                    conf = (a_ - b_) * (c_ - b_) < 0
                    near = a_ > b_
                    posd = conf & (c_ > 0)                           # a motion order exists: positive apparent depth
                    along = posd & (np.abs(p_) <= CF_ALONG * c_)     # and the flow could be a static point's
                    band = np.zeros((H, W), bool)
                    for o in imo_objs:
                        mo = imo & (oid == o)
                        band |= mo & (box(mo.astype(np.float64), 3) < 48.5)   # fixed 3 px band (not band_r)
                    bd = band[mc]
                    for wn, w in (("ev", N[mc]), ("px", np.ones(int(mc.sum())))):
                        S[f"cf_{wn}_den"] += float(w.sum()); S[f"cf_{wn}_conflict"] += float(w[conf].sum())
                        S[f"cf_{wn}_near"] += float(w[near].sum())
                        S[f"cf_{wn}_near_looks_far"] += float(w[conf & near].sum())
                        S[f"cf_{wn}_conflict_posdepth"] += float(w[posd].sum())
                        S[f"cf_{wn}_conflict_along"] += float(w[along].sum())
                        S[f"cf_{wn}_conflict_m5"] += float(
                            w[posd & (np.abs(a_ - b_) > 5.0) & (np.abs(c_ - b_) > 5.0)].sum())
                        S[f"cf_{wn}_band_den"] += float(w[bd].sum())
                        S[f"cf_{wn}_band_conflict"] += float(w[bd & conf].sum())
                        S[f"cf_{wn}_band_posdepth"] += float(w[bd & posd].sum())
                        S[f"cf_{wn}_band_along"] += float(w[bd & along].sum())
            # ---- XAM G-A1 proxy
            if n_imo_px:
                sb = np.searchsorted(XAM_EDGES, bsp[ist], "right")
                npx_b = np.bincount(sb, minlength=XAM_EDGES.size + 1).astype(np.float64)
                nev_b = np.bincount(sb, weights=N[ist], minlength=XAM_EDGES.size + 1)
                good = np.nonzero(npx_b >= XAM_MIN_PX)[0]
                hw = slice(0, BH * BLOCK), slice(0, BW * BLOCK)
                blk = lambda a_: a_[hw].reshape(BH, BLOCK, BW, BLOCK).sum((1, 3))  # noqa: E731
                cnt = blk(imo.astype(np.float64))
                mb = cnt >= XAM_MAJ
                if mb.any() and good.size:
                    rate_b = nev_b[good] / (npx_b[good] * win)
                    bspd = blk(np.where(imo, bsp, 0.0))[mb] / cnt[mb]
                    kb = np.searchsorted(XAM_EDGES, bspd, "right")
                    near_b = good[np.argmin(np.abs(kb[:, None] - good[None, :]), axis=1)]
                    exp = rate_b[np.searchsorted(good, near_b)] * BLOCK * BLOCK * XAM_TICK
                    S["xam_blocks"] += float(mb.sum()); S["xam_ge3"] += float((exp >= XAM_COUNT).sum())
                    S["xam_bin_fallback"] += float((near_b != kb).sum())
                    A.hist("xam_exp", exp, None, XC_STEP, XC_NB)
                    isup = imo & sup
                    csup = blk(isup.astype(np.float64))[mb]
                    el = blk(np.where(isup, rate_loc, 0.0))[mb] / np.maximum(csup, 1.0) * BLOCK * BLOCK * XAM_TICK
                    okl = csup > 0
                    S["xam_local_blocks"] += float(okl.sum()); S["xam_local_ge3"] += float((el[okl] >= XAM_COUNT).sum())
                    obs = blk(N)[mb] * XAM_TICK / win
                    S["xam_obs_ge3"] += float((obs >= XAM_COUNT).sum())
                    A.hist("xam_obs", obs, None, XC_STEP, XC_NB)
                elif mb.any():
                    S["xam_blocks_norate"] += float(mb.sum())
            # ---- sanity: the FFT annulus statistics against a direct sum at a few pixels
            if san_step > 0 and n % san_step == 0:
                rng = np.random.default_rng(zlib.crc32(name.encode()) + n)
                cand = np.flatnonzero((sup & (ist | imo)).reshape(-1))
                for pix in (rng.choice(cand, size=min(8, cand.size), replace=False) if cand.size else []):
                    py, px = divmod(int(pix), W)
                    yy, xx = py + ann.dy, px + ann.dx
                    ins = (yy >= 0) & (yy < H) & (xx >= 0) & (xx < W)
                    yy, xx = yy[ins], xx[ins]
                    q = ist[yy, xx]
                    fu, fv = bu[yy, xx][q], bv[yy, xx][q]
                    cd = np.cov(np.stack([fu, fv]), bias=True)
                    ev = np.linalg.eigvalsh(cd)
                    san["ann_n_err"].append(float(abs(q.sum() - nsup[py, px])))
                    san["ann_mu_err_pxs"].append(float(np.hypot(fu.mean() - mu_u[py, px], fv.mean() - mu_v[py, px])))
                    san["ann_sigiso_err_pxs"].append(float(abs(np.sqrt(np.trace(cd) / 2) - np.sqrt(tr2[py, px]))))
                    san["ann_sigacross_err_pxs"].append(float(abs(np.sqrt(max(ev[0], 0.0)) - np.sqrt(lam2[py, px]))))
                    san["ann_sigiso_direct_pxs"].append(float(np.sqrt(np.trace(cd) / 2)))
        else:
            S["fr_nostatic"] += 1
            S["xam_blocks_norate"] += float((imo[:BH * BLOCK, :BW * BLOCK].reshape(BH, BLOCK, BW, BLOCK).sum((1, 3))
                                             >= XAM_MAJ).sum())
            S["g0_imo_ev_den"] += float(N[imo].sum()); S["g0_imo_px_den"] += float(imo.sum())
            S["g0_imo_ev_nrm"] += float(N[imo & nok].sum()); S["g0_imo_px_nrm"] += float((imo & nok).sum())
            S["g0_imo_ev_in_den"] += float(N[interior].sum()); S["g0_imo_ev_in_nrm"] += float(N[interior & nok].sum())

        if san_step > 0 and n % san_step == 0:
            sanity_frame(cam, frames, gt, n, depth, mask, flowz, flow_t, kidx, ever, cls, Z, oid, vu, vv, san, rels)

    # ---- 50 ms windows and object-frame statistics
    win50: List[float] = []
    if fr["ts"]:
        fts_, w_, e_, p_ = (np.array(fr[k]) for k in ("ts", "win", "ev_imo", "imo_px"))
        wk = np.floor(fts_ / WIN50).astype(np.int64)
        for k in np.unique(wk[p_ >= MIN_OBJ_PX]):
            m = (wk == k) & (p_ >= MIN_OBJ_PX)
            win50.append(float(e_[m].sum() * WIN50 / max(w_[m].sum(), 1e-9)))
    win50_obj: List[float] = []
    orr = np.array(objrec, np.float64).reshape(-1, 9)
    if orr.size:
        wl = dict(zip(fr["ts"], fr["win"]))
        vis = (orr[:, 2] >= MIN_OBJ_PX) & (orr[:, 7] > 0)
        S["of_n"] = float(vis.sum()); S["of_res_gt5"] = float((vis & (orr[:, 4] > MOVING_PX_S)).sum())
        S["of_world"] = float((vis & (orr[:, 6] > 0)).sum())
        S["of_world_res_gt5"] = float((vis & (orr[:, 6] > 0) & (orr[:, 4] > MOVING_PX_S)).sum())
        S["of_notworld_res_gt5"] = float((vis & (orr[:, 6] == 0) & (orr[:, 4] > MOVING_PX_S)).sum())
        mv = vis & (orr[:, 6] > 0)
        wk = np.floor(orr[:, 8] / WIN50).astype(np.int64)
        for o in np.unique(orr[mv, 1]):
            for k in np.unique(wk[mv & (orr[:, 1] == o)]):
                m = mv & (orr[:, 1] == o) & (wk == k)
                secs = sum(wl.get(float(x), 1.0 / 60.0) for x in orr[m, 8])
                win50_obj.append(float(orr[m, 3].sum() * WIN50 / max(secs, 1e-9)))
    return {"name": name, "split": split, "S": dict(S), "H": {k: v.tolist() for k, v in A.Hh.items()},
            "frames": dict(fr), "obj": {"cols": ["frame", "id", "px", "events", "res_med_pxs", "depth_med_m",
                                                 "moving_world", "has_pose_pair", "ts"], "rows": orr.tolist()},
            "static_res_med": static_res, "win50": win50, "win50_obj": win50_obj,
            "san": {k: v for k, v in san.items()}, "undist_err_px": cam.undist_err,
            "n_objects": len(objects), "n_movers": int(ever.sum()), "time_s": time.time() - t_start}


# ============================================================================ aggregation
HEAD = [  # (label, numerator key, denominator key)
    ("H1 mover events, bg > 7 px / 100 ms (own depth)", "ev_imo_bg_gt", "ev_imo"),
    ("H1 mover events, surround mean flow > 7 px / 100 ms", "ev_imo_sur_gt", "ev_imo_sur_den"),
    ("H1 static events, bg > 7 px / 100 ms", "ev_static_bg_gt", "ev_static"),
    ("H4 frames, rotation > 8 px / 50 ms (median pixel)", "fr_rot_50ms", "fr_flow"),
    ("H4 frames, rotation > 8 px / 5 ms (median pixel)", "fr_rot_5ms", "fr_flow"),
    ("G0 mover events, full flow", "g0_imo_ev_full_s0", "g0_imo_ev_den"),
    ("G0 mover events, normal-projected flow", "g0_imo_ev_norm_s0", "g0_imo_ev_nrm"),
    ("G0 mover events, normal + directional sigma", "g0_imo_ev_normdir_s0", "g0_imo_ev_nrm"),
    ("G0 static events beyond 2 sigma_iso (parallax-offset)", "g0_static_ev_beyond_s0", "g0_static_ev_den"),
    ("G-A1 mover blocks, expected bg count >= 3 / 50 ms", "xam_ge3", "xam_blocks"),
    ("G-A1 same, local annulus rate", "xam_local_ge3", "xam_local_blocks"),
    ("Conflict share, mover events (depth vs motion order)", "cf_ev_conflict_posdepth", "cf_ev_den"),
    ("Conflict share, mover pixels", "cf_px_conflict_posdepth", "cf_px_den"),
    ("Conflict share, mover events, any sign of parallax", "cf_ev_conflict", "cf_ev_den"),
    ("Conflict share, mover events, within 15 deg of epipolar", "cf_ev_conflict_along", "cf_ev_den"),
    ("Events on moving movers", "ev_imo", "ev_total"),
    ("Events on static pixels", "ev_static", "ev_total"),
    # ---- added after review: conditional, sensitivity and labelled-time rows
    ("H1 mover events, mask interior only", "ev_imo_int_bg_gt", "ev_imo_int"),
    ("H1 static events, away from movers", "ev_static_far_bg_gt", "ev_static_far"),
    ("H4 frames with a mover, rotation > 8 px / 50 ms", "fr_imo_rot_50ms", "fr_imo"),
    ("H4 frames, rotation > 8 px / 50 ms (p95 pixel)", "fr_rotp95_50ms", "fr_flow"),
    ("G0 mover events, full flow, given a surround", "g0_imo_ev_full_s0", "g0_imo_ev_sup"),
    ("G0 mover events, normal-projected, given a surround", "g0_imo_ev_norm_s0", "g0_imo_ev_nrm_sup"),
    ("G0 static parallax-offset, given a surround", "g0_static_ev_beyond_s0", "g0_static_ev_sup"),
    ("G0 mover interior, full flow", "g0_imo_ev_in_full_s0", "g0_imo_ev_in_den"),
    ("G0 mover interior, normal-projected flow", "g0_imo_ev_in_norm_s0", "g0_imo_ev_in_nrm"),
    ("G0 static away from movers, parallax-offset", "g0_static_ev_in_beyond_s0", "g0_static_ev_in_den"),
    ("G0 mover events within 2 sigma_iso (full flow)", "g0_imo_ev_within_s0", "g0_imo_ev_den"),
    ("G0 mover events with a surround", "g0_imo_ev_sup", "g0_imo_ev_den"),
    ("G-A1 mover blocks, observed count >= 3 / 50 ms", "xam_obs_ge3", "xam_blocks"),
    ("G-A1 check: static blocks with own count >= 3 / 50 ms", "xam_bg_static_ge3", "xam_bg_static_blocks"),
    ("G-A1 check: no-depth blocks with own count >= 3 / 50 ms", "xam_bg_nodepth_ge3", "xam_bg_nodepth_blocks"),
    ("Conflict share, mover events, 5 px/s margin", "cf_ev_conflict_m5", "cf_ev_den"),
    ("Conflict share, boundary band (3 px), mover events", "cf_ev_band_posdepth", "cf_ev_band_den"),
    ("Events on moving movers, of events with a frame", "ev_imo", "ev_inframe"),
    ("Events on static pixels, of events with a frame", "ev_static", "ev_inframe"),
    ("Events without depth, of events with a frame", "ev_unlab_nodepth", "ev_inframe"),
    ("Mover object-frames with residual > 5 px/s", "of_res_gt5", "of_n"),
    ("Mover object-frames with world speed > 5 cm/s", "of_world", "of_n"),
    ("Mover events with residual > 5 px/s", "ev_imo_res_gt5", "ev_imo"),
    ("Static events, rotation-dominant (|trans| < |rot| / 4)", "ev_static_rotdom", "ev_static"),
    ("Seconds with a moving object, of seconds with flow", "sec_imo", "sec_flow"),
]


def ratio(S: Dict[str, float], a: str, b: str) -> float:
    return float(S.get(a, 0.0) / S[b]) if S.get(b, 0.0) > 0 else float("nan")


def pool(rs: List[Dict[str, Any]]) -> Tuple[Dict[str, float], Dict[str, np.ndarray]]:
    S: Dict[str, float] = defaultdict(float)
    Hh: Dict[str, np.ndarray] = {}
    for r in rs:
        for k, v in r["S"].items():
            S[k] += v
        for k, v in r["H"].items():
            v = np.asarray(v, np.float64)
            Hh[k] = Hh[k] + v if k in Hh else v
    return S, Hh


def qlist(x: Sequence[float], qs: Sequence[float] = QS) -> List[float]:
    x = np.asarray([v for v in x if v == v], np.float64)
    return [float(v) for v in np.quantile(x, qs)] if x.size else [float("nan")] * len(qs)


def derive(rs: List[Dict[str, Any]], boot: int = N_BOOT) -> Dict[str, Any]:
    S, Hh = pool(rs)
    g = lambda k: Hh.get(k, np.zeros(1))  # noqa: E731
    out: Dict[str, Any] = {"n_seq": len(rs), "sums": dict(S)}
    out["events"] = {"total": S["ev_total"], "duration_s": S["duration_s"],
                     "share_imo": ratio(S, "ev_imo", "ev_total"), "share_stopped_mover": ratio(S, "ev_stopped", "ev_total"),
                     "share_static": ratio(S, "ev_static", "ev_total"),
                     "share_unlabelled_no_depth": ratio(S, "ev_unlab_nodepth", "ev_total"),
                     "share_unlabelled_no_frame_or_flow": float((S["ev_noframe"] + S["ev_noflow"]) / max(S["ev_total"], 1)),
                     "share_mover_no_pose": ratio(S, "ev_mover_nopose", "ev_total"),
                     "share_unknown_mask_id": ratio(S, "ev_unknown_obj", "ev_total"),
                     "share_mask_without_depth": ratio(S, "ev_mask_nodepth", "ev_total"),
                     "in_frame": {k: ratio(S, v, "ev_inframe") for k, v in (
                         ("imo", "ev_imo"), ("stopped_mover", "ev_stopped"), ("static", "ev_static"),
                         ("no_depth", "ev_unlab_nodepth"), ("mover_no_pose", "ev_mover_nopose"),
                         ("unknown_mask_id", "ev_unknown_obj"))},
                     "share_with_frame": ratio(S, "ev_inframe", "ev_total"),
                     "static_px_share_mask0": ratio(S, "px_static_mask0", "px_static")}
    out["speed_quantiles_pxs"] = {"q": list(QS)}
    for k in ("bg_static", "bg_imo", "bg_stopped", "rot_static", "trans_static", "rot_imo", "trans_imo", "res_imo",
              "v_imo", "bgpx_static", "bgpx_imo"):
        out["speed_quantiles_pxs"][k] = hq(g(k), SP_STEP)
    out["depth_quantiles_m"] = {"static": hq(g("depth_static"), 0.02), "imo": hq(g("depth_imo"), 0.02)}
    out["H1"] = {"mover_own_depth": ratio(S, "ev_imo_bg_gt", "ev_imo"),
                 "mover_surround": ratio(S, "ev_imo_sur_gt", "ev_imo_sur_den"),
                 "static": ratio(S, "ev_static_bg_gt", "ev_static"), "stopped": ratio(S, "ev_stopped_bg_gt", "ev_stopped"),
                 "mover_interior": ratio(S, "ev_imo_int_bg_gt", "ev_imo_int"),
                 "static_away_from_movers": ratio(S, "ev_static_far_bg_gt", "ev_static_far"),
                 "interior_share_of_mover_events": ratio(S, "ev_imo_int", "ev_imo"),
                 "away_share_of_static_events": ratio(S, "ev_static_far", "ev_static"),
                 "band_radius_px_q": hq(g("band_r"), 1.0),
                 "mover_px": ratio(S, "px_imo_bg_gt", "px_imo"), "static_px": ratio(S, "px_static_bg_gt", "px_static"),
                 "static_rotation_dominant": ratio(S, "ev_static_rotdom", "ev_static"),
                 "static_translation_dominant": ratio(S, "ev_static_transdom", "ev_static")}
    F = {k: np.concatenate([np.asarray(r["frames"].get(k, []), np.float64) for r in rs]) for k in
         ("rot_med", "rot_p95", "bg_med_static", "trans_med_static", "omega_dps", "vcam_mps", "imo_px")}
    out["H4"] = {"frames": S["fr_flow"], "frames_central": S["fr_central"], "frames_no_flow": S["frames_noflow"],
                 "share_50ms": ratio(S, "fr_rot_50ms", "fr_flow"), "share_5ms": ratio(S, "fr_rot_5ms", "fr_flow"),
                 "share_50ms_p95_pixel": ratio(S, "fr_rotp95_50ms", "fr_flow"),
                 "share_5ms_p95_pixel": ratio(S, "fr_rotp95_5ms", "fr_flow"),
                 "share_50ms_frames_with_mover": ratio(S, "fr_imo_rot_50ms", "fr_imo"),
                 "rot_med_pxs_q": qlist(F["rot_med"]), "bg_med_static_pxs_q": qlist(F["bg_med_static"]),
                 "trans_med_static_pxs_q": qlist(F["trans_med_static"]), "omega_dps_q": qlist(F["omega_dps"]),
                 "vcam_mps_q": qlist(F["vcam_mps"]), "q": list(QS)}
    G: Dict[str, Any] = {"support_share_mover_ev": ratio(S, "g0_imo_ev_sup", "g0_imo_ev_den"),
                         "normal_coverage_mover_ev": ratio(S, "g0_imo_ev_nrm", "g0_imo_ev_den"),
                         "sigma_iso_pxs_q": hq(g("sig_iso_imo"), SF_STEP), "sigma_across_pxs_q": hq(g("sig_across_imo"), SF_STEP),
                         "sigma_hist_cap_pxs": SF_STEP * (SF_NB - 1),
                         "conditional_on_surround": {
                             "mover_full": ratio(S, "g0_imo_ev_full_s0", "g0_imo_ev_sup"),
                             "mover_normal": ratio(S, "g0_imo_ev_norm_s0", "g0_imo_ev_nrm_sup"),
                             "static_parallax_offset": ratio(S, "g0_static_ev_beyond_s0", "g0_static_ev_sup"),
                             "static_support_share": ratio(S, "g0_static_ev_sup", "g0_static_ev_den")},
                         "boundary_band_excluded": {
                             "mover_full": ratio(S, "g0_imo_ev_in_full_s0", "g0_imo_ev_in_den"),
                             "mover_normal": ratio(S, "g0_imo_ev_in_norm_s0", "g0_imo_ev_in_nrm"),
                             "mover_within_iso": ratio(S, "g0_imo_ev_in_within_s0", "g0_imo_ev_in_den"),
                             "static_parallax_offset": ratio(S, "g0_static_ev_in_beyond_s0", "g0_static_ev_in_den")},
                         "offset_d_pxs_q": hq(g("d_imo"), SG_STEP), "aspect_q": hq(g("aspect_imo"), 0.02),
                         "support_fraction_q": hq(g("supfrac_imo"), 0.02), "q": list(QS)}
    for s0 in SIGMA0:
        G[f"sigma0_{s0}"] = {
            "mover_full": ratio(S, f"g0_imo_ev_full_s{s0}", "g0_imo_ev_den"),
            "mover_normal": ratio(S, f"g0_imo_ev_norm_s{s0}", "g0_imo_ev_nrm"),
            "mover_normal_directional": ratio(S, f"g0_imo_ev_normdir_s{s0}", "g0_imo_ev_nrm"),
            "mover_within_iso": ratio(S, f"g0_imo_ev_within_s{s0}", "g0_imo_ev_den"),
            "mover_beyond_iso": ratio(S, f"g0_imo_ev_beyond_s{s0}", "g0_imo_ev_den"),
            "mover_normal_within_iso": ratio(S, f"g0_imo_ev_norm_within_s{s0}", "g0_imo_ev_nrm"),
            "mover_full_px": ratio(S, f"g0_imo_px_full_s{s0}", "g0_imo_px_den"),
            "mover_normal_px": ratio(S, f"g0_imo_px_norm_s{s0}", "g0_imo_px_nrm"),
            "static_parallax_offset": ratio(S, f"g0_static_ev_beyond_s{s0}", "g0_static_ev_den"),
            "static_beyond_across": ratio(S, f"g0_static_ev_beyond_across_s{s0}", "g0_static_ev_den"),
            "static_full_class": ratio(S, f"g0_static_ev_full_s{s0}", "g0_static_ev_den"),
            "static_normal_class": ratio(S, f"g0_static_ev_norm_s{s0}", "g0_static_ev_nrm"),
            "static_parallax_offset_px": ratio(S, f"g0_static_px_beyond_s{s0}", "g0_static_px_den")}
    out["G0"] = G
    out["XAM_GA1"] = {"mover_block_frames": S["xam_blocks"], "share_expected_ge3": ratio(S, "xam_ge3", "xam_blocks"),
                      "share_expected_ge3_local_annulus": ratio(S, "xam_local_ge3", "xam_local_blocks"),
                      "share_observed_ge3": ratio(S, "xam_obs_ge3", "xam_blocks"),
                      "share_speed_bin_fallback": ratio(S, "xam_bin_fallback", "xam_blocks"),
                      "blocks_without_rate": S["xam_blocks_norate"],
                      "share_expected_ge3_counting_no_rate_as_fail": float(
                          S["xam_ge3"] / (S["xam_blocks"] + S["xam_blocks_norate"]))
                      if S["xam_blocks"] + S["xam_blocks_norate"] > 0 else float("nan"),
                      "static_blocks_own_count_ge3": ratio(S, "xam_bg_static_ge3", "xam_bg_static_blocks"),
                      "no_depth_blocks_own_count_ge3": ratio(S, "xam_bg_nodepth_ge3", "xam_bg_nodepth_blocks"),
                      "expected_count_q": hq(g("xam_exp"), XC_STEP), "observed_count_q": hq(g("xam_obs"), XC_STEP),
                      "count_hist_cap": XC_STEP * (XC_NB - 1), "q": list(QS)}
    out["conflict"] = {w: {"share": ratio(S, f"cf_{w}_conflict_posdepth", f"cf_{w}_den"),
                           "share_any_sign": ratio(S, f"cf_{w}_conflict", f"cf_{w}_den"),
                           "share_within_15deg_of_epipolar": ratio(S, f"cf_{w}_conflict_along", f"cf_{w}_den"),
                           "mover_nearer_than_surround": ratio(S, f"cf_{w}_near", f"cf_{w}_den"),
                           "nearer_but_looks_farther_any_sign": ratio(S, f"cf_{w}_near_looks_far", f"cf_{w}_den"),
                           "share_margin_5pxs": ratio(S, f"cf_{w}_conflict_m5", f"cf_{w}_den"),
                           "boundary_band_share": ratio(S, f"cf_{w}_band_posdepth", f"cf_{w}_band_den"),
                           "boundary_band_share_any_sign": ratio(S, f"cf_{w}_band_conflict", f"cf_{w}_band_den"),
                           "boundary_band_within_15deg": ratio(S, f"cf_{w}_band_along", f"cf_{w}_band_den"),
                           "coverage_of_mover": ratio(S, f"cf_{w}_den", f"g0_imo_{w}_den")} for w in ("ev", "px")}
    w50 = [v for r in rs for v in r["win50"]]
    w50o = [v for r in rs for v in r["win50_obj"]]
    rows = np.concatenate([np.asarray(r["obj"]["rows"], np.float64).reshape(-1, 9) for r in rs]) if rs else np.zeros((0, 9))
    mvr = rows[(rows[:, 2] >= MIN_OBJ_PX) & (rows[:, 6] > 0)] if rows.size else rows
    sres = [v for r in rs for v in r["static_res_med"]]
    out["pool"] = {"seconds_with_moving_object": S["sec_imo"], "seconds_with_flow": S["sec_flow"],
                   "frames_with_moving_object": S["fr_imo"],
                   "mover_events_per_50ms_q": qlist(w50), "windows_50ms": len(w50),
                   "share_windows_under_2000_events": float(np.mean(np.array(w50) < 2000)) if w50 else float("nan"),
                   "per_object_events_per_50ms_q": qlist(w50o), "object_windows_50ms": len(w50o),
                   "share_object_windows_under_2000_events": float(np.mean(np.array(w50o) < 2000)) if w50o else float("nan"),
                   "moving_object_depth_m": {"min": float(mvr[:, 5].min()) if mvr.size else float("nan"),
                                             "q": qlist(mvr[:, 5]) if mvr.size else [], "max": float(mvr[:, 5].max()) if mvr.size else float("nan")},
                   "moving_object_px_q": qlist(mvr[:, 2]) if mvr.size else [],
                   "mover_object_frames": S["of_n"],
                   "share_actually_moving_res_gt_5pxs": ratio(S, "of_res_gt5", "of_n"),
                   "share_moving_world_5cms": ratio(S, "of_world", "of_n"),
                   "share_world_moving_with_res_gt_5pxs": ratio(S, "of_world_res_gt5", "of_world"),
                   "share_world_still_with_res_gt_5pxs": float(S["of_notworld_res_gt5"] / max(S["of_n"] - S["of_world"], 1)),
                   "imo_events_with_res_gt_5pxs": ratio(S, "ev_imo_res_gt5", "ev_imo"),
                   "never_moving_object_residual_pxs_q": qlist(sres), "q": list(QS)}
    san: Dict[str, Any] = {"undistort_round_trip_max_px": float(max(r["undist_err_px"] for r in rs)) if rs else float("nan"),
                           "static_residual_max_pxs": 0.0,
                           "sign_static_along_flow": ratio(S, "sgn_static_pos", "sgn_static_den"),
                           "sign_mover_along_mover_flow": ratio(S, "sgn_imo_pos", "sgn_imo_den"),
                           "sign_mover_along_background_flow": ratio(S, "sgn_imo_bg_pos", "sgn_imo_bg_den"),
                           "normal_speed_measured_over_predicted_q": [float(2.0 ** v) for v in hq(g("nspeed_log2ratio"), 0.1, QS, -4.0)]}
    keys = sorted({k for r in rs for k in r["san"]})
    for k in keys:
        v = [x for r in rs for x in r["san"].get(k, []) if x == x]
        san[k] = {"n": len(v), "median": float(np.median(v)) if v else float("nan"),
                  "max": float(np.max(v)) if v else float("nan")}
    out["sanity"] = san
    # headline shares with a per-sequence bootstrap interval of the pooled ratio
    rng = np.random.default_rng(0)
    idx = rng.integers(len(rs), size=(boot, len(rs))) if rs else np.zeros((0, 0), np.int64)
    head = {}
    for lab, a, b in HEAD:
        num = np.array([r["S"].get(a, 0.0) for r in rs]); den = np.array([r["S"].get(b, 0.0) for r in rs])
        with np.errstate(invalid="ignore", divide="ignore"):
            bs = num[idx].sum(1) / den[idx].sum(1) if len(rs) else np.zeros(0)
        bs = bs[np.isfinite(bs)]
        head[lab] = {"share": ratio(S, a, b), "ci95": [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]
                     if bs.size else [float("nan")] * 2, "num": float(num.sum()), "den": float(den.sum()),
                     "seq_with_den": int((den > 0).sum())}
    out["headline"] = head
    return out


def verdicts(dv: Dict[str, Any]) -> Dict[str, str]:
    h = dv["headline"]
    s = lambda k: h[k]["share"]  # noqa: E731
    g0, par = s("G0 mover events, normal-projected flow"), s("G0 static events beyond 2 sigma_iso (parallax-offset)")
    ga1 = s("G-A1 mover blocks, expected bg count >= 3 / 50 ms")
    cf = s("Conflict share, mover events (depth vs motion order)")
    h1, h4 = s("H1 mover events, bg > 7 px / 100 ms (own depth)"), s("H4 frames, rotation > 8 px / 50 ms (median pixel)")
    h4b = s("H4 frames, rotation > 8 px / 5 ms (median pixel)")
    g0f = s("G0 mover events, full flow")
    nm = "not measurable"

    def three(x: float, p: float, k: float) -> str:
        return nm if x != x else ("pass" if x >= p else ("kill" if x < k else "between"))

    def gate(mv: float, st: float) -> str:
        a, b = three(mv, 0.20, 0.10), three(st, 0.10, 0.05)
        if nm in (a, b):
            return nm
        return "pass" if a == b == "pass" else ("kill" if a == b == "kill" else f"between (mover {a}, static {b})")

    v = {"H1": nm if h1 != h1 else ("kill (under 20%)" if h1 < 0.20 else "testable (>= 20%)"),
         "H4": nm if h4 != h4 else ("kill (under 10%)" if h4 < 0.10 else "testable (>= 10%)"),
         "H4 at a 5 ms tick": nm if h4b != h4b else ("kill (under 10%)" if h4b < 0.10 else "testable (>= 10%)"),
         "G0": gate(g0, par),
         "G0 on full flow": gate(g0f, par),
         "G0_parts": f"mover normal {g0:.3f}, mover full {g0f:.3f} (pass 0.20, kill 0.10); static parallax-offset "
                     f"{par:.3f} (pass 0.10, kill 0.05)",
         "G-A1 proxy": nm if ga1 != ga1 else
         ("pass (>= 25%)" if ga1 >= 0.25 else ("kill (under 10%)" if ga1 < 0.10 else "between bars")),
         "POC/OCM": nm if cf != cf else ("closed (conflict under 10%)" if cf < 0.10 else "not closed by the 10% line")}
    return v


# ============================================================================ printing
def pct(x: float) -> str:
    return "   nan" if x != x else f"{100 * x:6.1f}"


def fq(q: Sequence[float], fmt: str = "{:.0f}") -> str:
    return " / ".join("nan" if v != v else fmt.format(v) for v in q)


def report(tag: str, dv: Dict[str, Any]) -> None:
    print(f"\n================ {tag}: {dv['n_seq']} sequences ================")
    e = dv["events"]
    print(f"events {e['total'] / 1e6:.1f} M over {e['duration_s']:.1f} s | on moving movers {pct(e['share_imo'])}%  "
          f"stopped movers {pct(e['share_stopped_mover'])}%  static {pct(e['share_static'])}%  no depth "
          f"{pct(e['share_unlabelled_no_depth'])}% (of which on a mask {pct(e['share_mask_without_depth'])}%)  no frame / flow "
          f"{pct(e['share_unlabelled_no_frame_or_flow'])}%  mover without pose {pct(e['share_mover_no_pose'])}%  unknown mask id "
          f"{pct(e['share_unknown_mask_id'])}%")
    ef = e["in_frame"]
    print(f"of the events with a frame ({pct(e['share_with_frame'])}% of all): moving movers {pct(ef['imo'])}%  stopped movers "
          f"{pct(ef['stopped_mover'])}%  static {pct(ef['static'])}%  no depth {pct(ef['no_depth'])}%  mover without pose "
          f"{pct(ef['mover_no_pose'])}%  unknown mask id {pct(ef['unknown_mask_id'])}%")
    print(f"static pixels that are mask-0 with depth: {pct(e['static_px_share_mask0'])}%")
    sq = dv["speed_quantiles_pxs"]
    print("speed at events, px/s, quantiles 5 / 25 / 50 / 75 / 95:")
    for k, lab in (("bg_static", "background, static events"), ("rot_static", "  rotation part"),
                   ("trans_static", "  translation part"), ("bg_imo", "background at mover events (own depth)"),
                   ("v_imo", "mover flow at mover events"), ("res_imo", "mover residual at mover events"),
                   ("bg_stopped", "background at stopped-mover events")):
        print(f"    {lab:42s} {fq(sq[k])}")
    dq = dv["depth_quantiles_m"]
    print(f"depth at events, m: static {fq(dq['static'], '{:.2f}')} | movers {fq(dq['imo'], '{:.2f}')}")
    h4 = dv["H4"]
    print(f"camera: omega deg/s {fq(h4['omega_dps_q'], '{:.1f}')} | speed m/s {fq(h4['vcam_mps_q'], '{:.3f}')} | "
          f"frame-median rotation flow px/s {fq(h4['rot_med_pxs_q'])} | static background px/s {fq(h4['bg_med_static_pxs_q'])}")
    h1 = dv["H1"]
    print(f"H1  mover events with bg > 7 px / 100 ms: own depth {pct(h1['mover_own_depth'])}%  surround "
          f"{pct(h1['mover_surround'])}% | static events {pct(h1['static'])}% | static rotation-dominant "
          f"(|trans| < |rot| / 4) {pct(h1['static_rotation_dominant'])}%  translation-dominant "
          f"{pct(h1['static_translation_dominant'])}%")
    print(f"    boundary band excluded (radius px {fq(h1['band_radius_px_q'])}): mover interior {pct(h1['mover_interior'])}% "
          f"({pct(h1['interior_share_of_mover_events'])}% of mover events) | static away from movers "
          f"{pct(h1['static_away_from_movers'])}% ({pct(h1['away_share_of_static_events'])}% of static events)")
    print(f"H4  frames with rotation > 8 px per 50 ms: {pct(h4['share_50ms'])}% (p95 pixel {pct(h4['share_50ms_p95_pixel'])}%, "
          f"frames with a mover {pct(h4['share_50ms_frames_with_mover'])}%) | per 5 ms: {pct(h4['share_5ms'])}% "
          f"(p95 pixel {pct(h4['share_5ms_p95_pixel'])}%) | frames {h4['frames']:.0f}, central {h4['frames_central']:.0f}, "
          f"no flow {h4['frames_no_flow']:.0f}")
    G = dv["G0"]
    print(f"G0  surround found for {pct(G['support_share_mover_ev'])}% of mover events, edge normal for "
          f"{pct(G['normal_coverage_mover_ev'])}% | sigma_iso px/s {fq(G['sigma_iso_pxs_q'], '{:.2f}')} | sigma_across "
          f"{fq(G['sigma_across_pxs_q'], '{:.2f}')} | mover offset |d| {fq(G['offset_d_pxs_q'], '{:.1f}')}")
    gc, gb = G["conditional_on_surround"], G["boundary_band_excluded"]
    print(f"    given a surround: mover full {pct(gc['mover_full'])}%  normal {pct(gc['mover_normal'])}% | static par-offset "
          f"{pct(gc['static_parallax_offset'])}% (surround for {pct(gc['static_support_share'])}% of static events)")
    print(f"    boundary band excluded: mover full {pct(gb['mover_full'])}%  normal {pct(gb['mover_normal'])}%  within-iso "
          f"{pct(gb['mover_within_iso'])}% | static par-offset {pct(gb['static_parallax_offset'])}%")
    print("    sigma0   mover: full  normal  normal-dir  within-iso  beyond-iso | static: par-offset  beyond-across  "
          "full-class  normal-class")
    for s0 in SIGMA0:
        r = G[f"sigma0_{s0}"]
        print(f"    {s0:5d}        {pct(r['mover_full'])}  {pct(r['mover_normal'])}      {pct(r['mover_normal_directional'])}"
              f"      {pct(r['mover_within_iso'])}      {pct(r['mover_beyond_iso'])} |          {pct(r['static_parallax_offset'])}"
              f"         {pct(r['static_beyond_across'])}      {pct(r['static_full_class'])}        {pct(r['static_normal_class'])}")
    x = dv["XAM_GA1"]
    print(f"G-A1 proxy  mover block-frames {x['mover_block_frames']:.0f}: expected bg count >= 3 in {pct(x['share_expected_ge3'])}% "
          f"(local annulus rate {pct(x['share_expected_ge3_local_annulus'])}%; observed count >= 3 {pct(x['share_observed_ge3'])}%) | "
          f"expected count {fq(x['expected_count_q'], '{:.1f}')} | observed {fq(x['observed_count_q'], '{:.1f}')} "
          f"(values at {x['count_hist_cap']:.0f} are the histogram cap) | speed-bin fallback "
          f"{pct(x['share_speed_bin_fallback'])}% | blocks with no static rate {x['blocks_without_rate']:.0f} (counted as "
          f"failing: {pct(x['share_expected_ge3_counting_no_rate_as_fail'])}%)")
    print(f"    check on real background blocks of the same frames, own single-window count scaled to 50 ms >= 3: static "
          f"blocks {pct(x['static_blocks_own_count_ge3'])}% | no-depth blocks (untracked room) "
          f"{pct(x['no_depth_blocks_own_count_ge3'])}%")
    for w, lab in (("ev", "events"), ("px", "pixels")):
        c = dv["conflict"][w]
        print(f"conflict ({lab})  depth vs motion order disagree {pct(c['share'])}% (5 px/s margin {pct(c['share_margin_5pxs'])}%; "
              f"within 15 deg of epipolar {pct(c['share_within_15deg_of_epipolar'])}%; any sign of parallax "
              f"{pct(c['share_any_sign'])}%) | mover nearer than surround {pct(c['mover_nearer_than_surround'])}% | boundary band "
              f"{pct(c['boundary_band_share'])}% (within 15 deg {pct(c['boundary_band_within_15deg'])}%, any sign "
              f"{pct(c['boundary_band_share_any_sign'])}%) | defined for {pct(c['coverage_of_mover'])}% of mover {lab}")
    p = dv["pool"]
    print(f"pool  seconds with a moving object {p['seconds_with_moving_object']:.1f} of {p['seconds_with_flow']:.1f} | "
          f"mover events per 50 ms {fq(p['mover_events_per_50ms_q'])} ({p['windows_50ms']} windows, "
          f"{pct(p['share_windows_under_2000_events'])}% under 2000) | per object {fq(p['per_object_events_per_50ms_q'])} "
          f"({pct(p['share_object_windows_under_2000_events'])}% under 2000)")
    md = p["moving_object_depth_m"]
    print(f"      moving-object depth m: min {md['min']:.2f}, q {fq(md['q'], '{:.2f}')}, max {md['max']:.2f} | mask px "
          f"{fq(p['moving_object_px_q'])} | mover object-frames {p['mover_object_frames']:.0f}: residual > 5 px/s "
          f"{pct(p['share_actually_moving_res_gt_5pxs'])}%, world speed > 5 cm/s {pct(p['share_moving_world_5cms'])}% "
          f"(of those residual > 5 px/s {pct(p['share_world_moving_with_res_gt_5pxs'])}%; of world-still "
          f"{pct(p['share_world_still_with_res_gt_5pxs'])}%)")
    s = dv["sanity"]
    md_ = lambda k: s[k]["median"] if k in s else float("nan")  # noqa: E731
    print("sanity:")
    print(f"    undistortion round trip max {s['undistort_round_trip_max_px']:.2e} px | static residual 0 by construction; "
          f"never-moving objects' pose-derived residual px/s {fq(p['never_moving_object_residual_pxs_q'], '{:.1f}')}")
    print(f"    rotation + translation: independent translation-only step differs from total - rotation by median "
          f"{md_('decomp_gap_med_pxs'):.3f} px/s (max {s.get('decomp_gap_max_pxs', {}).get('max', float('nan')):.2f}) "
          f"at a median total of {md_('decomp_total_med_pxs'):.1f} px/s")
    mx_ = lambda k: s[k]["max"] if k in s else float("nan")  # noqa: E731
    print(f"    annulus statistics, FFT against a direct sum at {s.get('ann_mu_err_pxs', {}).get('n', 0)} sampled pixels: "
          f"max error mu {mx_('ann_mu_err_pxs'):.2e} px/s, sigma_iso {mx_('ann_sigiso_err_pxs'):.2e}, sigma_across "
          f"{mx_('ann_sigacross_err_pxs'):.2e}, count {mx_('ann_n_err'):.1f} (direct sigma_iso median "
          f"{md_('ann_sigiso_direct_pxs'):.2f} px/s)")
    for tag_, lab in (("1", "next frame"), ("6", "6 frames ahead")):
        print(f"    depth of warped static pixels, {lab} (median shift {md_(f'warp{tag_}_shift_med_px'):.2f} px): "
              f"assumed pose {md_(f'warp{tag_}_wc_med_mm'):.1f} mm ({pct(md_(f'warp{tag_}_wc_lt10mm'))}% < 10 mm) | inverse "
              f"convention {md_(f'warp{tag_}_cw_med_mm'):.1f} mm ({pct(md_(f'warp{tag_}_cw_lt10mm'))}%) | no motion "
              f"{md_(f'warp{tag_}_id_med_mm'):.1f} mm ({pct(md_(f'warp{tag_}_id_lt10mm'))}%)")
        print(f"    warped mover pixels landing on the same mask id, {lab}: object pose {pct(md_(f'objwarp{tag_}_co_same'))}% "
              f"({md_(f'objwarp{tag_}_co_med_mm'):.1f} mm) | inverse convention {pct(md_(f'objwarp{tag_}_oc_same'))}% "
              f"({md_(f'objwarp{tag_}_oc_med_mm'):.1f} mm) | camera only {pct(md_(f'objwarp{tag_}_cam_same'))}% | no motion "
              f"{pct(md_(f'objwarp{tag_}_id_same'))}%")
    for nm in ("static", "imo"):
        print(f"    dataset_flow.npz, {nm}: reference median {md_(f'ref_{nm}_mag_px'):.3f} px / 10 ms; end-point error "
              f"{md_(f'ref_{nm}_epe_px'):.3f} px (x/y swapped {md_(f'ref_{nm}_epe_swapped_px'):.3f}, negated "
              f"{md_(f'ref_{nm}_epe_negated_px'):.3f}); reference finite on {pct(md_(f'ref_{nm}_finite'))}% of the pixels")
    print(f"    depth reading, static pixels > {FAR_PX:.0f} px from the principal point: warped depth 6 frames ahead (radial "
          f"shift {md_('farwarp6_radial_shift_med_px'):.2f} px) z along the axis {md_('farwarp6_z_med_mm'):.2f} mm "
          f"({pct(md_('farwarp6_z_lt2mm'))}% < 2 mm) against Euclidean range {md_('farwarp6_range_med_mm'):.2f} mm "
          f"({pct(md_('farwarp6_range_lt2mm'))}%) | dataset_flow.npz end-point error z {md_('reffar_z_epe_px'):.3f} px, range "
          f"{md_('reffar_range_epe_px'):.3f} px on {md_('reffar_mag_px'):.3f} px ({s.get('reffar_z_epe_px', {}).get('n', 0)} frames)")
    print(f"    time-surface gradient along the predicted flow: static events {pct(s['sign_static_along_flow'])}% | mover "
          f"events along mover flow {pct(s['sign_mover_along_mover_flow'])}%, along background flow "
          f"{pct(s['sign_mover_along_background_flow'])}% | measured / predicted normal speed "
          f"{fq(s['normal_speed_measured_over_predicted_q'], '{:.2f}')}")
    print("headline shares (pooled; per-sequence bootstrap 95% interval):")
    for lab, r in dv["headline"].items():
        print(f"    {lab:55s} {pct(r['share'])}%  [{pct(r['ci95'][0])}, {pct(r['ci95'][1])}]  ({r['seq_with_den']} seq)")
    print("bars:", json.dumps(verdicts(dv)))


def seq_table(rs: List[Dict[str, Any]], per: Dict[str, Dict[str, Any]]) -> None:
    print("\nper sequence (shares in %; speeds px/s, median over events; nofr = events with no depth frame / flow; nodp = "
          "no depth; H1in = H1 on the mask interior; G0f / G0n = full / normal-projected, of all mover events)")
    print(f"{'sequence':30s} {'split':5s} {'s':>5s} {'Mev':>6s} {'imo':>5s} {'stat':>5s} {'nodp':>5s} {'nofr':>5s} {'bgSt':>5s} "
          f"{'bgMv':>5s} {'res':>5s} {'H1mv':>5s} {'H1in':>5s} {'H1st':>5s} {'H4_50':>5s} {'H4_5':>5s} {'sup':>5s} {'G0f':>5s} "
          f"{'G0n':>5s} {'par':>5s} {'GA1':>5s} {'conf':>5s} {'sec_mv':>6s} {'ev50':>7s}")
    for r in rs:
        d = per[r["name"]]
        e, sq, h = d["events"], d["speed_quantiles_pxs"], d["headline"]
        g = lambda k: h[k]["share"]  # noqa: E731
        print(f"{r['name'][:30]:30s} {r['split']:5s} {e['duration_s']:5.1f} {e['total'] / 1e6:6.1f} {pct(e['share_imo'])[1:]} "
              f"{pct(e['share_static'])[1:]} {pct(e['share_unlabelled_no_depth'])[1:]} "
              f"{pct(e['share_unlabelled_no_frame_or_flow'])[1:]} {sq['bg_static'][2]:5.0f} {sq['bg_imo'][2]:5.0f} "
              f"{sq['res_imo'][2]:5.0f} {pct(d['H1']['mover_own_depth'])[1:]} {pct(d['H1']['mover_interior'])[1:]} "
              f"{pct(d['H1']['static'])[1:]} {pct(d['H4']['share_50ms'])[1:]} {pct(d['H4']['share_5ms'])[1:]} "
              f"{pct(d['G0']['support_share_mover_ev'])[1:]} "
              f"{pct(g('G0 mover events, full flow'))[1:]} {pct(g('G0 mover events, normal-projected flow'))[1:]} "
              f"{pct(g('G0 static events beyond 2 sigma_iso (parallax-offset)'))[1:]} "
              f"{pct(g('G-A1 mover blocks, expected bg count >= 3 / 50 ms'))[1:]} "
              f"{pct(g('Conflict share, mover events (depth vs motion order)'))[1:]} "
              f"{d['pool']['seconds_with_moving_object']:6.1f} {d['pool']['mover_events_per_50ms_q'][2]:7.0f}")


# ============================================================================ layout inspection
def short(v, depth=0, maxd=4):
    if isinstance(v, dict):
        if depth >= maxd:
            return "{...%d keys}" % len(v)
        return "{" + ", ".join(f"{k!r}: {short(x, depth + 1, maxd)}" for k, x in list(v.items())[:40]) + "}"
    if isinstance(v, (list, tuple)):
        return f"[len {len(v)}; first: {short(v[0], depth + 1, maxd) if len(v) else ''}]"
    if isinstance(v, np.ndarray):
        return f"ndarray{v.shape} {v.dtype}"
    return repr(v)


def inspect(d: str) -> None:
    print("==", d, flush=True)
    info = np.load(os.path.join(d, "dataset_info.npz"), allow_pickle=True)
    for k in info.files:
        print(" info", k, info[k].shape, info[k].dtype)
    meta = info["meta"].item()
    print("meta keys", list(meta.keys()), "\nmeta['meta']", meta["meta"])
    fr = meta["frames"]
    print("n frames", len(fr), "with gt_frame", sum("gt_frame" in f for f in fr))
    print("frame[0]", short(fr[0], maxd=6))
    print("frames without gt_frame (positions)", [i for i, f in enumerate(fr) if "gt_frame" not in f][:40])
    for name in ("depth", "mask", "flow"):
        p = os.path.join(d, f"dataset_{name}.npz")
        if os.path.exists(p):
            z = np.load(p, allow_pickle=True)
            a = z[z.files[0]]
            print(name, "n keys", len(z.files), "first", sorted(z.files)[:3], a.shape, a.dtype)
    t = np.load(os.path.join(d, "dataset_events_t.npy"), mmap_mode="r")
    print("events t", t.shape, t.dtype, float(t[0]), float(t[-1]))


def no_nan(v):
    """NaN / inf -> None so the file is valid JSON."""
    if isinstance(v, float):
        return v if np.isfinite(v) else None
    if isinstance(v, dict):
        return {k: no_nan(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [no_nan(x) for x in v]
    if isinstance(v, np.generic):
        return no_nan(v.item())
    return v


# ============================================================================ main
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0, help="first N sequences (eval first, then train): smoke runs")
    ap.add_argument("--seqs", default="", help="comma-separated substrings of sequence names")
    ap.add_argument("--out", default="census.json", help="file name under measure/evimo2/")
    ap.add_argument("--workers", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", "1")))
    ap.add_argument("--san-step", type=int, default=10, help="sanity checks every N-th depth frame (0 = off)")
    ap.add_argument("--boot", type=int, default=N_BOOT)
    ap.add_argument("--inspect", action="store_true")
    a = ap.parse_args()
    jobs = [(d, sp, a.san_step) for sp in ("eval", "train") for d in sorted(glob.glob(os.path.join(ROOT, sp, "*/")))]
    if a.seqs:
        jobs = [j for j in jobs if any(s in j[0] for s in a.seqs.split(","))]
    if a.limit:
        jobs = jobs[:a.limit]
    if a.inspect:
        for j in jobs[:a.limit or 1]:
            inspect(j[0])
        return
    print(f"{len(jobs)} sequences, {a.workers} workers", flush=True)
    t0 = time.time()
    rs: List[Dict[str, Any]] = []
    if a.workers > 1 and len(jobs) > 1:
        with mp.get_context("fork").Pool(min(a.workers, len(jobs))) as pl:
            for r in pl.imap_unordered(census_seq, jobs):
                print(f"  done {r['name']} ({r['split']}) {r['S'].get('fr_flow', 0):.0f} frames in {r['time_s']:.0f} s", flush=True)
                rs.append(r)
    else:
        for j in jobs:
            r = census_seq(j)
            print(f"  done {r['name']} ({r['split']}) {r['S'].get('fr_flow', 0):.0f} frames in {r['time_s']:.0f} s", flush=True)
            rs.append(r)
    order = {os.path.basename(j[0].rstrip("/")): k for k, j in enumerate(jobs)}
    rs.sort(key=lambda r: order[r["name"]])
    per = {r["name"]: derive([r], boot=0) for r in rs}
    groups = {"overall": rs, "eval": [r for r in rs if r["split"] == "eval"], "train": [r for r in rs if r["split"] == "train"]}
    agg = {k: derive(v, a.boot) for k, v in groups.items() if v}
    seq_table(rs, per)
    for k, v in agg.items():
        report(k, v)
    os.makedirs(OUT_DIR, exist_ok=True)
    out = {"config": {"root": ROOT, "limit": a.limit, "seqs": a.seqs, "san_step": a.san_step, "boot": a.boot,
                      "n_sequences": len(rs), "h1": [H1_DISP, H1_HORIZON], "h4": [H4_CELL, list(H4_TICKS)],
                      "annulus": [R_IN, R_OUT, MIN_SUP], "nsig": NSIG, "sigma0": list(SIGMA0),
                      "xam": {"block": BLOCK, "tick": XAM_TICK, "count": XAM_COUNT, "majority": XAM_MAJ,
                              "speed_edges": XAM_EDGES.tolist(), "min_px": XAM_MIN_PX},
                      "moving_px_s": MOVING_PX_S, "min_obj_px": MIN_OBJ_PX, "frame_half_s": FRAME_HALF,
                      "speed_hist": [SP_STEP, SP_NB], "offset_hist": [SG_STEP, SG_NB], "sigma_hist": [SF_STEP, SF_NB],
                      "count_hist": [XC_STEP, XC_NB], "band_px": [BAND_MIN, BAND_MAX], "far_px": FAR_PX},
           "definitions": __doc__, "aggregate": agg, "verdicts": {k: verdicts(v) for k, v in agg.items()},
           "per_sequence": {r["name"]: {"split": r["split"], **per[r["name"]], "histograms": r["H"], "frames": r["frames"],
                                        "objects": r["obj"], "win50": r["win50"], "win50_obj": r["win50_obj"],
                                        "sanity_raw": r["san"], "n_objects": r["n_objects"], "n_movers": r["n_movers"],
                                        "time_s": r["time_s"]} for r in rs}}
    path = os.path.join(OUT_DIR, a.out)
    tmp = f"{path}.{os.getpid()}.tmp"
    with open(tmp, "w") as fh:
        json.dump(no_nan(out), fh, allow_nan=False)        # undefined shares are null, not a bare NaN
    os.replace(tmp, path)
    print(f"\nwrote {path} ({os.path.getsize(path) / 1e6:.1f} MB) in {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()

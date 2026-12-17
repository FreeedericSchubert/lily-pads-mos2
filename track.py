"""Step 2+3: find defects without prior locations or biases, track them, extract I-V.

1. Each frame -> signed z-map: smoothed, line-flattened (trace+retrace)/2 divided by the
   noise of the same filter applied to (trace-retrace)/2 (static features cancel there,
   scan noise stays). Shifted onto the common grid with the drift from drift.py.
2. Detection score per pixel = max over sliding bias windows (4 frames = 2 biases x 2
   scans) of mean |z|. A defect visible in any bias range scores high there; pure noise
   gives ~0.8. Candidates: peaks with score > Z_DET, seen in >= MIN_WINDOWS windows
   (persistence) and compact (not a scan-line streak). Peaks without a saddle between
   them (score stays above SADDLE x the weaker peak) are one defect and are merged.
3. Per defect and frame: visibility z at the drift-predicted centre; where visible, local
   refinement of the position (tracking check); current in a disk (defect) and an annulus
   (local background, other defects masked), trace and retrace separately.
   Uncertainty of I_def - I_bg: the same disk-minus-annulus statistic on (trace-retrace)/2
   at random positions.
4. Flags per bias: 'hidden' if |z| < Z_VIS (indistinguishable from surroundings);
   'untracked' if the refined position is off the drift prediction by > half a radius.

Usage: python track.py A|B  -> results/defects_{g}.npz/.json, figs/detect_{g}.png, figs/iv_{g}.png
"""
import os, sys, json
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import ndimage as ndi
from scipy.signal import savgol_filter
from skimage.feature import peak_local_max
from common import load_group, zmap, smooth_flat, robust_sigma, HERE

Z_DET = 6.0        # detection threshold: robust z of the score map
MIN_WINDOWS = 2    # persistence: bias windows in which the peak exceeds the threshold
MAX_ASPECT = 2.5   # compactness: longer/shorter axis of the score blob
Z_VIS = 3.0        # per-frame visibility threshold
MIN_SEP_NM = 2.0
WIN = 4            # frames per detection window
SADDLE = 0.5       # two peaks are one defect unless the score dips below this fraction of the weaker one between them
N_NULL = 300       # random positions drawn for the spatial null of the I-V contrast
I_BG_MIN = 5e-12   # A; relative contrast only where |I_bg| exceeds this
N_NULL_USE = 40    # defect-free positions used per frame


def shift_stack(maps, shifts):
    return np.array([ndi.shift(m, s, order=1, mode="constant", cval=np.nan) for m, s in zip(maps, shifts)])


def radial_profile(img, c, rmax):
    yy, xx = np.indices(img.shape)
    r = np.hypot(yy - c[0], xx - c[1])
    rb = np.arange(0, rmax + 1)
    prof = np.array([np.nanmean(img[(r >= a) & (r < a + 1)]) if ((r >= a) & (r < a + 1)).any() else np.nan
                     for a in rb])
    return rb, prof


def blob_aspect(score, c, thr):
    """Aspect ratio of the connected region around c where score > thr (second moments)."""
    lab, _ = ndi.label(np.nan_to_num(score) > thr)
    m = lab == lab[tuple(c)]
    yx = np.argwhere(m).astype(float)
    if len(yx) < 5:
        return 1.0
    ev = np.linalg.eigvalsh(np.cov(yx.T))
    return float(np.sqrt(ev[1] / max(ev[0], 1e-6)))


def merge_same_blob(score, cand, frac=SADDLE):
    """Keep one peak per defect. A weaker peak is dropped if, on the straight line to a stronger
    kept peak, the score never falls below frac x its own score: no saddle between them, so it is
    a shoulder of the same blob (a noisy maximum on the halo), not a second defect."""
    sc = np.nan_to_num(score, nan=0.0)
    order = sorted(range(len(cand)), key=lambda i: -sc[tuple(cand[i])])
    kept = []
    for i in order:
        c = cand[i]
        same = False
        for j in kept:
            n = int(np.ceil(np.hypot(*(cand[j] - c)))) + 1
            line = ndi.map_coordinates(sc, [np.linspace(c[0], cand[j][0], n), np.linspace(c[1], cand[j][1], n)], order=1)
            if line.min() >= frac * sc[tuple(c)]:
                same = True; break
        if not same:
            kept.append(i)
    return cand[sorted(kept)] if len(kept) else cand[:0]


def disk_annulus(img, c, r, others, yy, xx):
    rr = np.hypot(yy - c[0], xx - c[1])
    dm = rr < r
    bm = (rr >= 1.5 * r) & (rr < 2.5 * r)
    for c2, r2 in others:
        bm &= np.hypot(yy - c2[0], xx - c2[1]) >= 1.5 * r2
    if dm.sum() < 3 or bm.sum() < 10:
        return np.nan, np.nan
    return img[dm].mean(), img[bm].mean()


def fit_single_blob(d, sh, px, bias):
    """Field filled by one feature (no defect-free area): fit Gaussian + plane to the aligned,
    lightly smoothed current of every bias window; keep windows where the blob is well
    determined (|A| > 2 sd, R2 > 0.3, width not at its bound) and take robust medians."""
    from scipy.optimize import least_squares
    S = np.array([smooth_flat(c.mean(0), px, 0.3) for c in d["cur"]])
    Sal = shift_stack(S, sh)
    n, H, W = Sal.shape
    o = np.argsort(bias, kind="stable")
    cov = np.isfinite(Sal).mean(0) > 0.5
    yy, xx = np.indices((H, W))
    smax = 150.0
    def model(p, y, x):
        A, cy, cx, s, c0, gy, gx = p
        return A * np.exp(-((y - cy) ** 2 + (x - cx) ** 2) / (2 * s * s)) + c0 + gy * (y - H / 2) + gx * (x - W / 2)
    fits = []
    for k in range(0, n - WIN + 1, 2):
        w = np.nanmean(Sal[o[k:k + WIN]], 0)
        m = cov & np.isfinite(w)
        y, x, v = yy[m][::7], xx[m][::7], w[m][::7]
        sc = v.std()
        best = None
        for cy0, cx0 in [(H / 4, W / 4), (H / 4, 3 * W / 4), (H / 2, W / 2), (3 * H / 4, W / 4), (3 * H / 4, 3 * W / 4)]:
            for sgn in (1, -1):
                r = least_squares(lambda p: (model(p, y, x) - v) / sc, [sgn * 2 * sc, cy0, cx0, 40, np.median(v), 0, 0],
                                  bounds=([-np.inf, -50, -50, 8, -np.inf, -np.inf, -np.inf],
                                          [np.inf, H + 50, W + 50, smax, np.inf, np.inf, np.inf]))
                if best is None or r.cost < best.cost:
                    best = r
        A, cy, cx, sg = best.x[:4]
        fits.append((bias[o[k:k + WIN]].mean(), A / sc, cy, cx, sg, 1 - 2 * best.cost / len(v)))
    f = np.array(fits)
    good = (np.abs(f[:, 1]) > 2) & (f[:, 5] > 0.3) & (f[:, 4] < 0.95 * smax) \
        & (f[:, 2] > 0) & (f[:, 2] < H) & (f[:, 3] > 0) & (f[:, 3] < W)
    c = np.median(f[good, 2:4], 0)
    good &= np.hypot(f[:, 2] - c[0], f[:, 3] - c[1]) < np.median(f[good, 4])   # one cluster
    c = np.median(f[good, 2:4], 0)
    sig = np.median(f[good, 4])
    spread = np.median(np.hypot(f[good, 2] - c[0], f[good, 3] - c[1]))
    print(f"  single-blob fit: {good.sum()}/{len(f)} windows agree, centre ({c[0]:.0f},{c[1]:.0f}) "
          f"+- {spread * px:.2f} nm, sigma {sig * px:.2f} nm, biases {sorted(set(np.round(f[good, 0], 1)))}")
    return np.round(c).astype(int), 1.1774 * sig, int(good.sum()), f


def main(g):
    d = load_group(g)
    # current-amplifier offset: the median current of the 0 V scans of each dataset (true
    # current is zero there). Constant within +-1 pA over 3.5 h, same for trace and retrace.
    offsets = {}
    for dsn in np.unique(d["ds"]):
        m0 = (d["ds"] == dsn) & (np.abs(d["bias"]) < 0.05)
        offsets[int(dsn)] = float(np.median(d["cur"][m0]))
        d["cur"][d["ds"] == dsn] -= offsets[int(dsn)]
    print("  current offset per dataset [pA]:", {k: round(v * 1e12, 1) for k, v in offsets.items()})
    dr = np.load(os.path.join(HERE, "results", f"drift_{g}.npz"))
    px, sh, bias = d["px_nm"], dr["shift"], d["bias"]
    n, H, W = len(bias), *d["cur"].shape[-2:]
    Z = np.array([zmap(c, px) for c in d["cur"]])
    Zal = shift_stack(Z, sh)
    cover = np.isfinite(Zal).mean(0) > 0.9

    # ---- detection
    absZ = np.abs(Zal)
    order = np.argsort(bias, kind="stable")                    # by bias, both sweeps mixed
    starts = list(range(0, n - WIN + 1, 2))
    win_means = np.array([np.nanmean(absZ[order[k:k + WIN]], 0) for k in starts])
    win_bias = np.array([bias[order[k:k + WIN]].mean() for k in starts])
    score = np.nanmax(win_means, 0)
    score[~cover] = np.nan
    # the trace-retrace noise misses line noise shared by both passes, so the threshold
    # is set on the score map's own robust spread (most of the field is defect-free)
    med, rs = np.nanmedian(score), robust_sigma(score[np.isfinite(score)])
    thr = med + Z_DET * rs
    cand = peak_local_max(np.nan_to_num(score, nan=0), min_distance=int(MIN_SEP_NM / px),
                          threshold_abs=thr, exclude_border=int(0.5 / px))
    n_raw = len(cand)
    cand = merge_same_blob(score, cand)
    if len(cand) < n_raw:
        print(f"  merged {n_raw - len(cand)} shoulder peak(s) into a stronger defect")
    single, blob_fits = False, None
    if len(cand) == 0:
        # no peak stands out: one feature fills the field and there is no defect-free area
        # for a robust threshold -> per-window Gaussian + plane fit (fit_single_blob)
        print("  no peak above robust threshold; one feature fills the field -> blob fit")
        c, r_fit, n_good, blob_fits = fit_single_blob(d, sh, px, bias)
        single = n_good >= 2 * MIN_WINDOWS
        cand = np.array([c]) if single else np.zeros((0, 2), int)
    low_conf = single
    pk, rejected = [], []
    for c in cand:
        if single:
            pk.append(c); print(f"  candidate {tuple(c)} from blob fit -> defect"); continue
        nwin = int((win_means[:, c[0], c[1]] > thr).sum())
        asp = blob_aspect(score, c, 0.5 * score[tuple(c)])
        ok = nwin >= MIN_WINDOWS and asp <= MAX_ASPECT
        (pk if ok else rejected).append(c)
        print(f"  candidate {tuple(c)} score {score[tuple(c)]:.1f} windows {nwin} aspect {asp:.1f}"
              f" -> {'defect' if ok else 'rejected'}")
    pk = np.array(pk, int).reshape(-1, 2)
    print(g, "defects:", len(pk))

    # ---- size: radius where the mean |z| excess falls to half
    mean_abs = np.nanmean(absZ, 0)
    rmax = int(min(5.0 / px, H / 3))
    radii = []
    for c in pk:
        rb, prof = radial_profile(mean_abs, c, rmax)
        base = np.nanmin(prof)
        half = np.where(prof - base < 0.5 * (prof[0] - base))[0]
        radii.append(max(2.0, float(rb[half[0]]) if len(half) else rmax / 3))
    radii = np.array(radii)
    if single:
        radii = np.array([r_fit])                                  # HWHM of the fitted Gaussian
    print("  half-width radius nm:", (radii * px).round(2))

    # ---- per-frame extraction on the original frames (aligned position - shift)
    rng = np.random.default_rng(0)
    yy, xx = np.indices((H, W))
    nd = len(pk)
    I_def = np.full((nd, n, 2), np.nan); I_bg = np.full((nd, n, 2), np.nan)
    sig_dI = np.full((nd, n), np.nan)
    z = np.full((nd, n), np.nan); refine = np.full((nd, n), np.nan); pos = np.full((nd, n, 2), np.nan)
    for i in range(n):
        centres = pk - sh[i]
        mean_img = 0.5 * (d["cur"][i, 0] + d["cur"][i, 1])
        S = smooth_flat(d["cur"][i].mean(0), px)
        for k, (c, r) in enumerate(zip(centres, radii)):
            mi = min(r, 0.1 * H)                                  # large defect in a small field:
            if not (mi <= c[0] < H - mi and mi <= c[1] < W - mi):  # centre must stay inside
                continue                                          # drifted out of the frame
            # visibility: smoothed signal at the centre vs its own background ring,
            # in units of the spread of the smoothed map away from all defects
            far = np.ones((H, W), bool)
            for c2, r2 in zip(centres, radii):
                far &= np.hypot(yy - c2[0], xx - c2[1]) >= 2.5 * r2
            if far.mean() < 0.1:                                  # small field: whole frame
                far = np.ones((H, W), bool)
            ring = (np.hypot(yy - c[0], xx - c[1]) >= 1.5 * r) & (np.hypot(yy - c[0], xx - c[1]) < 2.5 * r)
            centre_val = ndi.map_coordinates(S, c.reshape(2, 1), order=1)[0]
            z[k, i] = (centre_val - np.median(S[ring])) / (robust_sigma(S[far]) + 1e-30)
            if abs(z[k, i]) >= Z_VIS:                             # local refinement
                win = np.hypot(yy - c[0], xx - c[1]) < max(r, 2)
                loc = np.argwhere(win)[np.argmax((np.sign(z[k, i]) * S)[win])]
                pos[k, i] = loc + sh[i]
                refine[k, i] = np.hypot(*(loc - c))
            others = [(c2, r2) for j, (c2, r2) in enumerate(zip(centres, radii)) if j != k]
            for s in (0, 1):
                I_def[k, i, s], I_bg[k, i, s] = disk_annulus(d["cur"][i, s], c, r, others, yy, xx)
            # spatial null: the same disk-minus-annulus statistic at random defect-free spots
            # of this frame's (trace+retrace)/2. Contains line noise, gain jumps and substrate
            # texture, which (trace-retrace)/2 misses (shared by both passes).
            m = min(int(2.5 * r) + 1, H // 4)
            rc = np.column_stack([rng.uniform(m, H - m, N_NULL), rng.uniform(m, W - m, N_NULL)])
            ok = np.ones(len(rc), bool)
            for c2, r2 in zip(centres, radii):
                ok &= np.hypot(rc[:, 0] - c2[0], rc[:, 1] - c2[1]) >= 2.5 * r + 1.5 * r2
            vals = [np.subtract(*disk_annulus(mean_img, c3, r, [], yy, xx)) for c3 in rc[ok][:N_NULL_USE]]
            if len(vals) >= 10:
                sig_dI[k, i] = np.nanstd(vals, ddof=1)
    hidden = np.abs(z) < Z_VIS
    untracked = refine > 0.5 * radii[:, None]
    out = dict(centres=pk, radii_px=radii, z=z, pos=pos, refine_px=refine, hidden=hidden,
               untracked=untracked, bias=bias, ds=d["ds"], px_nm=px, I_def=I_def, I_bg=I_bg,
               sig_dI=sig_dI, offsets_A=np.array(list(offsets.values())), score=score, win_bias=win_bias, single_feature_field=low_conf,
               blob_fits=blob_fits if blob_fits is not None else np.zeros((0, 6)))
    np.savez(os.path.join(HERE, "results", f"defects_{g}.npz"), **out)

    # ---- figure: detection
    fig, ax = plt.subplots(1, 3, figsize=(16, 5))
    im = ax[0].imshow(score, cmap="magma", vmin=0, vmax=max(2 * Z_DET, np.nanpercentile(score, 99.9)))
    plt.colorbar(im, ax=ax[0], fraction=0.046); ax[0].set_title("detection score: max over bias windows of mean |z|", fontsize=9)
    for c in rejected:
        ax[0].plot(c[1], c[0], "x", c="w", ms=8)
    best = int(np.nanargmax(np.nanmax(np.abs(z), 0))) if nd else 0
    sel = np.isclose(bias, bias[best])
    ax[1].imshow(np.nanmean(Zal[sel], 0), cmap="RdBu_r", vmin=-15, vmax=15)
    ax[1].set_title(f"aligned z-map at {bias[best]:+.1f} V", fontsize=9)
    for k, (c, r) in enumerate(zip(pk, radii)):
        for a in ax[:2]:
            a.add_patch(plt.Circle(c[::-1], r, fill=False, ec="c"))
            a.add_patch(plt.Circle(c[::-1], 2.5 * r, fill=False, ec="c", ls=":"))
            a.text(c[1] + 1.1 * r, c[0] - 1.1 * r, f"D{k}", color="c")
        ax[2].plot(bias, z[k], ".", label=f"D{k}")
    ax[2].axhspan(-Z_VIS, Z_VIS, color="gray", alpha=0.3, label="hidden band")
    ax[2].set_xlabel("sample bias [V]"); ax[2].set_ylabel("visibility z at defect centre")
    ax[2].set_yscale("symlog", linthresh=Z_VIS); ax[2].legend(fontsize=7)
    fig.suptitle(f"group {g} ({'+'.join('DS%d' % x for x in np.unique(d['ds']))}), "
                 f"{W * px:.0f} nm field, px {px:.3f} nm; x = rejected candidate")
    fig.tight_layout(); fig.savefig(os.path.join(HERE, "figs", f"detect_{g}.png"), dpi=90)
    if nd == 0:
        return

    # ---- figure: I-V per defect
    ub = np.unique(bias)
    fig, ax = plt.subplots(nd, 4, figsize=(21, 3.8 * nd), squeeze=False)
    summary, err_all = [], []
    for k in range(nd):
        for dsn, mk in zip(np.unique(d["ds"]), ("o", "s")):
            m = d["ds"] == dsn
            sweep = "down" if bias[m][0] > bias[m][-1] else "up"
            ax[k, 0].plot(bias[m], np.nanmean(I_def[k, m], 1) * 1e9, mk, ms=3, label=f"defect DS{dsn} ({sweep})")
            ax[k, 0].plot(bias[m], np.nanmean(I_bg[k, m], 1) * 1e9, mk, ms=3, mfc="none", label=f"background DS{dsn}")
            ax[k, 1].plot(bias[m], np.nanmean(I_def[k, m] - I_bg[k, m], 1) * 1e9, mk, ms=3, label=f"DS{dsn} ({sweep})")
        Id = np.array([np.nanmean(I_def[k, bias == b]) for b in ub]) * 1e9
        Ib = np.array([np.nanmean(I_bg[k, bias == b]) for b in ub]) * 1e9
        dI = Id - Ib
        # error of the mean contrast per bias. Trace and retrace share line noise, so one scan
        # (T+R averaged) is one sample; n ~ 4 scans per bias (2 repeats x 2 sweeps).
        # e_sc: standard error from the scatter between scans (includes tip changes and the
        #       sweep hysteresis); e_null: spatial null of one scan / sqrt(n). Take the larger.
        dI_scan = np.nanmean(I_def[k] - I_bg[k], 1)
        e_sc, e_null = np.full(len(ub), np.nan), np.full(len(ub), np.nan)
        for j, b in enumerate(ub):
            v = dI_scan[(bias == b) & np.isfinite(dI_scan)]
            if len(v) >= 2:
                e_sc[j] = np.std(v, ddof=1) / np.sqrt(len(v))
            sn = sig_dI[k, (bias == b) & np.isfinite(sig_dI[k])]
            if len(sn) and len(v):
                e_null[j] = np.sqrt(np.mean(sn ** 2)) / np.sqrt(len(v))
        e_sc *= 1e9; e_null *= 1e9
        err = np.fmax(e_sc, e_null)
        # relative contrast (I_def - I_bg)/|I_bg| per scan: tip-state changes scale the current
        # of defect and background alike and cancel here (scatter error drops 3-8x at +1..+2 V).
        # Undefined where the background current is near zero (|I_bg| < I_BG_MIN).
        Ib_scan = np.nanmean(I_bg[k], 1)
        rel_scan = np.where(np.abs(Ib_scan) > I_BG_MIN, dI_scan / np.abs(Ib_scan), np.nan)
        rel, e_rel = np.full(len(ub), np.nan), np.full(len(ub), np.nan)
        for j, b in enumerate(ub):
            v = rel_scan[(bias == b) & np.isfinite(rel_scan)]
            if len(v) >= 2:
                rel[j] = v.mean()
                sn = sig_dI[k, (bias == b) & np.isfinite(sig_dI[k])]
                e_null_rel = np.sqrt(np.mean(sn ** 2)) / abs(Ib[j] * 1e-9) / np.sqrt(len(v)) if len(sn) else 0
                e_rel[j] = max(np.std(v, ddof=1) / np.sqrt(len(v)), e_null_rel)
        # significance: relative test where defined, else the absolute one
        signif = np.where(np.isfinite(rel), np.abs(rel) >= 2 * e_rel, np.abs(dI) >= 2 * err)
        for dsn, mk in zip(np.unique(d["ds"]), ("o", "s")):
            m = d["ds"] == dsn
            ax[k, 3].plot(bias[m], 100 * rel_scan[m], mk, ms=3, alpha=0.6, label=f"DS{dsn}")
        ax[k, 3].errorbar(ub, 100 * rel, 100 * e_rel, fmt="-k", lw=1, label="mean ± err")
        ax[k, 3].plot(ub[~signif], 100 * np.nan_to_num(rel[~signif]), "x", color="r", label="< 2 err")
        ax[k, 3].axhline(0, color="gray", lw=0.5)
        ax[k, 3].set_ylim(-100, 60); ax[k, 3].set_ylabel("(I_def − I_bg)/|I_bg| [%]")
        ax[k, 3].set_title(f"relative contrast (cancels tip changes; blank: |I_bg| < {I_BG_MIN * 1e12:.0f} pA)", fontsize=9)
        err_all.append(dict(e_sc=e_sc, e_null=e_null))
        hid = np.array([np.nanmean(hidden[k, bias == b]) > 0.5 for b in ub])
        unt = np.array([np.nanmean(untracked[k, bias == b]) > 0.5 for b in ub])
        miss = np.array([np.isnan(z[k, bias == b]).all() for b in ub])
        ax[k, 1].errorbar(ub, dI, err, fmt="-k", lw=1, label="mean ± err")
        for a in ax[k, :2]:
            for b, h, u, mi in zip(ub, hid, unt, miss):
                if mi:
                    a.axvspan(b - 0.05, b + 0.05, color="k", alpha=0.25, lw=0)
                elif h:
                    a.axvspan(b - 0.05, b + 0.05, color="gray", alpha=0.25, lw=0)
                elif u:
                    a.axvspan(b - 0.05, b + 0.05, color="r", alpha=0.15, lw=0)
        ax[k, 0].set_yscale("symlog", linthresh=0.05); ax[k, 0].set_ylabel("I [nA]")
        ax[k, 0].set_title(f"D{k}: disk r = {radii[k] * px:.2f} nm, annulus 1.5-2.5 r", fontsize=9)
        ax[k, 1].set_yscale("symlog", linthresh=0.01); ax[k, 1].set_ylabel("I_def − I_bg [nA]")
        ax[k, 1].set_title("grey: hidden, red: position not confirmed, dark: outside frame", fontsize=9)
        good = np.isfinite(Id) & np.isfinite(Ib)
        dV = ub[1] - ub[0]
        if good.sum() > 6:
            gd = savgol_filter(np.interp(ub, ub[good], Id[good]), 5, 2, deriv=1, delta=dV)
            gb = savgol_filter(np.interp(ub, ub[good], Ib[good]), 5, 2, deriv=1, delta=dV)
            ax[k, 2].plot(ub, gd, "-o", ms=3, label="defect"); ax[k, 2].plot(ub, gb, "-s", ms=3, mfc="none", label="background")
            ax[k, 2].plot(ub, gd - gb, "-k", lw=1, label="difference")
        ax[k, 2].set_yscale("symlog", linthresh=0.05); ax[k, 2].set_ylabel("dI/dV [nA/V]")
        ax[k, 2].set_title("dI/dV (Savitzky-Golay, 5 points)", fontsize=9)
        for a in ax[k]:
            a.set_xlabel("sample bias [V]"); a.legend(fontsize=6)
        rnd = lambda m: [round(float(b), 1) for b in ub[m]]
        dsig = np.sqrt(2) * dr["sigma_gap"] * px if "sigma_gap" in dr else np.full(n, np.nan)
        summary.append(dict(defect=f"D{k}", drift_sigma_nm=dict(median=round(float(np.median(dsig)), 3),
                                                                max=round(float(np.max(dsig)), 3),
                                                                as_fraction_of_radius=round(float(np.max(dsig) / (radii[k] * px)), 3)), current_offset_pA={f"DS{a}": round(v * 1e12, 1) for a, v in offsets.items()}, detection="blob fit (single feature fills field)" if single else "score-map peak", centre_px=pk[k].tolist(), radius_nm=round(float(radii[k] * px), 2),
                            hidden_biases=rnd(hid & ~miss), untracked_biases=rnd(unt & ~hid & ~miss),
                            outside_frame_biases=rnd(miss),
                            contrast_below_2err_biases=rnd(~signif & ~miss),
                            relative_contrast_pct={f"{b:+.1f}": [round(100 * float(x), 1), round(100 * float(e), 1)]
                                                   for b, x, e in zip(ub, rel, e_rel) if np.isfinite(x)},
                            median_err_nA=dict(scan_scatter=round(float(np.nanmedian(e_sc)), 4),
                                               spatial_null=round(float(np.nanmedian(e_null)), 4)),
                            contrast_sign={f"{b:+.1f}": int(np.sign(x)) for b, x, h in zip(ub, dI, hid) if not h}))
    fig.tight_layout(); fig.savefig(os.path.join(HERE, "figs", f"iv_{g}.png"), dpi=90)
    with open(os.path.join(HERE, "results", f"defects_{g}.json"), "w") as f:
        json.dump(summary, f, indent=1)
    for s in summary:
        print(" ", {k: v for k, v in s.items() if k != "contrast_sign"})


if __name__ == "__main__":
    main(sys.argv[1])

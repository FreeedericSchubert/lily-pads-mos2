"""Step 1: drift correction as a small pose-graph least-squares problem.

Unknowns: p_i = (dy, dx) shift that puts frame i on the reference grid (ndi.shift(frame, p_i)).
Observations, each a linear equation with a weight:
  1. absolute: frame i vs a reference built from the best-aligned frames, on the
     sign-invariant defect feature |d/dx smoothed current| (defects flip contrast with bias);
  2. relative, defect feature: frame j vs frame i for |i-j| <= 2 (contrast changes slowly
     with bias, so neighbours match even when the reference does not);
  3. relative, atomic lattice (only if the lattice is resolved, group B): frame j vs i for
     |i-j| <= 3, peak searched within < half a lattice constant;
  4. smoothness prior on the second difference over time (weak; bridges frames with no
     usable contrast, e.g. around -1 V).
Every match is a cross-correlation peak searched only in a window around the current
estimate (drift is slow; the global maximum often sits on stripe artefacts), kept only
if its normalised cross-correlation (NCC) is high. Solve, drop >4 sigma outliers, redo.

Usage: python drift.py A|B [cut]  -> results/drift_{g}.npz, figs/drift_{g}.png
       ('cut': test variant, smoothness prior cut at pauses in the acquisition -> drift_{g}_cut.*)
"""
import os, sys
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import ndimage as ndi
from common import load_group, xgrad_feature, HERE

LATTICE_NM = 0.316          # MoS2 in-plane lattice constant
NCC_ABS, NCC_REL, NCC_LAT = 0.30, 0.30, 0.30
WIN_ABS_NM, WIN_REL_NM = 1.5, 0.4
SIG_ABS_NM, SIG_REL_NM, SIG_LAT_NM = 0.15, 0.10, 0.02   # assumed 1-sigma of one match
SIG_SMOOTH_NM_PER_MIN2 = 0.05                          # drift acceleration prior (start value)
CV_GRID = (0.003, 0.01, 0.03, 0.1, 0.3, 1.0, 3.0)          # candidates, chosen by cross-validation


# ---------- matching ----------
def xcorr(ref, mov):
    """c[s] = sum ref(x) mov(x - s); zero shift at the array centre."""
    c = np.fft.ifft2(np.fft.fft2(ref) * np.conj(np.fft.fft2(mov))).real / ref.size
    return np.fft.fftshift(c)


def windowed_peak(c, pred, win):
    n = c.shape[0]; ctr = n // 2
    yy, xx = np.mgrid[:n, :n] - ctr
    cm = np.where((yy - pred[0]) ** 2 + (xx - pred[1]) ** 2 <= max(win, 1.5) ** 2, c, -np.inf)
    iy, ix = np.unravel_index(np.argmax(cm), c.shape)
    sub = []
    for axis in (0, 1):                      # parabolic sub-pixel refinement
        lo = c[iy - 1, ix] if axis == 0 else c[iy, ix - 1]
        hi = c[(iy + 1) % n, ix] if axis == 0 else c[iy, (ix + 1) % n]
        den = lo - 2 * c[iy, ix] + hi
        sub.append(float(np.clip(0.5 * (lo - hi) / den, -1, 1)) if den < 0 else 0.0)
    return np.array([iy - ctr + sub[0], ix - ctr + sub[1]])


def ncc_overlap(ref, mov, shift):
    ms = ndi.shift(mov, shift, order=1, mode="constant", cval=np.nan)
    m = np.isfinite(ms)
    if m.sum() < 0.2 * m.size:
        return 0.0
    a, b = ref[m] - ref[m].mean(), ms[m] - ms[m].mean()
    return float((a * b).sum() / np.sqrt((a * a).sum() * (b * b).sum() + 1e-30))


def match(ref, mov, pred, win):
    sh = windowed_peak(xcorr(ref, mov), pred, win)
    return sh, ncc_overlap(ref, mov, sh)


def lattice_bandpass(im, px_nm):
    """Keep only the first-order MoS2 lattice ring, (10-10) planes at 0.274 nm."""
    f = im - np.median(im, axis=1, keepdims=True)
    n = f.shape[0]
    k = np.hypot(*np.meshgrid(np.fft.fftfreq(n), np.fft.fftfreq(n), indexing="ij")) / px_nm
    k0 = 2 / (np.sqrt(3) * LATTICE_NM)
    out = np.fft.ifft2(np.fft.fft2(f) * np.exp(-0.5 * ((k - k0) / (0.12 * k0)) ** 2)).real
    return (out - out.mean()) / out.std()


# ---------- solver ----------
BREAKS = set()   # frames k after which the smoothness prior is cut (between k and k+1); empty by default


def find_pauses(t):
    """Frames followed by a pause: time step > 3 x the median step (scanning stopped and restarted)."""
    dt = np.diff(t)
    return [int(k) for k in np.where(dt > 3 * np.median(dt))[0]]


def design(n, t, obs, s_smooth, ref_frame):
    """Weighted design matrix and right-hand side of the pose graph."""
    rows, rhs, w = [], [], []
    for i, j, dvec, sig in obs:
        r = np.zeros(n); r[j] = 1
        if i >= 0:
            r[i] = -1
        rows.append(r); rhs.append(dvec); w.append(1 / sig)
    for i in range(1, n - 1):                # second difference, time-aware
        if (i - 1) in BREAKS or i in BREAKS:  # prior cut across a pause (test mode 'cut')
            continue
        h1, h2 = t[i] - t[i - 1], t[i + 1] - t[i]
        r = np.zeros(n)
        r[i - 1], r[i], r[i + 1] = 2 / (h1 * (h1 + h2)), -2 / (h1 * h2), 2 / (h2 * (h1 + h2))
        rows.append(r); rhs.append(np.zeros(2)); w.append(1 / s_smooth)
    r = np.zeros(n); r[ref_frame] = 1        # gauge: weak pin, removed afterwards
    rows.append(r); rhs.append(np.zeros(2)); w.append(1e-3)
    A = np.array(rows) * np.array(w)[:, None]
    B = np.array(rhs) * np.array(w)[:, None]
    return A, B


def solve(n, t, obs, s_smooth, ref_frame):
    """obs: list of (i, j, d, sigma): p_j - p_i = d (i = -1 means absolute: p_j = d)."""
    A, B = design(n, t, obs, s_smooth, ref_frame)
    return np.linalg.lstsq(A, B, rcond=None)[0]


def posterior_sigma(n, t, obs, s_smooth, ref_frame):
    """1-sigma of p_i - p_ref per frame and axis, from the least-squares covariance
    (same design for both axes). Large where frames rest on the smoothness prior only."""
    A, _ = design(n, t, obs, s_smooth, ref_frame)
    C = np.linalg.inv(A.T @ A)
    r = ref_frame
    return np.sqrt(np.clip(np.diag(C) + C[r, r] - 2 * C[:, r], 0, None))


def cv_smoothness(n, t, obs, ref_frame, support, px, grid, gap):
    """Choose the prior by cross-validation: drop every match that touches a block of `gap`
    frames that do have matches, solve without them, and predict the dropped matches.
    Score: rms prediction error (nm); z: error / sqrt(predicted sigma^2 + match sigma^2)."""
    out = []
    starts = [s for s in range(1, n - gap) if (support[s:s + gap] > 0).all()
              and not (s <= ref_frame < s + gap)][:: max(1, gap // 2)]
    for sg in grid:
        s_smooth = sg / px
        e2, z2 = [], []
        for s0 in starts:
            blk = set(range(s0, s0 + gap))
            touch = [(x[0] in blk) or (x[1] in blk) for x in obs]
            o = [x for x, tt in zip(obs, touch) if not tt]
            p = solve(n, t, o, s_smooth, ref_frame)
            A, _ = design(n, t, o, s_smooth, ref_frame)
            C = np.linalg.inv(A.T @ A)
            for (i, j, dv, so), tt in zip(obs, touch):
                if not tt:
                    continue
                if i >= 0:
                    pred, var = p[j] - p[i], C[j, j] + C[i, i] - 2 * C[i, j]
                else:
                    pred, var = p[j], C[j, j]
                r = dv - pred
                e2.append((r ** 2).mean()); z2.append((r ** 2).mean() / (var + so ** 2))
        out.append((sg, np.sqrt(np.mean(e2)) * px, np.sqrt(np.mean(z2)), len(starts)))
    return out


def held_out_abs(n, t, obs, ref_frame, support, s_smooth, gap):
    """rms error (px, per axis; includes the noise of the match) of positions predicted across blocks of `gap`
    matched frames whose matches were all dropped; None if fewer than 2 blocks or 10 matches."""
    starts = [s for s in range(1, n - gap) if (support[s:s + gap] > 0).all()
              and not (s <= ref_frame < s + gap)][:: max(1, gap // 2)]
    e2 = []
    for s0 in starts:
        blk = set(range(s0, s0 + gap))
        touch = [(x[0] in blk) or (x[1] in blk) for x in obs]
        p = solve(n, t, [x for x, tt in zip(obs, touch) if not tt], s_smooth, ref_frame)
        e2 += [((dv - p[j]) ** 2).mean() for (i, j, dv, so), tt in zip(obs, touch) if tt and i < 0]
    if len(starts) < 2 or len(e2) < 10:
        return None
    return float(np.sqrt(max(np.mean(e2), 0.0)))


def gap_sigma(n, t, kept, ref_frame, support, px, s_nm, sigma):
    """Drift 1-sigma in stretches of frames without any match, measured instead of modelled.

    The posterior sigma assumes smooth drift and is calibrated on gaps of at most 20 frames. A
    random frame-to-frame part of the drift makes the error in a longer gap larger than that
    (shown with simulated series, synth.py). Here a block as long as each match-less stretch is
    cut out of frames that do have matches, and the positions of its frames are predicted and
    compared with their dropped absolute matches (relative matches between neighbours would not
    test the accumulated error). The rms difference is the error of a gap
    of that length. If no block of that length exists, the longest testable
    gap g is used and scaled by sqrt(L / g) (random walk). It is added in quadrature to the model
    sigma (which carries the error of the frames at the ends of the stretch) and returned (px, per axis), with one row (start, length, tested gap, rms error nm) per stretch."""
    out, info = sigma.copy(), []
    zero = np.r_[support == 0, False]
    i = 0
    while i < n:
        if not zero[i]:
            i += 1; continue
        j = i
        while zero[j]:
            j += 1
        L, g, cv = j - i, j - i, None
        while g >= 4:
            cv = held_out_abs(n, t, kept, ref_frame, support, s_nm / px, g)
            if cv is not None:
                break
            g -= 1
        if cv is not None:
            e = cv * np.sqrt(L / g)
            out[i:j] = np.sqrt(out[i:j] ** 2 + e ** 2)
            info.append((i, L, g, e * px))
        i = j
    return out, np.array(info).reshape(-1, 4)


def residuals(p, obs):
    return np.array([np.linalg.norm(d - (p[j] - (p[i] if i >= 0 else 0))) / s for i, j, d, s in obs])


def main(g, cut=False):
    """cut=True: test variant with the smoothness prior cut at every pause -> results/drift_{g}_cut.npz."""
    d = load_group(g)
    sfx = "_cut" if cut else ""
    BREAKS.clear()
    if cut:
        BREAKS.update(find_pauses(d["t_min"]))
        print("  smoothness prior cut after frames", sorted(BREAKS))
    n = len(d["bias"]); t = d["t_min"]; px = d["px_nm"]; fr = np.arange(n)
    F = np.array([xgrad_feature(c.mean(0), px) for c in d["cur"]])
    use_lat = px < LATTICE_NM / 4
    L = np.array([lattice_bandpass(c[0], px) for c in d["cur"]]) if use_lat else None
    contrast = np.array([np.percentile(f, 99.9) for f in F])
    ref_frame = int(np.argmax(contrast))
    s_smooth = SIG_SMOOTH_NM_PER_MIN2 / px

    p = np.zeros((n, 2)); ref = F[ref_frame]
    for it in range(3):
        obs, kind = [], []
        for j in range(n):                                   # 1. absolute
            sh, q = match(ref, F[j], p[j], WIN_ABS_NM / px)
            if q > NCC_ABS:
                obs.append((-1, j, sh, SIG_ABS_NM / px)); kind.append("abs")
        for lag in (1, 2):                                   # 2. relative, defect feature
            for i in range(n - lag):
                j = i + lag
                sh, q = match(F[i], F[j], p[j] - p[i], WIN_REL_NM / px)
                if q > NCC_REL:
                    obs.append((i, j, sh, SIG_REL_NM / px)); kind.append("rel")
        if use_lat:                                          # 3. relative, lattice
            for lag in (1, 2, 3):
                for i in range(n - lag):
                    j = i + lag
                    sh, q = match(L[i], L[j], p[j] - p[i], 0.45 * LATTICE_NM / px)
                    if q > NCC_LAT:
                        obs.append((i, j, sh, SIG_LAT_NM / px * np.sqrt(lag))); kind.append("lat")
        kind = np.array(kind)
        keep = np.ones(len(obs), bool)
        for _ in range(4):                                   # robust re-solve
            p = solve(n, t, [o for o, k in zip(obs, keep) if k], s_smooth, ref_frame)
            new = residuals(p, obs) < 4
            if (new == keep).all():
                break
            keep = new
        # rebuild the absolute reference from well-aligned, high-contrast frames
        sel = np.argsort(contrast)[::-1][: max(10, n // 4)]
        ref = np.mean([ndi.shift(F[i], p[i], order=1, mode="nearest") for i in sel], 0)
        ref = (ref - ref.mean()) / ref.std()
        print(f"{g} pass {it}: obs (kept) abs/rel/lat = "
              + " / ".join(f"{(kind == k).sum()}({(keep & (kind == k)).sum()})" for k in ("abs", "rel", "lat")))
    kept = [o for o, k in zip(obs, keep) if k]
    # choose the smoothness prior by cross-validation over gaps as long as the real ones
    support0 = np.zeros(n)
    for i, j, _, _ in kept:
        support0[j] += 1
        if i >= 0:
            support0[i] += 1
    gap = int(max(4, min(20, np.max(np.diff(np.r_[-1, np.where(support0 > 0)[0], n])) - 1)))
    cv = cv_smoothness(n, t, kept, ref_frame, support0, px, CV_GRID, gap)
    for sg, rms, zr, nb in cv:
        print(f"  CV prior {sg:.3f} nm/min^2: gap {gap} frames x {nb}, interpolation rms {rms:.3f} nm, rms z {zr:.2f}")
    best = min(cv, key=lambda x: x[1])
    s_smooth = best[0] / px
    p = solve(n, t, kept, s_smooth, ref_frame)
    sigma = posterior_sigma(n, t, kept, s_smooth, ref_frame)
    # calibrate the covariance to the cross-validated error (rms z at the chosen prior)
    sigma *= max(1.0, best[2])
    print(f"  chosen prior {best[0]:.3f} nm/min^2; drift 1-sigma: median {np.median(sigma) * px:.3f} nm, "
          f"max {sigma.max() * px:.3f} nm (frames without matches: median "
          f"{np.median(sigma[support0 == 0]) * px if (support0 == 0).any() else 0:.3f} nm)")
    sigma_gap, gaps = gap_sigma(n, t, kept, ref_frame, support0, px, best[0], sigma)
    for i0, L, g_, e_ in gaps:
        print(f"  match-less stretch from frame {int(i0)}, {int(L)} frames: held-out error at gap {int(g_)} -> {e_:.3f} nm "
              f"(model {np.median(sigma[int(i0):int(i0 + L)]) * px:.3f} nm)")
    p0 = p[ref_frame].copy()
    p -= p0

    support = np.zeros(n)                    # matches that pin each frame
    for (i, j, _, s), k in zip(obs, keep):
        if k:
            support[j] += 1
            if i >= 0:
                support[i] += 1
    os.makedirs(os.path.join(HERE, "results"), exist_ok=True)
    # relative matches that span a pause: the directly measured step there (rows: i, j, dy, dx in px)
    pauses = find_pauses(t)
    across = np.array([[i, j, dv[0], dv[1]] for (i, j, dv, s), k in zip(obs, keep)
                       if k and i >= 0 and any(i <= b < j for b in pauses)]).reshape(-1, 4)
    np.savez(os.path.join(HERE, "results", f"drift_{g}{sfx}.npz"), pauses=np.array(pauses), rel_across_pauses=across, shift=p, support=support, sigma=sigma, sigma_gap=sigma_gap, gaps=gaps, s_smooth_nm=best[0], cv=np.array(cv),
             ref_frame=ref_frame, bias=d["bias"], t_min=t, ref=ref, px_nm=px)

    fig, ax = plt.subplots(3, 1, figsize=(9, 7.5), sharex=True)
    ab = [(j, sh - p0) for (i, j, sh, s), k, kk in zip(obs, keep, kind) if k and kk == "abs"]
    for k, lab in enumerate(("dy (rows)", "dx (cols)")):
        if ab:
            ax[k].plot([a[0] for a in ab], [a[1][k] for a in ab], "o", ms=3, label="absolute defect matches")
        ax[k].plot(fr, p[:, k], "-", c="k", label="pose-graph solution")
        ax[k].fill_between(fr, p[:, k] - sigma[:, k] if sigma.ndim > 1 else p[:, k] - sigma,
                           p[:, k] + (sigma[:, k] if sigma.ndim > 1 else sigma), color="k", alpha=0.2,
                           label="±1σ (cross-validated)")
        ax[k].set_ylabel(lab + " [px]")
    ax[0].legend(fontsize=7)
    ax[2].bar(fr, support, color="gray"); ax[2].set_ylabel("# matches used")
    ax[2].set_xlabel("frame (acquisition order)")
    ax2 = ax[0].twiny(); ax2.set_xlim(ax[0].get_xlim())
    ax2.set_xticks(fr[::10]); ax2.set_xticklabels([f"{b:+.1f}" for b in d["bias"][::10]], fontsize=7)
    ax2.set_xlabel("bias [V]")
    fig.suptitle(f"group {g}: drift (px = {px:.3f} nm), range {np.ptp(p, 0).round(1)} px"
                 + (" — lattice + defects" if use_lat else " — defects"))
    fig.tight_layout(); fig.savefig(os.path.join(HERE, "figs", f"drift_{g}{sfx}.png"), dpi=90)
    r = residuals(p + p0, obs)
    for k in ("abs", "rel", "lat"):
        m = keep & (kind == k)
        if m.any():
            print(f"  {k}: rms residual {np.sqrt(np.mean(r[m] ** 2)):.2f} sigma")
    print(g, "drift range px", np.ptp(p, 0).round(1), "nm", (np.ptp(p, 0) * px).round(2),
          "| frames without any match:", int((support == 0).sum()))


if __name__ == "__main__":
    main(sys.argv[1], len(sys.argv) > 2 and sys.argv[2] == "cut")

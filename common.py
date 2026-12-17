"""Shared helpers for the 1.24 C-AFM pipeline."""
import os
from datetime import datetime
import numpy as np
from scipy import ndimage as ndi

HERE = os.path.dirname(os.path.abspath(__file__))

# DS1+DS2 image the same 86 nm area (sweep down, then up); DS3+DS4 the same 10 nm area.
GROUPS = {"A": (1, 2), "B": (3, 4), "S": (91, 92)}   # S: simulated series written by synth.py
DEFECT_SIGMA_NM = 0.8   # smoothing for detection; larger than the MoS2 lattice (0.32 nm)


def load_group(g):
    """Concatenate the datasets of one area in acquisition order."""
    zs = [np.load(os.path.join(HERE, "data", f"ds{d}.npz")) for d in GROUPS[g]]
    out = {k: np.concatenate([z[k] for z in zs]) for k in ("cur", "bias", "fname", "scan_down")}
    out["ds"] = np.concatenate([np.full(len(z["bias"]), d) for d, z in zip(GROUPS[g], zs)])
    out["px_nm"] = float(zs[0]["scan_size"]) * 1e9 / zs[0]["cur"].shape[-1]
    t = [datetime.strptime(x, "%Y-%m-%d %I:%M:%S %p") for x in np.concatenate([z["time"] for z in zs])]
    out["t_min"] = np.array([(x - t[0]).total_seconds() / 60 for x in t])   # scan start, minutes
    return out


def line_flatten(im):
    """Remove per-scan-line offsets (tip/feedback jumps) with the line median."""
    return im - np.median(im, axis=1, keepdims=True)


def robust_sigma(x):
    return 1.4826 * np.median(np.abs(x - np.median(x)))


def flatten_masked(im, px_nm, sigma_nm=DEFECT_SIGMA_NM, z_mask=2.5, n_iter=3):
    """Per-line offset removal that ignores features (AFM 'flatten with exclusion mask').

    A plain line median removes any feature wider than ~half a line. Here the median of
    each line is taken only over pixels outside a mask of strong smooth deviations; lines
    that are mostly masked get their offset interpolated from neighbouring lines.
    Returns (flattened image, mask).
    """
    sig = sigma_nm / px_nm
    # start: line offsets from the median step between neighbouring lines (keeps features
    # that change smoothly from line to line); the accumulated random walk is removed by a
    # low-order fit along y
    step = np.median(np.diff(im, axis=0), axis=1)
    off = np.concatenate([[0], np.cumsum(step)])
    yv = np.arange(len(off))
    off -= np.polyval(np.polyfit(yv, off, 2), yv)
    f = im - off[:, None]
    sm = ndi.gaussian_filter(f, sig)
    z = (sm - np.median(sm)) / (robust_sigma(sm) + 1e-30)
    mask = ndi.binary_dilation(np.abs(z) > z_mask, iterations=int(np.ceil(sig)))
    f0 = f
    for _ in range(n_iter):
        keep = (~mask).mean(1) > 0.25
        off = np.full(im.shape[0], np.nan)
        off[keep] = np.nanmedian(np.where(mask[keep], np.nan, im[keep]), axis=1)
        good = np.isfinite(off)
        off = np.interp(np.arange(len(off)), np.where(good)[0], off[good])
        f = im - off[:, None]
        sm = ndi.gaussian_filter(f, sig)
        z = (sm - np.median(sm)) / (robust_sigma(sm) + 1e-30)
        mask = ndi.binary_dilation(np.abs(z) > z_mask, iterations=int(np.ceil(sig)))
    return (f if n_iter else f0), mask


def anomaly(im, px_nm, sigma_nm=DEFECT_SIGMA_NM):
    """Signed, smoothed, line-flattened current in units of the frame's pixel noise."""
    # small fields of view: a defect spans most of each line, masked line medians are
    # ill-posed there, so keep only the step-median flattening
    n_iter = 0 if px_nm * im.shape[1] < 20 else 3
    f, _ = flatten_masked(im, px_nm, sigma_nm, n_iter=n_iter)
    noise = robust_sigma(np.diff(f, axis=1)) / np.sqrt(2)     # pixel noise, insensitive to features
    return ndi.gaussian_filter(f, sigma_nm / px_nm) / (noise + 1e-30)


def smooth_flat(im, px_nm, sigma_nm=DEFECT_SIGMA_NM):
    """Line-flattened (as in anomaly) and smoothed current, in A, not normalised."""
    n_iter = 0 if px_nm * im.shape[1] < 20 else 3
    f, _ = flatten_masked(im, px_nm, sigma_nm, n_iter=n_iter)
    return ndi.gaussian_filter(f, sigma_nm / px_nm)


def zmap(cur2, px_nm, sigma_nm=DEFECT_SIGMA_NM):
    """Signed defect map in units of the frame's own noise floor.

    Signal: smoothed, flattened (trace + retrace)/2. Noise: the same filter applied to
    (trace - retrace)/2, in which static features cancel but scan noise, line jumps and
    tip noise stay. No assumption about where defects are or at which bias they show.
    """
    sig = smooth_flat(cur2.mean(0), px_nm, sigma_nm)
    noi = smooth_flat(0.5 * (cur2[0] - cur2[1]), px_nm, sigma_nm)
    return (sig - np.median(sig)) / (robust_sigma(noi) + 1e-30)


def xgrad_feature(im, px_nm, sigma_nm=DEFECT_SIGMA_NM):
    """|d/dx| of the smoothed current, each line scaled by its own spread.

    Line offsets and line gains cancel; defect edges stay, whatever their sign.
    Used only for registration.
    """
    sm = ndi.gaussian_filter(im, sigma_nm / px_nm)
    gx = np.gradient(sm, axis=1)
    gx = gx / (1.4826 * np.median(np.abs(gx), axis=1, keepdims=True) + 1e-30)
    f = np.abs(gx)
    return (f - f.mean()) / (f.std() + 1e-12)

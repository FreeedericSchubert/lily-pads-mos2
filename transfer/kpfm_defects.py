"""Transfer test, part 2: defect detection, tracking and per-defect contrast curves on KPFM.

Same public data as kpfm_test.py (Zenodo 10.5281/zenodo.23608186, CC BY-NC 4.0, not
redistributed). Sample E shows round local spots (a few 100 nm) in the surface potential whose
contrast changes with gate bias; they are the 'defects' here.

Reused unchanged from track.py: sliding bias-window detection score (max over windows of mean
|z|), threshold at median + Z_DET robust sigma of the score map, saddle merge of shoulder peaks,
persistence (>= MIN_WINDOWS windows) and compactness (aspect <= MAX_ASPECT) tests, half-width
radius from the radial |z| profile, per-frame visibility z with the 'hidden' flag (|z| < 3),
local refinement with the 'untracked' flag (> half a radius off the drift prediction),
disk-vs-annulus contrast, error = max(scan-to-scan SEM, spatial null / sqrt(n)).
Reused from kpfm_test.py: loading by bias from the note field, registration on the height.

Changed for KPFM:
- one pass only (no trace/retrace), so the z-map noise is the robust spread of the frame's own
  band-passed map instead of (trace - retrace)/2;
- the potential has large region steps (WSe2 / graphene / gate area) that move with the gate:
  the frame is band-passed by subtracting a median filter (MED_NM, edge-preserving) before
  smoothing, and the annulus background is a median (robust when the annulus touches an edge);
- spatial-null spots are drawn away from region edges (they would inflate the null);
- contrast is dV = V_spot - V_bg in volts; a relative contrast has no meaning for a potential
  (its zero is arbitrary).
Independent check: the detection uses the potential only; the height bump at each spot is
measured afterwards from the height channel.

Usage (untrusted downloads -> python -I):
  python -I transfer/kpfm_defects.py "<Data>/AFM files with metadata for Fig3c/SampleE" transfer/out
"""
import sys, os, json
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import ndimage as ndi
from skimage.feature import peak_local_max

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.dirname(HERE))
from kpfm_test import register, flatten
from common import robust_sigma
from track import merge_same_blob, blob_aspect, radial_profile, Z_DET, MIN_WINDOWS, MAX_ASPECT, Z_VIS, WIN

# length scales in nm (set on sample E: 9 px, 0.8 px, 3 px at 46.9 nm); converted to px per data set
MED_NM = 420        # median-filter size for the band-pass (~4x the spot diameter)
SMOOTH_NM = 37      # Gaussian smoothing of the band-passed map (at least 0.8 px)
MIN_SEP_NM = 140
SC = dict(med=9, sm=0.8, sep=3)   # px values, overwritten in main()
N_NULL, N_NULL_USE = 400, 40
EDGE_Q = 80         # null spots only where the background gradient is below this percentile
EDGE_FRAC = 0.5     # flag 'on region edge' if more than this fraction of the annulus is edge pixels


def bandpass(p):
    return ndi.gaussian_filter(p - ndi.median_filter(p, SC["med"], mode="nearest"), SC["sm"])


def load_any(folder):
    """Asylum .ibw KPFM frames: bias from the note ('SurfaceVoltage'), NapPotentialRetrace and
    HeightRetrace. Files without these, or with another frame shape than most, are skipped.
    Non-square pixels: the finer axis is block-averaged to the coarser spacing."""
    import glob, re
    from igor2 import binarywave
    rec = []
    for f in sorted(glob.glob(os.path.join(folder, "*.ibw"))):
        w = binarywave.load(f)["wave"]
        note = dict(l.split(":", 1) for l in w["note"].decode("latin-1", "replace").replace("\r", "\n").split("\n") if ":" in l)
        lab = [x.decode() for x in w["labels"][2] if x]
        m = re.match(r"\s*([-+0-9.eE]+)", note.get("SurfaceVoltage", ""))
        if not m or "NapPotentialRetrace" not in lab or "HeightRetrace" not in lab:
            print("  skip", os.path.basename(f)); continue
        a = w["wData"]
        rec.append(dict(num=int(re.findall(r"(\d+)\.ibw$", f)[0]), bias=float(m.group(1)),
                        pot=a[:, :, lab.index("NapPotentialRetrace")].T.astype(float),
                        hgt=a[:, :, lab.index("HeightRetrace")].T.astype(float),
                        fast=float(note["FastScanSize"]), slow=float(note["SlowScanSize"])))
    shapes = [r["pot"].shape for r in rec]
    main_shape = max(set(shapes), key=shapes.count)
    rec = [r for r in rec if r["pot"].shape == main_shape and r["fast"] == rec[0]["fast"]]
    ny, nx = main_shape
    pxx, pxy = rec[0]["fast"] / nx * 1e9, rec[0]["slow"] / ny * 1e9
    fx, fy = max(1, int(round(pxy / pxx))), max(1, int(round(pxx / pxy)))
    for r in rec:
        for key in ("pot", "hgt"):
            im = r[key]
            im = im[:, :im.shape[1] // fx * fx].reshape(im.shape[0], -1, fx).mean(2) if fx > 1 else im
            im = im[:im.shape[0] // fy * fy].reshape(-1, fy, im.shape[1]).mean(1) if fy > 1 else im
            r[key] = im
    return rec, max(pxx, pxy)


def zmap(p):
    s = bandpass(p)
    return (s - np.median(s)) / (robust_sigma(s) + 1e-30)


def disk_annulus(img, c, r, others, yy=None, xx=None):
    """Mean in the disk r, median in the annulus 1.5r..2.5r (minus pixels near other spots).
    Works on a local crop (identical result to the full-frame masks, much faster on big frames)."""
    ny, nx = img.shape
    h = int(np.ceil(2.5 * r)) + 2
    y0, y1 = max(0, int(c[0]) - h), min(ny, int(c[0]) + h + 1)
    x0, x1 = max(0, int(c[1]) - h), min(nx, int(c[1]) + h + 1)
    sub = img[y0:y1, x0:x1]
    ly, lx = np.mgrid[y0:y1, x0:x1]
    rr = np.hypot(ly - c[0], lx - c[1])
    dm = rr < r
    bm = (rr >= 1.5 * r) & (rr < 2.5 * r)
    for c2, r2 in others:
        if abs(c2[0] - c[0]) < h + 1.5 * r2 + 1 and abs(c2[1] - c[1]) < h + 1.5 * r2 + 1:
            bm &= np.hypot(ly - c2[0], lx - c2[1]) >= 1.5 * r2
    bm &= np.isfinite(sub)
    if dm.sum() < 3 or bm.sum() < 8:
        return np.nan, np.nan
    return np.nanmean(sub[dm]), np.median(sub[bm])


def register_potential(P):
    """No height channel: register on the gradient magnitude of the smoothed potential (region
    edges stay where they are when the bias changes their contrast). Same two-pass scheme as
    kpfm_test.register."""
    from skimage.registration import phase_cross_correlation
    G = []
    for p in P:
        g = np.hypot(*np.gradient(ndi.gaussian_filter(p, 1.5)))
        G.append((g - g.mean()) / (g.std() + 1e-30))
    G = np.array(G); ref = G[len(G) // 2]; sh = np.zeros((len(G), 2))
    for _ in range(2):
        for i, g in enumerate(G):
            sh[i] = phase_cross_correlation(ref, g, upsample_factor=20, normalization=None)[0]
        ref = np.median([ndi.shift(g, s_, order=1, mode="nearest") for g, s_ in zip(G, sh)], 0)
    return sh - np.median(sh, 0)


def main(folder, outdir, tag="E"):
    rec, px = load_any(folder)
    analyse(rec, px, outdir, tag)


def analyse(rec, px, outdir, tag, source="doi:10.5281/zenodo.23608186", xlabel="gate bias [V]"):
    """rec: list of dict(bias, num, pot[, hgt]) with equal frame shapes; 'bias' is the series axis
    (gate or sample bias, or time / frame number for a light-dark series)."""
    bias = np.array([r["bias"] for r in rec]); num = np.array([r["num"] for r in rec])
    has_h = all(r.get("hgt") is not None for r in rec)
    H = np.array([r["hgt"] for r in rec]) if has_h else None
    P = np.array([r["pot"] for r in rec])
    n, ny, nx = P.shape
    SC.update(med=int(2 * round(MED_NM / px / 2) + 1), sm=max(0.8, SMOOTH_NM / px), sep=max(2, int(round(MIN_SEP_NM / px))))
    sh = register(H)[0] if has_h else register_potential(P)
    bad = np.abs(sh).max(1) > 0.2 * min(ny, nx)                 # failed registration: drop the frame
    if bad.any():
        print(f"  dropped {bad.sum()} frame(s) with registration shift > 20 % of the frame: {num[bad].tolist()} {np.round(sh[bad]).tolist()}")
        keep = ~bad
        bias, num, P, sh = bias[keep], num[keep], P[keep], sh[keep]
        H = H[keep] if has_h else None
        n = len(P)
    print(f"sample {tag}: {n} frames {ny}x{nx}, px {px:.1f} nm, gate {bias.min():+.2f}..{bias.max():+.2f} V; scales px {SC}")

    Z = np.array([zmap(p) for p in P])
    Zal = np.array([ndi.shift(z, s, order=1, mode="constant", cval=np.nan) for z, s in zip(Z, sh)])
    cover = np.isfinite(Zal).mean(0) > 0.9

    # ---- detection (track.py logic)
    absZ = np.abs(Zal)
    order = np.argsort(bias, kind="stable")
    starts = list(range(0, n - WIN + 1, 2))
    win_means = np.array([np.nanmean(absZ[order[k:k + WIN]], 0) for k in starts])
    win_bias = np.array([bias[order[k:k + WIN]].mean() for k in starts])
    score = np.nanmax(win_means, 0); score[~cover] = np.nan
    med, rs = np.nanmedian(score), robust_sigma(score[np.isfinite(score)])
    thr = med + Z_DET * rs
    cand = peak_local_max(np.nan_to_num(score, nan=0), min_distance=SC["sep"], threshold_abs=thr, exclude_border=2)
    n_raw = len(cand)
    cand = merge_same_blob(score, cand)
    pk, rejected, cinfo = [], [], []
    for c in cand:
        nwin = int((win_means[:, c[0], c[1]] > thr).sum())
        asp = blob_aspect(score, c, 0.5 * score[tuple(c)])
        ok = nwin >= MIN_WINDOWS and asp <= MAX_ASPECT
        (pk if ok else rejected).append(c)
        cinfo.append(dict(yx=[int(c[0]), int(c[1])], score=round(float(score[tuple(c)]), 1), windows=nwin,
                          aspect=round(asp, 2), kept=bool(ok)))
    pk = np.array(pk, int).reshape(-1, 2); nd = len(pk)
    print(f"  threshold {thr:.2f} (median {med:.2f} + {Z_DET} x {rs:.2f}); {n_raw} peaks, {len(cand)} after merge, "
          f"{nd} defects, {len(rejected)} rejected (persistence/aspect)")

    # ---- radius: half-width of the mean |z| excess
    mean_abs = np.nanmean(absZ, 0)
    radii = []
    for c in pk:
        rb, prof = radial_profile(mean_abs, c, max(6, int(300 / px)))
        base = np.nanmin(prof)
        half = np.where(prof - base < 0.5 * (prof[0] - base))[0]
        radii.append(max(1.5, float(rb[half[0]]) if len(half) else 2.0))
    radii = np.array(radii)

    # ---- per frame: visibility, refinement, contrast, spatial null
    rng = np.random.default_rng(0)
    yy, xx = np.indices((ny, nx))
    V_def = np.full((nd, n), np.nan); V_bg = np.full((nd, n), np.nan); sig_null = np.full((nd, n), np.nan)
    z = np.full((nd, n), np.nan); refine = np.full((nd, n), np.nan); outside = np.zeros((nd, n), bool)
    edge_frac = np.full((nd, n), np.nan)
    for i in range(n):
        centres = pk - sh[i]
        S = bandpass(P[i])
        B = ndi.median_filter(P[i], SC["med"], mode="nearest")
        gB = np.hypot(*np.gradient(ndi.gaussian_filter(B, 1.0)))
        flat_ok = gB < np.percentile(gB, EDGE_Q)
        sS = robust_sigma(S)
        for k, (c, r) in enumerate(zip(centres, radii)):
            if not (r <= c[0] < ny - r and r <= c[1] < nx - r):
                outside[k, i] = True; continue
            h = int(np.ceil(2.5 * r)) + 2                   # local crop: same result as full-frame masks
            y0, y1 = max(0, int(c[0]) - h), min(ny, int(c[0]) + h + 1)
            x0, x1 = max(0, int(c[1]) - h), min(nx, int(c[1]) + h + 1)
            ly, lx = yy[y0:y1, x0:x1], xx[y0:y1, x0:x1]; Sl = S[y0:y1, x0:x1]
            rr = np.hypot(ly - c[0], lx - c[1])
            ring = (rr >= 1.5 * r) & (rr < 2.5 * r)
            edge_frac[k, i] = 1 - flat_ok[y0:y1, x0:x1][ring].mean()
            cv = ndi.map_coordinates(S, c.reshape(2, 1), order=1)[0]
            z[k, i] = (cv - np.median(Sl[ring])) / (sS + 1e-30)
            if abs(z[k, i]) >= Z_VIS:                        # sub-pixel refinement: weighted centroid
                win = rr < max(r, 2.0)
                w = np.clip(np.sign(z[k, i]) * (Sl - np.median(Sl[ring])), 0, None) * win
                if w.sum() > 0:
                    loc = np.array([(w * ly).sum(), (w * lx).sum()]) / w.sum()
                    refine[k, i] = np.hypot(*(loc - c))
            others = [(c2, r2) for j, (c2, r2) in enumerate(zip(centres, radii)) if j != k]
            V_def[k, i], V_bg[k, i] = disk_annulus(P[i], c, r, others, yy, xx)
            m = int(2.5 * r) + 1
            rc = np.column_stack([rng.uniform(m, ny - m, N_NULL), rng.uniform(m, nx - m, N_NULL)])
            ok = flat_ok[rc[:, 0].astype(int), rc[:, 1].astype(int)]
            for c2, r2 in zip(centres, radii):
                ok &= np.hypot(rc[:, 0] - c2[0], rc[:, 1] - c2[1]) >= 2.5 * r + 1.5 * r2
            vals = [np.subtract(*disk_annulus(P[i], c3, r, [], yy, xx)) for c3 in rc[ok][:N_NULL_USE]]
            if len(vals) >= 10:
                sig_null[k, i] = np.nanstd(vals, ddof=1)
    hidden = np.abs(z) < Z_VIS
    untracked = refine > 0.5 * radii[:, None]
    dV = V_def - V_bg

    # ---- height bump at each spot (independent of the detection)
    if has_h:
        Fh = np.array([ndi.shift(flatten(h), s, order=1, mode="nearest") for h, s in zip(H, sh)])
        hmed = np.median(Fh, 0)
        hraw = np.array([ndi.shift(h - np.median(h), s, order=1, mode="nearest") for h, s in zip(H, sh)])
        hmed_nm = np.median(np.array([f - ndi.median_filter(f, SC["med"], mode="nearest") for f in hraw]), 0) * 1e9
        h_null = float(robust_sigma(hmed_nm[cover & np.isfinite(hmed_nm)]))   # spread of the same height statistic anywhere
        print(f"  height band-pass spread over the field (robust sigma): {h_null:.2f} nm")
    else:
        hmed = np.nanmedian(np.array([ndi.shift(p, s, order=1, mode="nearest") for p, s in zip(P, sh)]), 0)
        hmed_nm = np.full((ny, nx), np.nan); h_null = float("nan")

    # ---- per-bias aggregation, as track.py
    ub = np.unique(bias)
    defects = []
    for k in range(nd):
        rows = []
        for b in ub:
            m = (bias == b) & ~outside[k]
            v = dV[k, m & np.isfinite(dV[k])]
            if not len(v):
                rows.append(dict(bias=float(b), state="outside frame")); continue
            e_sc = np.std(v, ddof=1) / np.sqrt(len(v)) if len(v) >= 2 else 0.0
            e_null = np.sqrt(np.nanmean(sig_null[k, m] ** 2)) / np.sqrt(len(v))
            err = max(e_sc, e_null)
            hid = bool(np.all(hidden[k, m])); unt = bool(np.any(untracked[k, m]))
            st = "hidden" if hid else "untracked" if unt else "below 2 err" if abs(v.mean()) < 2 * err else "resolved"
            rows.append(dict(bias=float(b), n=int(len(v)), V_def=float(np.nanmean(V_def[k, m])), V_bg=float(np.nanmean(V_bg[k, m])),
                             dV=float(v.mean()), err=float(err), z=float(np.nanmean(z[k, m])), state=st))
        good = np.array([r.get("state") == "resolved" for r in rows])
        bb = np.array([r["bias"] for r in rows]); dd = np.array([r.get("dV", np.nan) for r in rows])
        ee = np.array([r.get("err", np.nan) for r in rows])
        fin = np.isfinite(dd)
        p, cov = np.polyfit(bb[fin], dd[fin], 1, w=1 / ee[fin], cov=True) if fin.sum() > 3 else (np.full(2, np.nan), np.full((2, 2), np.nan))       # scaled by the scatter (session offsets)
        Vb = np.array([r.get("V_bg", np.nan) for r in rows]); Vd = np.array([r.get("V_def", np.nan) for r in rows])
        sl_bg = float(np.polyfit(bb[fin], Vb[fin], 1)[0]) if fin.sum() > 1 else np.nan
        sl_def = float(np.polyfit(bb[fin], Vd[fin], 1)[0]) if fin.sum() > 1 else np.nan
        c = pk[k]
        ef = float(np.nanmedian(edge_frac[k]))
        defects.append(dict(id=f"{tag}-D{k}", yx_px=[int(c[0]), int(c[1])], radius_nm=round(float(radii[k] * px), 0),
                            annulus_edge_frac=round(ef, 2), on_region_edge=bool(ef > EDGE_FRAC),
                            refine_px_median=round(float(np.nanmedian(refine[k])), 2), refine_px_max=round(float(np.nanmax(refine[k])), 2),
                            score=round(float(score[tuple(c)]), 1), height_bump_nm=None if not has_h else round(float(hmed_nm[c[0], c[1]]), 2),
                            resolved=int(good.sum()), n_bias=len(ub),
                            hidden=int(sum(r.get("state") == "hidden" for r in rows)),
                            untracked=int(sum(r.get("state") == "untracked" for r in rows)),
                            outside=int(sum(r.get("state") == "outside frame" for r in rows)),
                            slope_dV_dVg=round(float(p[0]), 4), slope_err=round(float(np.sqrt(cov[0, 0])), 4),
                            slope_spot=round(sl_def, 3), slope_background=round(sl_bg, 3),
                            dV_at_min_gate=round(float(dd[fin][0]), 3), dV_at_max_gate=round(float(dd[fin][-1]), 3),
                            rows=rows))
        print(f"  {tag}-D{k} at {tuple(int(x) for x in c)} r {radii[k] * px:.0f} nm, score {score[tuple(c)]:.1f}, height bump {hmed_nm[c[0], c[1]]:+.1f} nm; "
              f"dV {dd[fin][0]:+.3f} V @ {bb[fin][0]:+.2f} -> {dd[fin][-1]:+.3f} V @ {bb[fin][-1]:+.2f}; "
              f"slope {p[0]:+.3f}+-{np.sqrt(cov[0, 0]):.3f}; resolved {good.sum()}/{len(ub)}, "
              f"hidden {defects[-1]['hidden']}, untracked {defects[-1]['untracked']}, outside {defects[-1]['outside']}; "
              f"edge frac {ef:.2f}{' EDGE' if ef > EDGE_FRAC else ''}; refine med/max {np.nanmedian(refine[k]):.2f}/{np.nanmax(refine[k]):.2f} px")

    # ---- figures
    os.makedirs(outdir, exist_ok=True)
    ext = [0, nx * px / 1e3, ny * px / 1e3, 0]
    fig, ax = plt.subplots(2, 2, figsize=(15, 8.5))
    im = ax[0, 0].imshow(score, cmap="magma", extent=ext, vmin=0, vmax=np.nanpercentile(score, 99.8))
    plt.colorbar(im, ax=ax[0, 0], fraction=0.03); ax[0, 0].set_title("detection score (max over gate windows of mean |z|); x = rejected, yellow = on region edge", fontsize=9)
    hi = np.argmax(bias)
    Pal = ndi.shift(P[hi], sh[hi], order=1, mode="nearest")
    ax[0, 1].imshow(Pal, cmap="gray", extent=ext); ax[0, 1].set_title(f"surface potential at {xlabel.split(' [')[0]} {bias[hi]:+.2f} (aligned)", fontsize=9)
    ax[1, 0].imshow(hmed, cmap="gray", extent=ext)
    ax[1, 0].set_title("height, aligned median (not used for detection)" if has_h else "potential, aligned median (no height channel)", fontsize=9)
    to_um = lambda c: (c[1] * px / 1e3, c[0] * px / 1e3)
    for a in (ax[0, 0], ax[0, 1], ax[1, 0]):
        for c in rejected:
            a.plot(*to_um(c), "x", c="w", ms=6)
        for k, (c, r) in enumerate(zip(pk, radii)):
            a.add_patch(plt.Circle(to_um(c), r * px / 1e3, fill=False, ec="y" if defects[k]["on_region_edge"] else "c", lw=1))
            a.text(*np.add(to_um(c), (0.12, -0.08)), str(k), color="c", fontsize=7)
        a.set_xlabel("µm")
    cm = plt.get_cmap("tab10")
    for k, dfc in enumerate(defects):
        r = [x for x in dfc["rows"] if "dV" in x]
        b = np.array([x["bias"] for x in r]); y = np.array([x["dV"] for x in r]); e = np.array([x["err"] for x in r])
        res = np.array([x["state"] == "resolved" for x in r])
        if dfc["on_region_edge"]:
            continue                                             # contrast mixes two regions
        ax[1, 1].errorbar(b, y, e, fmt="-", color=cm(k % 10), lw=0.8, alpha=0.6)
        ax[1, 1].plot(b[res], y[res], "o", ms=4, color=cm(k % 10), label=dfc["id"])
        ax[1, 1].plot(b[~res], y[~res], "o", ms=4, mfc="none", color=cm(k % 10))
    ax[1, 1].axhline(0, c="k", lw=0.5)
    ax[1, 1].set_xlabel(xlabel); ax[1, 1].set_ylabel("dV = V_spot - V_background [V]")
    ax[1, 1].set_title("per-spot contrast, spots off region edges (filled = resolved; open = hidden / untracked / < 2 err)", fontsize=9)
    ax[1, 1].legend(fontsize=6, ncol=2)
    fig.suptitle(f"KPFM defect pipeline, {tag} ({source}): {nd} spots, px {px:.0f} nm", fontsize=10)
    fig.tight_layout(); fig.savefig(os.path.join(outdir, f"kpfm_defects_{tag}.png"), dpi=90)

    out = dict(source=f"{source}, {tag}", axis=xlabel, registered_on="height" if has_h else "potential gradient", n_frames=n, shape=[ny, nx], pixel_nm=round(px, 1),
               params=dict(MED_NM=MED_NM, SMOOTH_NM=SMOOTH_NM, MIN_SEP_NM=MIN_SEP_NM, px_scales=dict(SC), Z_DET=Z_DET, MIN_WINDOWS=MIN_WINDOWS, MAX_ASPECT=MAX_ASPECT,
                           Z_VIS=Z_VIS, WIN=WIN, EDGE_Q=EDGE_Q, EDGE_FRAC=EDGE_FRAC),
               threshold=round(float(thr), 2), height_null_sigma_nm=None if not has_h else round(h_null, 2), n_peaks=n_raw, n_after_merge=len(cand), candidates=cinfo, defects=defects)
    with open(os.path.join(outdir, f"kpfm_defects_{tag}.json"), "w") as f:
        json.dump(out, f, indent=1)
    np.savez(os.path.join(outdir, f"kpfm_defects_{tag}.npz"), bias=bias, num=num, centres=pk, radii_px=radii, z=z, refine_px=refine,
             hidden=hidden, untracked=untracked, outside=outside, V_def=V_def, V_bg=V_bg, sig_null=sig_null, score=score, shift=sh)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], *(sys.argv[3:4] or ["E"]))

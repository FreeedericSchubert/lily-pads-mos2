"""Step 4: spectroscopy from the tracked I-V curves and from the aligned image stack.

Per defect (from results/defects_{g}.npz):
  a) dI/dV of defect and local background with bootstrap errors (resampling the ~4 scans
     per bias; one scan = trace+retrace averaged = one sample).
  b) normalised conductance NDC = (dI/dV)/(I/V) = dln|I|/dln|V|.
  c) the tip-independent comparison: per scan the ratio rho = I_def/I_bg cancels the
     tip-state gain (it multiplies both). Then
        NDC_def - NDC_bg = V * dln(rho)/dV,
     and the local shift of the I-V curve along the bias axis
        dV_shift = -ln(rho) / (dln|I_bg|/dV)      (I_def(V + dV_shift) = I_bg(V)).
  d) candidate bias ranges for defect-related states: defect current above background
     (rho > 1) at >= 2 sigma on >= 2 neighbouring biases.

Per pixel (from the raw frames + drift):
  e) aligned z-cube (41 biases x H x W, mean of the scans of each bias) -> PCA -> k-means.
     No defect positions enter; the classes are compared with the detected disks afterwards.
  f) map of the forward onset bias: bias at which the aligned, smoothed current crosses I_ON.

Usage: python spectro.py A|B [far]   ('far': far-field background, group A only) -> results/spectro_{g}.json/.npz, figs/spectro_{g}.png, figs/pixelmap_{g}.png
"""
import os, sys, json, warnings
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import ndimage as ndi
from scipy.signal import savgol_filter
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from track import disk_annulus
from common import load_group, zmap, HERE, DEFECT_SIGMA_NM

N_BOOT = 2000
I_MIN = 5e-12      # A; ratios only where |I_def| and |I_bg| exceed this (as in track.py)
I_ON = 100e-12     # A; current level that defines the forward onset bias in the pixel map
SG = dict(window_length=5, polyorder=2)
K_RANGE = (2, 3, 4, 5)
FAR_R = 6.0        # far field: at least this many defect radii from every defect
BANDS = {"-2.0…-1.8 V": (-2.0, -1.8), "-0.5…-0.3 V": (-0.5, -0.3), "+1.0…+2.0 V": (1.0, 2.0)}


def sg_deriv(y, dV):
    """Savitzky-Golay first derivative; NaN gaps are bridged, then masked again."""
    ok = np.isfinite(y)
    if ok.sum() < 6:
        return np.full_like(y, np.nan)
    x = np.arange(len(y))
    d = savgol_filter(np.interp(x, x[ok], y[ok]), deriv=1, delta=dV, **SG)
    # a derivative is trusted only where the 3 central points of its window are data
    good = ok & np.roll(ok, 1) & np.roll(ok, -1)
    good[[0, -1]] = ok[[0, -1]]
    return np.where(good, d, np.nan)


def runs(ub, mask, min_len=2):
    """Bias ranges where mask holds on >= min_len neighbouring biases."""
    out, j = [], 0
    while j < len(ub):
        if mask[j]:
            k = j
            while k + 1 < len(ub) and mask[k + 1]:
                k += 1
            if k - j + 1 >= min_len:
                out.append([round(float(ub[j]), 1), round(float(ub[k]), 1)])
            j = k + 1
        else:
            j += 1
    return out


def far_field_currents(g, z):
    """Background for each defect and frame from the undisturbed surface instead of the annulus.

    The annulus (1.5-2.5 r) lies inside the defect's halo. Here: pixels >= FAR_R radii from
    every defect, restricted to the scan lines that cross the defect disk (|y - cy| < r), so
    line offsets and line gain jumps still cancel as they do for the annulus.
    Returns I_far (n_defects, n_frames, 2) in A, offset-corrected.
    """
    d = load_group(g)
    for j, dsn in enumerate(np.unique(d["ds"])):
        d["cur"][d["ds"] == dsn] -= z["offsets_A"][j]
    sh = np.load(os.path.join(HERE, "results", f"drift_{g}.npz"))["shift"]
    n, _, H, W = d["cur"].shape
    yy, xx = np.indices((H, W))
    out = np.full((len(z["centres"]), n, 2), np.nan)
    for i in range(n):
        cen = z["centres"] - sh[i]
        far = np.ones((H, W), bool)
        for c2, r2 in zip(cen, z["radii_px"]):
            far &= np.hypot(yy - c2[0], xx - c2[1]) >= FAR_R * r2
        for k, (c, r) in enumerate(zip(cen, z["radii_px"])):
            m = far & (np.abs(yy - c[0]) < r)
            if m.sum() >= 50:
                out[k, i] = d["cur"][i][:, m].mean(1)
    return out


N_TEX = 80         # defect-free positions for the texture null


def texture_null(g, z, radii_px=None, seed=1):
    """Static part of the error of ln rho that the bootstrap over scans cannot see.

    The same disk and annulus are placed at N_TEX positions far from every defect (>= FAR_R
    radii) and ln(I_disk / I_annulus) is formed per scan and averaged per bias, exactly as for
    a defect. Its spread over the positions holds scan noise and the static sample texture; the
    scan-noise part (scatter between the scans of one bias) is subtracted, the rest is returned:
    (bias, sigma_tex[len(radii), n_bias], n_positions). NaN where it cannot be measured."""
    d = load_group(g)
    for j, dsn in enumerate(np.unique(d["ds"])):
        d["cur"][d["ds"] == dsn] -= z["offsets_A"][j]
    sh = np.load(os.path.join(HERE, "results", f"drift_{g}.npz"))["shift"]
    bias = np.round(d["bias"], 1); ub = np.unique(bias)
    H, W = d["cur"].shape[-2:]
    yy, xx = np.indices((H, W))
    radii = np.asarray(z["radii_px"] if radii_px is None else radii_px, float)
    rng = np.random.default_rng(seed)
    mean_img = d["cur"].mean(1)
    out = np.full((len(radii), len(ub)), np.nan); npos = 0
    for k, r in enumerate(radii):
        m = 2.5 * r + np.abs(sh).max() + 1
        if 2 * m >= min(H, W):
            continue
        rc = np.column_stack([rng.uniform(m, H - m, 40 * N_TEX), rng.uniform(m, W - m, 40 * N_TEX)])
        ok = np.ones(len(rc), bool)
        for c2, r2 in zip(z["centres"], z["radii_px"]):
            ok &= np.hypot(rc[:, 0] - c2[0], rc[:, 1] - c2[1]) >= FAR_R * r2 + 2.5 * r
        rc = rc[ok][:N_TEX]
        if len(rc) < 20:
            continue
        npos = len(rc)
        lr = np.full((len(rc), len(bias)), np.nan)
        for i in range(len(bias)):
            for q, c in enumerate(rc - sh[i]):
                a, b = disk_annulus(mean_img[i], c, r, [], yy, xx)
                if abs(a) > I_MIN and abs(b) > I_MIN and a * b > 0:
                    lr[q, i] = np.log(a / b)
        for j, b in enumerate(ub):
            x = lr[:, bias == b]
            if x.shape[1] < 2 or np.isfinite(x).all(1).sum() < 20:
                continue
            x = x[np.isfinite(x).all(1)]
            tot = np.var(x.mean(1), ddof=1)                      # over positions: texture + scan noise
            scan = np.mean(np.var(x, axis=1, ddof=1)) / x.shape[1]  # scan noise of a mean
            out[k, j] = np.sqrt(max(tot - scan, 0.0))
    return ub, out, npos


def defect_spectra(z, k, rng, I_bg=None):
    bias = np.round(z["bias"], 1)
    ub = np.unique(bias)
    dV = ub[1] - ub[0]
    Id = np.nanmean(z["I_def"][k], 1)          # per scan, trace+retrace averaged [A]
    Ib = np.nanmean((z["I_bg"] if I_bg is None else I_bg)[k], 1)
    idx = [np.where((bias == b) & np.isfinite(Id) & np.isfinite(Ib))[0] for b in ub]

    def curves(pick):
        """All derived curves from one choice of scans per bias."""
        d = np.array([Id[i].mean() if len(i) else np.nan for i in pick])
        b = np.array([Ib[i].mean() if len(i) else np.nan for i in pick])
        with np.errstate(divide="ignore", invalid="ignore"):
            # ln rho per scan, then averaged: tip gain cancels scan by scan
            lr = np.array([np.mean(np.log(Id[i] / Ib[i])) if len(i) and
                           (np.abs(Id[i]) > I_MIN).all() and (np.abs(Ib[i]) > I_MIN).all() and
                           (Id[i] * Ib[i] > 0).all() else np.nan for i in pick])
            gd, gb = sg_deriv(d, dV), sg_deriv(b, dV)
            ndc_d = np.where(np.abs(d) > I_MIN, gd * ub / d, np.nan)
            ndc_b = np.where(np.abs(b) > I_MIN, gb * ub / b, np.nan)
            dlr = sg_deriv(lr, dV)
            dndc = ub * dlr
            slope_b = np.where(np.abs(b) > I_MIN, gb / b, np.nan)      # dln|I_bg|/dV
            shift = np.where(np.abs(slope_b) > 0.5, -lr / slope_b, np.nan)
        return dict(Id=d, Ib=b, gd=gd, gb=gb, dg=gd - gb, ndc_d=ndc_d, ndc_b=ndc_b,
                    lnrho=lr, dndc=dndc, shift=shift)

    best = curves(idx)
    boot = {key: [] for key in best}
    for _ in range(N_BOOT):
        c = curves([rng.choice(i, len(i)) if len(i) else i for i in idx])
        for key in boot:
            boot[key].append(c[key])
    n_scan = np.array([len(i) for i in idx])
    # the bootstrap of n samples underestimates the standard error by sqrt((n-1)/n)
    corr = np.sqrt(np.median(n_scan) / max(np.median(n_scan) - 1, 1))
    with np.errstate(invalid="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        err = {key: corr * np.nanstd(np.array(v), 0) for key, v in boot.items()}
    return ub, best, err, n_scan


def pixel_analysis(g, z, rng):
    d = load_group(g)
    for j, dsn in enumerate(np.unique(d["ds"])):
        d["cur"][d["ds"] == dsn] -= z["offsets_A"][j]
    dr = np.load(os.path.join(HERE, "results", f"drift_{g}.npz"))
    px, sh = d["px_nm"], dr["shift"]
    bias = np.round(d["bias"], 1)
    ub = np.unique(bias)
    shift = lambda m, s: ndi.shift(m, s, order=1, mode="constant", cval=np.nan)
    Z = np.array([shift(zmap(c, px), s) for c, s in zip(d["cur"], sh)])
    S = np.array([shift(ndi.gaussian_filter(c.mean(0), DEFECT_SIGMA_NM / px), s) for c, s in zip(d["cur"], sh)])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        Zc = np.array([np.nanmean(Z[bias == b], 0) for b in ub])       # (41, H, W)
        Sc = np.array([np.nanmean(S[bias == b], 0) for b in ub])
    cover = np.isfinite(Zc).all(0) & np.isfinite(Sc).all(0)
    X = Zc[:, cover].T                                                # pixels x biases
    Xs = np.arcsinh(X / 3.0)            # compress the strong forward-bias contrast (z ~ -100)
    pca = PCA(n_components=6, random_state=0).fit(Xs)
    P = pca.transform(Xs)
    nkeep = int(np.searchsorted(np.cumsum(pca.explained_variance_ratio_), 0.9) + 1)
    sub = rng.choice(len(P), min(4000, len(P)), replace=False)
    sil, labs = {}, {}
    for kk in K_RANGE:
        km = KMeans(kk, n_init=10, random_state=0).fit(P[:, :nkeep])
        labs[kk] = km.labels_
        sil[kk] = float(silhouette_score(P[sub, :nkeep], km.labels_[sub]))
    kbest = max(sil, key=sil.get)
    lab = labs[kbest]
    # class 0 = the largest class (background); others ordered by size
    order = np.argsort(-np.bincount(lab))
    lab = np.argsort(order)[lab]
    labmap = np.full(cover.shape, -1); labmap[cover] = lab
    class_spec = np.array([X[lab == c].mean(0) for c in range(kbest)])

    # forward onset bias: first crossing of I_ON on the positive branch, linear in ln I
    pos = ub > 0
    Vp, Ip = ub[pos], Sc[pos]
    onset = np.full(cover.shape, np.nan)
    above = Ip > I_ON
    first = np.argmax(above, 0)
    ok = above.any(0) & (first > 0) & cover
    yy, xx = np.where(ok)
    i1 = first[yy, xx]
    a, b = Ip[i1 - 1, yy, xx], Ip[i1, yy, xx]
    a = np.clip(a, 1e-13, None)
    onset[yy, xx] = Vp[i1 - 1] + (Vp[i1] - Vp[i1 - 1]) * np.log(I_ON / a) / np.log(b / a)
    # radial profile of ln(I(r)/I_far) around each defect, for three bias bands. Far field:
    # >= FAR_R radii from every defect. Tests whether the 1.5-2.5 r annulus is true background.
    yy, xx = np.indices(cover.shape)
    far = cover.copy()
    for cc, r in zip(z["centres"], z["radii_px"]):
        far &= np.hypot(yy - cc[0], xx - cc[1]) >= FAR_R * r
    prof = None
    if far.mean() > 0.1:
        rb = np.arange(0, 25.0, 1.0)                                   # nm
        prof = np.full((len(z["centres"]), len(BANDS), len(rb)), np.nan)
        for kd, (cc, r) in enumerate(zip(z["centres"], z["radii_px"])):
            rr = np.hypot(yy - cc[0], xx - cc[1]) * px
            other = np.ones(cover.shape, bool)
            for j, (c2, r2) in enumerate(zip(z["centres"], z["radii_px"])):
                if j != kd:
                    other &= np.hypot(yy - c2[0], xx - c2[1]) >= FAR_R * r2
            for jb, (lo, hi) in enumerate(BANDS.values()):
                sel = (ub >= lo - 0.01) & (ub <= hi + 0.01)
                for jr, a in enumerate(rb):
                    m = (rr >= a) & (rr < a + 1) & cover & other
                    if m.sum() >= 5:
                        prof[kd, jb, jr] = np.mean([np.log(np.median(Sc[i][m]) / np.median(Sc[i][far]))
                                                    for i in np.where(sel)[0]])
    return dict(prof=prof, rb=np.arange(0, 25.0, 1.0) + 0.5,
                px=px, ub=ub, cover=cover, labmap=labmap, k=kbest, sil=sil, class_spec=class_spec,
                evr=pca.explained_variance_ratio_, comps=pca.components_, onset=onset, nkeep=nkeep)


def main(g, bg="annulus"):
    rng = np.random.default_rng(0)
    z = np.load(os.path.join(HERE, "results", f"defects_{g}.npz"))
    nd = len(z["centres"]); px = float(z["px_nm"])
    out, summary = {}, []
    sfx = "" if bg == "annulus" else "_far"
    I_far = far_field_currents(g, z) if sfx else None
    if sfx and not np.isfinite(I_far).any():
        sys.exit(f"group {g}: no far field (>= {FAR_R:.0f} r) in the frame")
    fig, ax = plt.subplots(nd, 4, figsize=(21, 3.8 * nd), squeeze=False)
    tex, n_tex = (texture_null(g, z)[1:] if not sfx else (None, 0))
    if not sfx:
        print(f"  texture null: {n_tex} defect-free positions" if n_tex else "  texture null: no defect-free area in this field")
    for k in range(nd):
        ub, c, e, n_scan = defect_spectra(z, k, rng, I_far)
        for key in c:
            out[f"D{k}_{key}"] = c[key]; out[f"D{k}_{key}_err"] = e[key]
        if not sfx:
            # total error of ln rho: scan bootstrap and static texture in quadrature
            out[f"D{k}_lnrho_tex"] = tex[k]
            out[f"D{k}_lnrho_errtot"] = np.sqrt(e["lnrho"] ** 2 + tex[k] ** 2)
        nA = 1e9
        a = ax[k, 0]
        a.errorbar(ub, c["gd"] * nA, e["gd"] * nA, fmt="-o", ms=3, lw=1, label="defect")
        a.errorbar(ub, c["gb"] * nA, e["gb"] * nA, fmt="-s", ms=3, lw=1, mfc="none", label="background")
        a.set_yscale("symlog", linthresh=0.02); a.set_ylabel("dI/dV [nA/V]")
        a.set_title(f"D{k}: dI/dV, bootstrap over scans (n = {int(np.median(n_scan))} per bias)", fontsize=9)
        a = ax[k, 1]
        a.errorbar(ub, c["ndc_d"], e["ndc_d"], fmt="-o", ms=3, lw=1, label="defect")
        a.errorbar(ub, c["ndc_b"], e["ndc_b"], fmt="-s", ms=3, lw=1, mfc="none", label="background")
        a.set_ylim(-1, 12); a.set_ylabel("(dI/dV)/(I/V)")
        a.set_title(f"normalised conductance (blank: |I| < {I_MIN * 1e12:.0f} pA)", fontsize=9)
        a = ax[k, 2]
        a.errorbar(ub, c["lnrho"], e["lnrho"], fmt="-ok", ms=3, lw=1, label="ln(I_def/I_bg)")
        a.errorbar(ub, c["dndc"], e["dndc"], fmt="-^", ms=3, lw=1, color="C3", label="NDC_def − NDC_bg = V·dlnρ/dV")
        a.axhline(0, color="gray", lw=0.5); a.set_ylim(-2.5, 2.5)
        a.set_title("tip-independent: per-scan ratio ρ = I_def/I_bg", fontsize=9)
        a = ax[k, 3]
        a.errorbar(ub, c["shift"], e["shift"], fmt="-ok", ms=3, lw=1)
        a.axhline(0, color="gray", lw=0.5); a.set_ylim(-0.3, 0.5); a.set_ylabel("ΔV [V]")
        a.set_title("bias shift of the defect I–V vs background: I_def(V+ΔV) = I_bg(V)", fontsize=9)
        sig = lambda key, s: np.isfinite(c[key]) & (s * c[key] >= 2 * e[key]) & (e[key] > 0)
        exc, sup_ = sig("lnrho", 1), sig("lnrho", -1)
        for b, m in zip(ub, exc):
            if m:
                for a in ax[k]:
                    a.axvspan(b - 0.05, b + 0.05, color="C2", alpha=0.15, lw=0)
        for a in ax[k]:
            a.set_xlabel("sample bias [V]")
        for a in ax[k, :3]:
            a.legend(fontsize=7)
        fwd = (ub >= 0.5) & np.isfinite(c["shift"])
        w = 1 / e["shift"][fwd] ** 2
        # neighbouring biases share scans' tip state only through rho; report mean and spread
        summary.append(dict(
            defect=f"D{k}", radius_nm=round(float(z["radii_px"][k] * px), 2),
            excess_current_bias_ranges_V=runs(ub, exc),
            suppressed_current_bias_ranges_V=runs(ub, sup_),
            forward_shift_V=dict(weighted_mean=round(float(np.sum(w * c["shift"][fwd]) / w.sum()), 3),
                                 min=round(float(np.nanmin(c["shift"][fwd])), 3),
                                 max=round(float(np.nanmax(c["shift"][fwd])), 3),
                                 median_err=round(float(np.nanmedian(e["shift"][fwd])), 3)),
            **({} if sfx or not np.isfinite(tex[k]).any() else dict(
                texture_null=dict(
                    n_positions=n_tex, median_sigma_reverse=round(float(np.nanmedian(tex[k][ub < 0])), 4),
                    median_sigma_forward=round(float(np.nanmedian(tex[k][ub > 0])), 4)),
                excess_ranges_with_texture_error_V=runs(ub, np.isfinite(c["lnrho"]) & (c["lnrho"] >= 2 * out[f"D{k}_lnrho_errtot"])),
                suppressed_ranges_with_texture_error_V=runs(ub, np.isfinite(c["lnrho"]) & (-c["lnrho"] >= 2 * out[f"D{k}_lnrho_errtot"])),
                ln_rho_total_err={f"{b:+.1f}": round(float(s), 3) for b, x, s in
                                  zip(ub, c["lnrho"], out[f"D{k}_lnrho_errtot"]) if np.isfinite(x) and np.isfinite(s)})),
            ln_rho={f"{b:+.1f}": [round(float(x), 3), round(float(s), 3)]
                    for b, x, s in zip(ub, c["lnrho"], e["lnrho"]) if np.isfinite(x)},
            ndc_difference={f"{b:+.1f}": [round(float(x), 2), round(float(s), 2)]
                            for b, x, s in zip(ub, c["dndc"], e["dndc"]) if np.isfinite(x)},
            bias_shift_V={f"{b:+.1f}": [round(float(x), 3), round(float(s), 3)]
                          for b, x, s in zip(ub, c["shift"], e["shift"]) if np.isfinite(x)},
            dIdV_nA_per_V={f"{b:+.1f}": dict(defect=[round(float(c["gd"][j] * nA), 4), round(float(e["gd"][j] * nA), 4)],
                                             background=[round(float(c["gb"][j] * nA), 4), round(float(e["gb"][j] * nA), 4)])
                           for j, b in enumerate(ub) if np.isfinite(c["gd"][j])}))
        print(f"  D{k}: excess {summary[-1]['excess_current_bias_ranges_V']}  suppressed "
              f"{summary[-1]['suppressed_current_bias_ranges_V']}  forward shift {summary[-1]['forward_shift_V']}")
    fig.suptitle(f"group {g}, background = {'annulus 1.5-2.5 r' if not sfx else f'far field (>= {FAR_R:.0f} r, same scan lines)'}; green: defect current above background at ≥ 2σ", fontsize=10)
    fig.tight_layout(); fig.savefig(os.path.join(HERE, "figs", f"spectro_{g}{sfx}.png"), dpi=90)

    # ---- similarity of the defects' spectral signatures (classification with n = 2-3 is thin:
    # report the numbers, not classes)
    sim = {}
    for a_ in range(nd):
        for b_ in range(a_ + 1, nd):
            x, y = out[f"D{a_}_lnrho"], out[f"D{b_}_lnrho"]
            ex, ey = out[f"D{a_}_lnrho_err"], out[f"D{b_}_lnrho_err"]
            m = np.isfinite(x) & np.isfinite(y) & (ex > 0) & (ey > 0)
            s = float(np.sum(x[m] * y[m]) / np.sum(x[m] ** 2))            # y ~ s * x
            chi2_same = float(np.sum((y[m] - x[m]) ** 2 / (ex[m] ** 2 + ey[m] ** 2)))
            chi2_scaled = float(np.sum((y[m] - s * x[m]) ** 2 / ((s * ex[m]) ** 2 + ey[m] ** 2)))
            sim[f"D{a_}-D{b_}"] = dict(n_bias=int(m.sum()), corr=round(float(np.corrcoef(x[m], y[m])[0, 1]), 3),
                                       scale=round(s, 2), chi2_identical=round(chi2_same, 1),
                                       chi2_scaled=round(chi2_scaled, 1))
    if sim:
        print("  signature similarity (ln rho):", sim)

    if sfx:
        np.savez(os.path.join(HERE, "results", f"spectro_{g}{sfx}.npz"), bias=ub, I_far=I_far, **out)
        with open(os.path.join(HERE, "results", f"spectro_{g}{sfx}.json"), "w") as f:
            json.dump(dict(background=f"far field >= {FAR_R} r, same scan lines", defects=summary,
                           signature_similarity=sim), f, indent=1)
        return

    # ---- pixel level
    p = pixel_analysis(g, z, rng)
    H, W = p["cover"].shape
    yy, xx = np.indices((H, W))
    in_disk = np.zeros((H, W), bool); near = np.zeros((H, W), bool)
    for cc, r in zip(z["centres"], z["radii_px"]):
        rr = np.hypot(yy - cc[0], xx - cc[1])
        in_disk |= rr < r; near |= rr < 2.5 * r
    lm = p["labmap"]
    cls = []
    for c_ in range(p["k"]):
        m = lm == c_
        cls.append(dict(cls=c_, area_fraction=round(float(m.sum() / p["cover"].sum()), 4),
                        fraction_inside_2p5r=round(float((m & near).sum() / max(m.sum(), 1)), 3),
                        covers_disks=round(float((m & in_disk).sum() / max((in_disk & p["cover"]).sum(), 1)), 3)))
    on = p["onset"]
    bgm = np.isfinite(on) & ~near
    on_bg = float(np.nanmedian(on[bgm])) if bgm.sum() > 50 else float(np.nanmedian(on))
    on_sd = float(np.nanstd(on[bgm])) if bgm.sum() > 50 else float("nan")
    on_def = []
    for cc, r in zip(z["centres"], z["radii_px"]):
        m = (np.hypot(yy - cc[0], xx - cc[1]) < 0.5 * r) & np.isfinite(on)
        on_def.append(round(float(np.nanmean(on[m])), 3) if m.any() else None)
    pix = dict(pca_explained=[round(float(v), 3) for v in p["evr"]], n_components_used=p["nkeep"],
               silhouette={str(k_): round(v, 3) for k_, v in p["sil"].items()}, k=p["k"], classes=cls,
               onset_level_pA=I_ON * 1e12, onset_background_V=round(on_bg, 3),
               onset_background_spatial_sd_V=round(on_sd, 3), onset_defect_core_V=on_def)
    print("  pixel:", pix)

    fig, ax = plt.subplots(1, 5, figsize=(26, 4.6))
    ext = [0, W * p["px"], H * p["px"], 0]
    cmap = plt.get_cmap("tab10", 10)
    show = np.ma.masked_less(lm, 0)
    ax[0].imshow(show, cmap=cmap, vmin=-0.5, vmax=9.5, extent=ext, interpolation="nearest")
    ax[0].set_title(f"k-means on pixel z-spectra (k = {p['k']} by silhouette, no positions used)", fontsize=9)
    for c_ in range(p["k"]):
        ax[1].plot(p["ub"], p["class_spec"][c_], "-o", ms=3, color=cmap(c_),
                   label=f"class {c_} ({100 * cls[c_]['area_fraction']:.1f} % of area)")
    ax[1].set_yscale("symlog", linthresh=3); ax[1].axhline(0, color="gray", lw=0.5)
    ax[1].set_xlabel("sample bias [V]"); ax[1].set_ylabel("mean z (noise units)"); ax[1].legend(fontsize=7)
    ax[1].set_title("class-mean contrast spectra", fontsize=9)
    for j in range(2):
        ax[2].plot(p["ub"], p["comps"][j], "-o", ms=3, label=f"PC{j + 1} ({100 * p['evr'][j]:.0f} %)")
    ax[2].axhline(0, color="gray", lw=0.5); ax[2].set_xlabel("sample bias [V]"); ax[2].legend(fontsize=7)
    ax[2].set_title("PCA loadings of the pixel spectra", fontsize=9)
    lo, hi = np.nanpercentile(on, [1, 99])
    im = ax[3].imshow(on, cmap="viridis", vmin=lo, vmax=hi, extent=ext)
    plt.colorbar(im, ax=ax[3], fraction=0.046, label="V")
    ax[3].set_title(f"forward onset bias (I = {I_ON * 1e12:.0f} pA)", fontsize=9)
    for a in (ax[0], ax[3]):
        for kk, (cc, r) in enumerate(zip(z["centres"], z["radii_px"])):
            a.add_patch(plt.Circle((cc[1] * p["px"], cc[0] * p["px"]), r * p["px"], fill=False, ec="w", lw=1))
            a.text((cc[1] + 1.2 * r) * p["px"], (cc[0] - 1.2 * r) * p["px"], f"D{kk}", color="w", fontsize=8)
        a.set_xlabel("nm"); a.set_ylabel("nm")
    halo = {}
    if p["prof"] is not None:
        for kd in range(nd):
            for jb, name in enumerate(BANDS):
                ax[4].plot(p["rb"], p["prof"][kd, jb], "-" if kd == 0 else "--", color=f"C{jb}",
                           label=f"D{kd} {name}")
            r = z["radii_px"][kd] * p["px"]
            fw = p["prof"][kd, list(BANDS).index("+1.0…+2.0 V")]
            ann = (p["rb"] >= 1.5 * r) & (p["rb"] < 2.5 * r)
            below = np.where(np.abs(fw) < 0.05)[0]
            halo[f"D{kd}"] = dict(lnratio_core=round(float(fw[0]), 3), lnratio_annulus=round(float(np.nanmean(fw[ann])), 3),
                                  r_within_5pct_nm=float(p["rb"][below[0]]) if len(below) else None)
        ax[4].axhline(0, color="gray", lw=0.5); ax[4].legend(fontsize=6)
        ax[4].set_xlabel("distance from defect centre [nm]"); ax[4].set_ylabel("ln(I(r)/I_far)")
        ax[4].set_title(f"radial current profile vs far field (≥ {FAR_R:.0f} r)", fontsize=9)
        print("  halo (forward bias):", halo)
    else:
        ax[4].axis("off"); ax[4].text(0.5, 0.5, "no far field in this frame", ha="center", transform=ax[4].transAxes)
    pix["halo_forward_bias"] = halo
    fig.suptitle(f"group {g}: unsupervised pixel-spectrum map; circles = disks from track.py (drawn afterwards)", fontsize=10)
    fig.tight_layout(); fig.savefig(os.path.join(HERE, "figs", f"pixelmap_{g}.png"), dpi=90)

    np.savez(os.path.join(HERE, "results", f"spectro_{g}.npz"), bias=p["ub"], labmap=lm, onset=on,
             class_spec=p["class_spec"], **out)
    with open(os.path.join(HERE, "results", f"spectro_{g}.json"), "w") as f:
        json.dump(dict(defects=summary, signature_similarity=sim, pixel=pix), f, indent=1)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "A", sys.argv[2] if len(sys.argv) > 2 else "annulus")

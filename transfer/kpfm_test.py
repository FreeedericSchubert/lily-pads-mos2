"""Transfer test: the bias-series workflow on a public KPFM gate-bias series.

Data: J. Heath et al., "data for Reducing non-linear effects in Kelvin Probe Force Microscopy
of back-gated 2D semiconductors", Zenodo 10.5281/zenodo.23608186 (CC BY-NC 4.0; not
redistributed here). Sample E: 40 Asylum .ibw maps (128 x 64 px) of one WSe2 transistor,
surface potential (nap pass) at gate biases -2.6 ... +2.75 V.

What is reused from the C-AFM pipeline: one .ibw per bias with the bias in the note field
'SurfaceVoltage'; alignment of all frames; per-pixel bias spectra -> PCA -> k-means with k from
the silhouette (spectro.py, step e); signal-vs-bias curve per region.
What differs: the height channel has features here, so frames are registered on it (phase
correlation) instead of on the signal; there is no trace/retrace pair, so no z-map.

Check: the class-mean potential-vs-gate curves are compared with the region values the authors
list for the same files ('data used in graphs.xlsx', sheet Fig3c: WSe2, Gr, Gate).

The data files are untrusted downloads: run with  python -I kpfm_test.py <SampleE dir> <xlsx> <outdir>
"""
import sys, os, glob, json, re
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import ndimage as ndi
from igor2 import binarywave
from skimage.registration import phase_cross_correlation
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from peek_xlsx import read_xlsx

K_RANGE = (2, 3, 4, 5, 6)


def load(folder):
    rec = []
    for f in sorted(glob.glob(os.path.join(folder, "*.ibw"))):
        w = binarywave.load(f)["wave"]
        note = dict(l.split(":", 1) for l in w["note"].decode("latin-1", "replace").replace("\r", "\n").split("\n") if ":" in l)
        lab = [x.decode() for x in w["labels"][2] if x]
        if "SurfaceVoltage" not in note or "NapPotentialRetrace" not in lab:
            continue
        sv = note["SurfaceVoltage"].strip()
        m = re.match(r"([-+0-9.eE]+)(?:@Line:\s*(\d+))?", sv)
        a = w["wData"]
        rec.append(dict(num=int(re.search(r"_(\d+)\.ibw$", f).group(1)), bias=float(m.group(1)),
                        change_line=int(m.group(2)) if m.group(2) else None,
                        pot=a[:, :, lab.index("NapPotentialRetrace")].T.astype(float),
                        hgt=a[:, :, lab.index("HeightRetrace")].T.astype(float),
                        fast=float(note.get("FastScanSize", "nan")), slow=float(note.get("SlowScanSize", "nan"))))
    return rec


def flatten(h):
    """Line-wise linear fit removed (standard AFM flattening), then unit variance."""
    x = np.arange(h.shape[1])
    out = np.array([r - np.polyval(np.polyfit(x, r, 1), x) for r in h])
    return (out - out.mean()) / (out.std() + 1e-30)


def register(H):
    """Shift of every frame onto the median image; two passes, sub-pixel phase correlation."""
    F = np.array([flatten(h) for h in H])
    ref = F[len(F) // 2]
    sh = np.zeros((len(F), 2)); err = np.zeros(len(F))
    for _ in range(2):
        for i, f in enumerate(F):
            sh[i], err[i], _ = phase_cross_correlation(ref, f, upsample_factor=20, normalization=None)
        ref = np.median([ndi.shift(f, s, order=1, mode="nearest") for f, s in zip(F, sh)], 0)
    return sh - np.median(sh, 0), err


def main(folder, xlsx, outdir):
    rec = load(folder)
    n = len(rec)
    bias = np.array([r["bias"] for r in rec]); num = np.array([r["num"] for r in rec])
    H = np.array([r["hgt"] for r in rec]); P = np.array([r["pot"] for r in rec])
    ny, nx = P.shape[1:]
    px = (rec[0]["fast"] / nx * 1e9, rec[0]["slow"] / ny * 1e9)            # nm per px: x, y
    print(f"{n} frames {ny} x {nx} px, pixel {px[0]:.0f} x {px[1]:.0f} nm, gate {bias.min():+.2f} ... {bias.max():+.2f} V")
    mid = [r["num"] for r in rec if r["change_line"] is not None and 6 < r["change_line"] < ny - 6]
    print("frames with a bias change in the middle of the frame:", mid)

    sh, err = register(H)
    print(f"drift (height channel): y {np.ptp(sh[:, 0]):.2f} px = {np.ptp(sh[:, 0]) * px[1]:.0f} nm, "
          f"x {np.ptp(sh[:, 1]):.2f} px = {np.ptp(sh[:, 1]) * px[0]:.0f} nm; frame-to-frame rms "
          f"{np.sqrt(np.mean(np.diff(sh, axis=0) ** 2)):.2f} px")
    # does alignment help? mean correlation of the flattened height with the median image
    F = np.array([flatten(h) for h in H])
    Fa = np.array([ndi.shift(f, s, order=1, mode="nearest") for f, s in zip(F, sh)])
    cc = lambda S: float(np.mean([np.corrcoef(s.ravel(), np.median(S, 0).ravel())[0, 1] for s in S]))
    cc_raw, cc_al = cc(F), cc(Fa)
    print(f"height correlation with the median image: raw {cc_raw:.3f} -> aligned {cc_al:.3f}")

    Pa = np.array([ndi.shift(p, s, order=1, mode="constant", cval=np.nan) for p, s in zip(P, sh)])
    cover = np.isfinite(Pa).all(0)
    X = Pa[:, cover].T                                                    # pixels x frames
    pca = PCA(n_components=6, random_state=0).fit(X)
    nk = int(np.searchsorted(np.cumsum(pca.explained_variance_ratio_), 0.95) + 1)
    Z = pca.transform(X)[:, :nk]
    sil, labs = {}, {}
    for k in K_RANGE:
        km = KMeans(k, n_init=10, random_state=0).fit(Z)
        labs[k] = km.labels_; sil[k] = float(silhouette_score(Z, km.labels_))
    kbest = max(sil, key=sil.get)
    lab = labs[kbest]
    lab = np.argsort(np.argsort(-np.bincount(lab)))[lab]                  # class 0 = largest
    labmap = np.full(cover.shape, -1); labmap[cover] = lab
    spec = np.array([X[lab == c].mean(0) for c in range(kbest)])          # class x frame
    print(f"PCA: {nk} components for 95 %; silhouette {({k: round(v, 3) for k, v in sil.items()})} -> k = {kbest}")

    # ---- authors' region values for the same files
    cells = read_xlsx(xlsx)
    sheet = next(v for k, v in cells.items() if "Fig3c" in k.replace(" ", ""))
    # two blocks: (file, Vgate, WSe2, Gr, Gate) for files 6-33 and (file, Vgate, Vgateshift, WSe2)
    # for files 34-52; header names repeat, so columns are addressed relative to each 'file' column
    fcols = sorted(c for (r, c), v in sheet.items() if r == 1 and str(v).strip() == "file")
    nan = float("nan")
    ref = {}
    for cf, cols in zip(fcols, ((1, 2, 3, 4), (1, 3, None, None))):
        for r in sorted({k[0] for k in sheet if k[0] > 1}):
            f = sheet.get((r, cf))
            if f is None:
                continue
            fnum = int(float(re.match(r"[0-9.]+", str(f)).group(0)))
            vals = [sheet.get((r, cf + c), nan) if c else nan for c in cols]
            if isinstance(vals[0], float) and np.isfinite(vals[0]):
                ref[fnum] = [v if isinstance(v, float) else nan for v in vals]
    common = np.array([i for i, q in enumerate(num) if q in ref])
    R = np.array([ref[num[i]] for i in common])                           # Vgate, WSe2, Gr, Gate
    dv = bias[common] - R[:, 0]
    print(f"reference rows matched by file number: {len(common)}; note bias vs listed gate bias: "
          f"max |diff| {np.abs(dv).max():.2f} V")

    def match_classes(spec_k):
        out = {}
        for j, name in enumerate(("WSe2", "Gr", "Gate")):
            ok = np.isfinite(R[:, j + 1]); ci = common[ok]; y = R[ok, j + 1]
            rms = [float(np.sqrt(np.mean((sp[ci] - y) ** 2))) for sp in spec_k]
            c = int(np.argmin(rms))
            out[name] = dict(best_class=c, n=int(ok.sum()), rms_V=round(rms[c], 3),
                             corr=round(float(np.corrcoef(spec_k[c][ci], y)[0, 1]), 3),
                             slope_ref=round(float(np.polyfit(R[ok, 0], y, 1)[0]), 3),
                             slope_class=round(float(np.polyfit(bias[ci], spec_k[c][ci], 1)[0]), 3),
                             ref_range_V=round(float(np.ptp(y)), 2))
        return out

    match_all = {}
    for k in K_RANGE:
        lk = labs[k]
        match_all[str(k)] = match_classes([X[lk == c].mean(0) for c in range(k)])
        print(f"  k = {k}: " + "; ".join(f"{nm}: rms {m['rms_V']:.3f} V of {m['ref_range_V']:.2f} V range, corr {m['corr']}, "
                                         f"slope {m['slope_class']:.2f} (ref {m['slope_ref']:.2f})" for nm, m in match_all[str(k)].items()))
    match = match_classes(spec)
    # figure: the smallest k at which all three author regions have their own well-matching class
    # (chosen with the reference, so this k is not a blind result; the blind one is kbest)
    kshow = next((k for k in K_RANGE if all(m["corr"] > 0.9 for m in match_all[str(k)].values())
                  and len({m["best_class"] for m in match_all[str(k)].values()}) == 3), kbest)
    lab = labs[kshow]
    labmap = np.full(cover.shape, -1); labmap[cover] = lab
    spec = np.array([X[lab == c].mean(0) for c in range(kshow)])
    print(f"  silhouette k = {kbest}; all three regions separated from k = {kshow}")

    os.makedirs(outdir, exist_ok=True)
    fig, ax = plt.subplots(1, 4, figsize=(21, 4.2))
    ext = [0, nx * px[0] / 1e3, ny * px[1] / 1e3, 0]
    ax[0].imshow(np.median(Fa, 0), cmap="gray", extent=ext, aspect="equal"); ax[0].set_title("height (flattened, aligned median)", fontsize=9)
    cmap = plt.get_cmap("tab10", 10)
    ax[1].imshow(np.ma.masked_less(labmap, 0), cmap=cmap, vmin=-0.5, vmax=9.5, extent=ext, aspect="equal", interpolation="nearest")
    ax[1].set_title(f"k-means on pixel gate spectra, k = {kshow} (silhouette prefers k = {kbest})", fontsize=9)
    for a in ax[:2]:
        a.set_xlabel("µm"); a.set_ylabel("µm")
    o = np.argsort(bias, kind="stable")
    for c in range(kshow):
        ax[2].plot(bias[o], spec[c, o], "-o", ms=3, color=cmap(c), label=f"class {c} ({100 * np.mean(lab == c):.0f} %)")
    for j, (name, mk) in enumerate(zip(("WSe2", "Gr", "Gate"), ("x", "+", "^"))):
        ax[2].plot(R[:, 0], R[:, j + 1], mk, color="k", ms=6, label=f"authors: {name}")
    ax[2].set_xlabel("gate bias [V]"); ax[2].set_ylabel("surface potential [V]"); ax[2].legend(fontsize=6)
    ax[2].set_title("class means vs the authors' region values", fontsize=9)
    ax[3].plot(num, sh[:, 0] * px[1], "-o", ms=3, label="y"); ax[3].plot(num, sh[:, 1] * px[0], "-s", ms=3, label="x")
    ax[3].set_xlabel("file number"); ax[3].set_ylabel("drift [nm]"); ax[3].legend(fontsize=7)
    ax[3].set_title("drift from the height channel", fontsize=9)
    fig.suptitle("Transfer test: KPFM gate-bias series on a WSe2 FET (Zenodo 10.5281/zenodo.23608186, sample E)", fontsize=10)
    fig.tight_layout(); fig.savefig(os.path.join(outdir, "kpfm_transfer.png"), dpi=90)
    np.savez(os.path.join(outdir, "kpfm_transfer.npz"), bias=bias, spec=spec, ref=R, labmap=labmap,
             region_class=np.array([match_all[str(kshow)][nm]["best_class"] for nm in ("WSe2", "Gr", "Gate")]))
    with open(os.path.join(outdir, "kpfm_transfer.json"), "w") as f:
        json.dump(dict(source="doi:10.5281/zenodo.23608186, sample E", n_frames=n, shape=[ny, nx], pixel_nm=[round(px[0], 1), round(px[1], 1)],
                       gate_range_V=[float(bias.min()), float(bias.max())], frames_bias_change_mid_frame=mid,
                       drift_range_nm=dict(y=round(float(np.ptp(sh[:, 0]) * px[1]), 1), x=round(float(np.ptp(sh[:, 1]) * px[0]), 1)),
                       height_corr_raw=round(cc_raw, 3), height_corr_aligned=round(cc_al, 3),
                       pca_explained=[round(float(v), 3) for v in pca.explained_variance_ratio_], n_components=nk,
                       silhouette={str(k): round(v, 3) for k, v in sil.items()}, k=kbest, k_all_regions_separated=kshow,
                       class_area=[round(float(np.mean(lab == c)), 3) for c in range(kshow)],
                       reference_rows=len(common), note_vs_listed_bias_max_diff_V=round(float(np.abs(dv).max()), 2),
                       match_at_k_best=match, match_all_k=match_all), f, indent=1)


if __name__ == "__main__":
    main(*sys.argv[1:4])

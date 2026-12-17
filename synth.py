"""Simulated C-AFM bias series with known ground truth, analysed by the unchanged pipeline.

The real data have no ground truth, so every other check is internal consistency. Here the
drift, the defect positions and sizes and the current ratio of every defect at every bias
are set by hand, a stack in the format of area A is rendered (data/ds91.npz, ds92.npz =
group "S"), drift.py, track.py, spectro.py and window_search.py run on it with their default parameters, and
the output is scored against the truth.

Model (defects and drift are not fitted to the real data; pixel noise, line noise and the
static texture are set to the levels measured in area A: texture 1.5 % rms at reverse and
3.5 % at forward bias, drift of a few nm in 50 min):
  I(x, V) = offset + gain * I_bg(V) * exp( sum_k A_k(V) g_k(x - c_k - drift) ) + noise
  A_k(V)  peak ln(I_defect / I_background) of defect k, g_k a Gaussian of given half width
  gain    frame gain (tip) * line gain (AR(1) along the slow axis, partly shared by trace
          and retrace, larger at forward bias) * static sample texture (4 nm correlation length) * a 3 % plane
  drift   linear + random walk + a step at the pause between the two sweeps
Not modelled: distortion within a frame (drift during one scan), tip changes that alter the
shape of a defect, defects that move.

  python synth.py [n_seeds]     -> results/synth.json, figs/synth.png (first seed)
"""
import glob, json, os, sys
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import ndimage as ndi
from common import HERE
import drift, track, spectro, window_search

N, PX = 256, 86.0 / 256                 # pixels, nm per pixel (as area A)
DT_MIN, PAUSE_MIN = 0.32, 1.6           # frame time, pause between the sweeps
OFFSET = -20e-12                        # amplifier offset [A]
sig = lambda x: 1.0 / (1.0 + np.exp(-x))

# name, centre (row, col) [px], half width at half maximum [nm], peak ln rho as a function of bias
DEFECTS = [
    ("T1 barrier + reverse onset", (70, 80), 3.0,
     lambda V: -0.6 * sig((V - 0.2) / 0.1) * (1 - 0.25 * np.clip(V - 1, 0, None)) + 0.3 * sig((-V - 1.7) / 0.1)),
    ("T2 enhanced, both polarities", (170, 60), 2.0,
     lambda V: 0.4 * sig((V - 0.2) / 0.1) + 0.25 * sig((-V - 0.3) / 0.1)),
    ("T3 forward only, small", (180, 180), 1.5,
     lambda V: -0.4 * sig((V - 0.2) / 0.1)),
    ("T4 in-gap peak at -0.5 V", (80, 190), 2.0,
     lambda V: 0.3 * np.exp(-((V + 0.5) / 0.2) ** 2)),
    ("T5 faint, forward only", (128, 128), 2.0,
     lambda V: -0.05 * sig((V - 0.2) / 0.1)),
]


def i_bg(V):
    """Background I-V [A]: exponential forward branch (6 nA at +2 V), saturating reverse branch."""
    V = np.asarray(V, float)
    return np.where(V >= 0, 20e-12 * np.expm1(V / 0.35), -25e-12 * (1 - np.exp(V / 0.2)) * (1 - 0.3 * V))


def defect_field(V, centres, yy, xx, radii_nm=None):
    """sum_k A_k(V) g_k: ln of the local current ratio."""
    f = np.zeros(yy.shape)
    for k, (_, _, r, A) in enumerate(DEFECTS):
        s = (r if radii_nm is None else radii_nm[k]) / PX / np.sqrt(2 * np.log(2))
        f += A(V) * np.exp(-((yy - centres[k][0]) ** 2 + (xx - centres[k][1]) ** 2) / (2 * s * s))
    return f


def ar1(n, rho, rng):
    x = np.empty(n); x[0] = rng.normal()
    e = rng.normal(size=n) * np.sqrt(1 - rho * rho)
    for i in range(1, n):
        x[i] = rho * x[i - 1] + e[i]
    return x


def make(seed):
    """Render the stack; returns the ground truth (drift in px, row/col)."""
    rng = np.random.default_rng(seed)
    down = np.repeat(np.round(np.arange(2.0, -2.05, -0.1), 1), 2)
    bias = np.concatenate([down, down[::-1]])
    n = len(bias); half = n // 2
    t = np.arange(n) * DT_MIN; t[half:] += PAUSE_MIN
    # drift [nm]: linear + random walk + step at the pause
    v = rng.normal(0, 0.08, 2)                                   # nm/min
    d = np.outer(t, v) + np.cumsum(rng.normal(0, 0.06, (n, 2)), 0)
    d[half:] += rng.normal(0, 0.5, 2)
    d = (d - d[0]) / PX
    # static sample texture (unit rms, 4 nm correlation), on a padded grid so that it drifts
    pad = int(np.abs(d).max()) + 4
    tex = ndi.gaussian_filter(rng.normal(size=(N + 2 * pad, N + 2 * pad)), 4.0 / PX)
    tex /= tex.std()
    yy, xx = np.indices((N, N)).astype(float)
    plane = 0.03 * ((xx - N / 2) * np.cos(0.7) + (yy - N / 2) * np.sin(0.7)) / N
    centres0 = np.array([c for _, c, _, _ in DEFECTS], float)
    cur = np.empty((n, 2, N, N), np.float32)
    for i in range(n):
        V = bias[i]
        ln = defect_field(V, centres0 + d[i], yy, xx)
        ln += (0.015 + 0.020 * sig((V - 0.5) / 0.1)) * ndi.map_coordinates(tex, [yy - d[i, 0] + pad, xx - d[i, 1] + pad], order=1)
        clean = i_bg(V) * np.exp(ln + plane) * np.exp(rng.normal(0, 0.05))
        s_line = 0.02 + 0.10 * sig((V - 0.5) / 0.1)
        shared = ar1(N, 0.7, rng)
        for s in (0, 1):
            g = np.exp(s_line * (shared + ar1(N, 0.7, rng)) / np.sqrt(2))[:, None]
            im = clean * g
            cur[i, s] = OFFSET + im + rng.normal(size=(N, N)) * (8e-12 + 0.03 * np.abs(im))
    stamp = lambda m: "2026-01-01 %d:%02d:%02d PM" % (1 + int(m // 60), int(m % 60), int(m * 60 % 60))
    os.makedirs(os.path.join(HERE, "data"), exist_ok=True)
    for ds, sl in ((91, slice(0, half)), (92, slice(half, n))):
        np.savez(os.path.join(HERE, "data", f"ds{ds}.npz"), cur=cur[sl], bias=bias[sl],
                 fname=np.array([f"synth{ds}_{j:04d}" for j in range(half)]),
                 time=np.array([stamp(x) for x in t[sl]]), scan_size=N * PX * 1e-9,
                 scan_down=np.arange(half) % 2)
    return dict(bias=bias, drift=d, centres0=centres0, t=t, example=cur[np.argmin(np.abs(bias - 1.0)), 0])


def score(truth):
    dr = np.load(os.path.join(HERE, "results", "drift_S.npz"))
    de = np.load(os.path.join(HERE, "results", "defects_S.npz"))
    sp = np.load(os.path.join(HERE, "results", "spectro_S.npz"))
    # ---- drift: the pipeline's shift is minus the displacement, relative to its reference frame
    est = -dr["shift"]; ref = int(dr["ref_frame"])
    err = (est - (truth["drift"] - truth["drift"][ref])) * PX
    e_r = np.hypot(*err.T)
    sg, sup = dr["sigma"] * PX, dr["support"]          # claimed 1-sigma per axis [nm], matches per frame
    sgg = dr["sigma_gap"] * PX                         # with the held-out error of match-less stretches
    u0 = (sup == 0) & (sg > 0)
    out = dict(drift=dict(span_nm=[float(np.ptp(truth["drift"][:, a]) * PX) for a in (0, 1)],
                          rms_nm=float(np.sqrt((e_r ** 2).mean())), max_nm=float(e_r.max()),
                          claimed_sigma_median_nm=float(np.median(dr["sigma"]) * PX),
                          rms_z=float(np.sqrt(np.mean((err[sg > 0] / sg[sg > 0, None]) ** 2))),
                          frames_without_match=int((sup == 0).sum()), n_frames=len(sup),
                          rms_nm_matched=float(np.sqrt((e_r[sup > 0] ** 2).mean())),
                          rms_nm_unmatched=float(np.sqrt((e_r[sup == 0] ** 2).mean())) if (sup == 0).any() else 0.0,
                          claimed_sigma_unmatched_nm=float(np.median(sg[sup == 0])) if (sup == 0).any() else 0.0,
                          gap_sigma_unmatched_nm=float(np.median(sgg[sup == 0])) if (sup == 0).any() else 0.0,
                          rms_z_unmatched=float(np.sqrt(np.mean((err[u0] / sg[u0, None]) ** 2))) if u0.any() else 0.0,
                          rms_z_unmatched_gap_sigma=float(np.sqrt(np.mean((err[u0] / sgg[u0, None]) ** 2))) if u0.any() else 0.0,
                          rms_z_gap_sigma=float(np.sqrt(np.mean((err[sgg > 0] / sgg[sgg > 0, None]) ** 2)))))
    # ---- detection: true positions in the aligned frame
    true_c = truth["centres0"] + truth["drift"][ref]
    det, rad = de["centres"].astype(float), de["radii_px"]
    match = {}
    for j, c in enumerate(det):
        dist = np.hypot(*(true_c - c).T)
        k = int(np.argmin(dist))
        if dist[k] * PX < 2 * DEFECTS[k][2] and (k not in match or dist[k] < match[k][1]):
            match[k] = (j, float(dist[k]))
    used = {j for j, _ in match.values()}
    out["detection"] = dict(n_true=len(DEFECTS), n_detected=len(det), found=len(match),
                            false=len(det) - len(used))
    # ---- spectra: truth with the pipeline's own disk/annulus on the noise-free, drift-free model
    ub = sp["bias"]
    yy, xx = np.indices((N, N))
    pr = [None] * len(det)
    for k, (j, _) in match.items():
        pr[j] = k
    out["defects"] = []; curves = {}
    scm = de["score"]; fin = scm[np.isfinite(scm)]
    thr = float(np.median(fin) + track.Z_DET * 1.4826 * np.median(np.abs(fin - np.median(fin))))
    out["detection"]["score_threshold"] = thr
    # second search with a threshold per bias window
    ws, ws_score = window_search.search("S")[:2]
    hit = {}
    for o in ws:
        dist = np.hypot(*(true_c - np.array(o["centre_px"])).T)
        k = int(np.argmin(dist))
        if dist[k] * PX < 2 * DEFECTS[k][2]:
            hit.setdefault(k, o)
    out["window_search"] = dict(n_candidates=len(ws), found=sorted(f"T{k + 1}" for k in hit),
                                false=len(ws) - len(hit),
                                bias_range_V={f"T{k + 1}": o["bias_range_V"] for k, o in hit.items()},
                                score={f"T{k + 1}": o["score"] for k, o in hit.items()})
    for k, (name, _, r, A) in enumerate(DEFECTS):
        ci = np.clip(np.round(true_c[k]).astype(int), 2, N - 3)
        rec = dict(defect=name, hwhm_nm=r, found=k in match,
                   score_at_true_position=float(np.nanmax(scm[ci[0] - 2:ci[0] + 3, ci[1] - 2:ci[1] + 3])))
        if k in match:
            j, dist = match[k]
            others = [(true_c[pr[m]], rad[m]) for m in range(len(det)) if m != j and pr[m] is not None]
            ideal = []
            for V in ub:
                img = np.exp(defect_field(V, true_c, yy, xx))
                a, b = track.disk_annulus(img, true_c[k], rad[j], others, yy, xx)
                ideal.append(np.log(a / b))
            ideal = np.array(ideal); peak = A(ub)
            lr, le = sp[f"D{j}_lnrho"], sp[f"D{j}_lnrho_err"]
            lt = sp[f"D{j}_lnrho_errtot"]                       # with the static-texture term
            ok = np.isfinite(lr) & np.isfinite(le) & (le > 0) & np.isfinite(lt)
            sigf = ok & (np.abs(lr) > 2 * le)
            sigt = ok & (np.abs(lr) > 2 * lt)
            on, off = np.abs(ideal) > 0.05, np.abs(peak) < 0.005
            rec.update(position_error_nm=dist * PX, radius_nm=float(rad[j] * PX),
                       n_bias=int(ok.sum()),
                       rms_vs_ideal=float(np.sqrt(np.mean((lr - ideal)[ok] ** 2))),
                       rms_pull=float(np.sqrt(np.mean(((lr - ideal) / le)[ok] ** 2))),
                       rms_pull_total_err=float(np.sqrt(np.mean(((lr - ideal) / lt)[ok] ** 2))),
                       null_false_total_err=int((off & sigt).sum()),
                       contrast_recovered_total_err=int((on & sigt & (np.sign(lr) == np.sign(ideal))).sum()),
                       amplitude_recovered=float(np.sum((lr * peak)[ok]) / np.sum(peak[ok] ** 2)),
                       ideal_dilution=float(np.sum((ideal * peak)[ok]) / np.sum(peak[ok] ** 2)),
                       contrast_biases=int((on & ok).sum()),
                       contrast_recovered=int((on & sigf & (np.sign(lr) == np.sign(ideal))).sum()),
                       contrast_wrong_sign=int((on & sigf & (np.sign(lr) != np.sign(ideal))).sum()),
                       null_biases=int((off & ok).sum()), null_false=int((off & sigf).sum()),
                       null_false_max_abs=float(np.abs(lr[off & sigf]).max()) if (off & sigf).any() else 0.0)
            curves[k] = (ub, lr, lt, ideal, peak, le)
        out["defects"].append(rec)
    return out, dict(ws=ws, ws_score=ws_score, sg=sg, sgg=sgg, sup=sup, err=err, e_r=e_r, true_c=true_c, det=det, rad=rad, score=de["score"], curves=curves)


def figure(truth, sc, extra):
    fig, ax = plt.subplots(3, 4, figsize=(20, 13.5))
    a = ax[0, 0]
    a.imshow(truth["example"] * 1e9, cmap="viridis"); a.set_title("simulated frame, +1.0 V [nA]", loc="left")
    a.set_xticks([]); a.set_yticks([])
    a = ax[0, 1]
    tr = (truth["drift"] - truth["drift"][0]) * PX
    es = tr + extra["err"]; es = es - (es - tr).mean(0)
    for i, (lab, c) in enumerate((("y", "C0"), ("x", "C1"))):
        a.plot(truth["t"], tr[:, i], c, lw=3, alpha=0.35, label=f"true {lab}")
        a.plot(truth["t"], es[:, i], c, lw=1, label=f"recovered {lab}")
    a.set_xlabel("time [min]"); a.set_ylabel("drift [nm]"); a.legend(fontsize=8)
    a.set_title(f"drift: rms error {sc['drift']['rms_nm']:.2f} nm", loc="left")
    a = ax[0, 2]
    a.imshow(extra["score"], cmap="magma"); a.set_xticks([]); a.set_yticks([])
    for k, c in enumerate(extra["true_c"]):
        a.add_patch(plt.Circle((c[1], c[0]), 2 * DEFECTS[k][2] / PX, fill=False, color="w", ls="--", lw=1))
        a.text(c[1] + 9, c[0] - 9, f"T{k + 1}", color="w", fontsize=9)
    for c, r in zip(extra["det"], extra["rad"]):
        a.add_patch(plt.Circle((c[1], c[0]), r, fill=False, color="c", lw=1.5))
    a.set_title("score map: true (dashed), detected (cyan)", loc="left")
    cells = [ax[0, 3], ax[1, 0], ax[1, 1], ax[1, 2], ax[1, 3]]
    for k, a in enumerate(cells):
        name = DEFECTS[k][0]
        if k in extra["curves"]:
            ub, lr, le, ideal, peak, _ = extra["curves"][k]
            a.plot(ub, peak, "0.6", lw=1, ls=":", label="true, peak")
            a.plot(ub, ideal, "k", lw=1.5, label="true, disk/annulus")
            a.errorbar(ub, lr, le, fmt="o", ms=3, color="C3", lw=1, label="pipeline")
            a.legend(fontsize=8)
        else:
            V = np.linspace(-2, 2, 81)
            a.plot(V, DEFECTS[k][3](V), "0.6", lw=1, ls=":")
            a.text(0.5, 0.5, "not detected", transform=a.transAxes, ha="center")
        a.axhline(0, color="k", lw=0.5); a.set_xlabel("bias [V]"); a.set_ylabel("ln ρ")
        a.set_title(name, loc="left")
    # ---- third row: the three fixes against the truth
    a = ax[2, 0]
    a.imshow(extra["ws_score"], cmap="magma"); a.set_xticks([]); a.set_yticks([])
    for k, c in enumerate(extra["true_c"]):
        a.add_patch(plt.Circle((c[1], c[0]), 2 * DEFECTS[k][2] / PX, fill=False, color="w", ls="--", lw=1))
        a.text(c[1] + 9, c[0] - 9, f"T{k + 1}", color="w", fontsize=9)
    for o in extra["ws"]:
        a.add_patch(plt.Circle(o["centre_px"][::-1], 5, fill=False, color="c", lw=1.5))
    a.set_title("fix 1: threshold per bias window, candidates (cyan)", loc="left")
    a = ax[2, 1]
    e = np.abs(extra["err"]).max(1); t = truth["t"]
    a.plot(t, e, "k", lw=1, label="true error, larger axis")
    a.plot(t, extra["sg"], "C0", lw=1.2, label="1σ, model only")
    a.plot(t, extra["sgg"], "C3", lw=1.5, label="1σ, with held-out gap error")
    a.fill_between(t, 0, e.max(), where=extra["sup"] == 0, color="0.9", lw=0, label="frames without a match")
    a.set_xlabel("time [min]"); a.set_ylabel("drift error [nm]"); a.legend(fontsize=8)
    a.set_title("fix 3: drift error and its estimate", loc="left")
    a = ax[2, 2]
    p0 = np.concatenate([((c[1] - c[3]) / c[5])[np.isfinite(c[1]) & (c[5] > 0)] for c in extra["curves"].values()])
    p1 = np.concatenate([((c[1] - c[3]) / c[2])[np.isfinite(c[1]) & np.isfinite(c[2]) & (c[2] > 0)] for c in extra["curves"].values()])
    bins = np.linspace(-6, 6, 37); x = 0.5 * (bins[1:] + bins[:-1])
    a.hist(np.clip(p0, -6, 6), bins, histtype="step", color="C0", lw=1.2, density=True, label=f"scan bootstrap only (rms {np.sqrt(np.mean(p0 ** 2)):.2f})")
    a.hist(np.clip(p1, -6, 6), bins, histtype="step", color="C3", lw=1.5, density=True, label=f"with texture term (rms {np.sqrt(np.mean(p1 ** 2)):.2f})")
    a.plot(x, np.exp(-x * x / 2) / np.sqrt(2 * np.pi), "k:", lw=1, label="ideal")
    a.set_xlabel("(ln ρ − truth) / error"); a.legend(fontsize=8)
    a.set_title("fix 2: error bars of ln ρ, all found defects", loc="left")
    a = ax[2, 3]; a.axis("off")
    d = sc["drift"]; w = sc["window_search"]
    a.text(0, 0.95, "\n".join([
        f"this series (seed {sc.get('seed', 0)})", "",
        f"default detection: {sc['detection']['found']} of {sc['detection']['n_true']} found, {sc['detection']['false']} false",
        f"window search: {', '.join(w['found'])} found, {w['false']} false",
        f"drift rms error {d['rms_nm']:.2f} nm",
        f"  frames with a match {d['rms_nm_matched']:.2f} nm",
        f"  frames without {d['rms_nm_unmatched']:.2f} nm",
        f"  error / estimate there: {d['rms_z_unmatched']:.1f} -> {d['rms_z_unmatched_gap_sigma']:.1f}",
    ]), va="top", fontsize=11, family="monospace", transform=a.transAxes)
    fig.tight_layout(); fig.savefig(os.path.join(HERE, "figs", "synth.png"), dpi=90, bbox_inches="tight")
    plt.close("all")


def main(n_seeds=3):
    runs = []
    for seed in range(n_seeds):
        print(f"\n== simulated series, seed {seed}")
        truth = make(seed)
        drift.main("S"); track.main("S"); spectro.main("S")
        sc, extra = score(truth)
        sc["seed"] = seed
        runs.append(sc)
        if seed == 0:
            figure(truth, sc, extra)
        plt.close("all")
    for f in glob.glob(os.path.join(HERE, "results", "*_S.*")) + glob.glob(os.path.join(HERE, "figs", "*_S.png")) \
            + glob.glob(os.path.join(HERE, "data", "ds9[12].npz")):
        os.remove(f)                                   # intermediates of the simulated group
    with open(os.path.join(HERE, "results", "synth.json"), "w") as f:
        json.dump(dict(model=__doc__.split("Model")[1].split("python synth.py")[0].strip(), runs=runs), f, indent=1)
    print("\n== summary")
    for sc in runs:
        d = sc["drift"]
        print(f"seed {sc['seed']}: drift rms {d['rms_nm']:.3f} nm (with match {d['rms_nm_matched']:.3f}, without {d['rms_nm_unmatched']:.3f} in {d['frames_without_match']} frames, max {d['max_nm']:.3f}, rms z {d['rms_z']:.2f}); "
              f"found {sc['detection']['found']}/{sc['detection']['n_true']}, false {sc['detection']['false']}")
        print(f"   gap sigma: rms z all {d['rms_z_gap_sigma']:.2f}, match-less {d['rms_z_unmatched']:.2f} -> {d['rms_z_unmatched_gap_sigma']:.2f} "
              f"(sigma {d['claimed_sigma_unmatched_nm']:.3f} -> {d['gap_sigma_unmatched_nm']:.3f} nm); window search {sc['window_search']}")
        for r in sc["defects"]:
            if r["found"]:
                print(f"   {r['defect']:30s} pos {r['position_error_nm']:.2f} nm  r {r['radius_nm']:.2f}  rms {r['rms_vs_ideal']:.3f}"
                      f"  pull {r['rms_pull']:.2f}  amp {r['amplitude_recovered']:.2f} (ideal {r['ideal_dilution']:.2f})"
                      f"  contrast {r['contrast_recovered']}/{r['contrast_biases']} wrong {r['contrast_wrong_sign']}"
                      f"  null false {r['null_false']}/{r['null_biases']} (max |ln rho| {r['null_false_max_abs']:.3f})"
                      f" | total err: pull {r['rms_pull_total_err']:.2f} null false {r['null_false_total_err']} contrast {r['contrast_recovered_total_err']}")
            else:
                print(f"   {r['defect']:30s} not detected (score {r['score_at_true_position']:.1f}, threshold {sc['detection']['score_threshold']:.1f})")


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 3)

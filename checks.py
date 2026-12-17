"""Step 5: three checks on the results (run after track.py and spectro.py for A and B).

1. Robustness of the blind detection in area A: the detection of track.py is repeated with
   other smoothing widths, thresholds and window lengths, and on subsets of the frames (one
   sweep only, one bias polarity only). Reported: number of defects and their distance from
   the baseline positions.
2. Is the defect of area B one of the two in area A? The same similarity test as D0 vs D1
   (ln rho curves, annulus background): correlation, best scale, chi2 for 'identical' and
   for 'scaled'.
3. How much does area B underestimate the contrast? B (10 nm field) lies inside the halo.
   Radial profile of the forward-bias current relative to the ring at R_OUT, for B and for
   D0 in A (same half-width). If they agree, D0's known step from that ring to the far field
   is what B's field of view misses.

4. Is the drift step at the pause between the two sweeps real, and does it matter that the
   smoothness prior runs across it? Compared with the variant in which the prior is cut there.

Usage: python checks.py -> results/checks.json, figs/checks.png
"""
import os, json, itertools, warnings
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import ndimage as ndi
from scipy.stats import chi2 as chi2_dist
from skimage.feature import peak_local_max
from common import load_group, zmap, robust_sigma, HERE, DEFECT_SIGMA_NM
from track import shift_stack, blob_aspect, merge_same_blob, Z_DET, MIN_WINDOWS, MAX_ASPECT, MIN_SEP_NM, WIN
from spectro import FAR_R

SIGMAS = (0.5, 0.8, 1.2, 1.6)        # nm
ZDETS = (4.0, 6.0, 8.0, 12.0)
WINS = (2, 4, 8)
HALO_R = 5.0                         # second peaks within this many radii belong to the same defect
R_OUT = (5.0, 6.0)                   # nm; outer reference ring that still fits into area B
FWD = (1.0, 2.0)                     # V; forward-bias band for the profiles
res = lambda *p: os.path.join(HERE, "results", *p)


def detect(Zal, bias, px, z_det=Z_DET, win=WIN, sel=None, merge=True):
    """The detection of track.py on aligned z-maps; returns the accepted peak positions."""
    idx = np.arange(len(bias)) if sel is None else np.where(sel)[0]
    absZ, b = np.abs(Zal[idx]), bias[idx]
    cover = np.isfinite(Zal).mean(0) > 0.9
    order = np.argsort(b, kind="stable")
    starts = range(0, len(idx) - win + 1, max(win // 2, 1))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        wm = np.array([np.nanmean(absZ[order[k:k + win]], 0) for k in starts])
        score = np.nanmax(wm, 0)
    score[~cover] = np.nan
    thr = np.nanmedian(score) + z_det * robust_sigma(score[np.isfinite(score)])
    cand = peak_local_max(np.nan_to_num(score, nan=0), min_distance=int(MIN_SEP_NM / px),
                          threshold_abs=thr, exclude_border=int(0.5 / px))
    if merge:
        cand = merge_same_blob(score, cand)
    keep = [c for c in cand if (wm[:, c[0], c[1]] > thr).sum() >= MIN_WINDOWS
            and blob_aspect(score, c, 0.5 * score[tuple(c)]) <= MAX_ASPECT]
    margin = [float(score[tuple(c)] / thr) for c in BASE]          # baseline defects: score / threshold
    return np.array(keep, int).reshape(-1, 2), margin


BASE = []      # baseline positions, set in robustness()


def compare(det, base, radii, px):
    """Number found; baseline defects recovered (peak within one radius); other peaks split into
    second peaks on a baseline defect's halo (within HALO_R radii) and peaks elsewhere."""
    pk, margin = det
    hit, off, used = 0, [], np.zeros(len(pk), bool)
    for c, r in zip(base, radii):
        d = np.hypot(*(pk - c).T) if len(pk) else np.array([np.inf])
        if d.min() <= r:
            hit += 1; off.append(float(d.min() * px)); used[np.argmin(d)] = True
    halo = sum(any(np.hypot(*(p - c)) <= HALO_R * r for c, r in zip(base, radii)) for p in pk[~used])
    return dict(n=int(len(pk)), recovered=hit, extra=int(len(pk) - hit), extra_on_halo=int(halo),
                extra_elsewhere=int(len(pk) - hit - halo), score_over_threshold=[round(m, 2) for m in margin],
                max_offset_nm=round(max(off), 2) if off else None)


def robustness():
    d = load_group("A")
    de, dr = np.load(res("defects_A.npz")), np.load(res("drift_A.npz"))
    px, sh, bias = d["px_nm"], dr["shift"], np.round(d["bias"], 1)
    base, radii = de["centres"], de["radii_px"]
    BASE[:] = list(base)
    out = []
    for s in SIGMAS:
        Zal = shift_stack(np.array([zmap(c, px, s) for c in d["cur"]]), sh)
        for zd, w in itertools.product(ZDETS, WINS):
            raw = compare(detect(Zal, bias, px, zd, w, merge=False), base, radii, px)
            out.append(dict(kind="parameters", sigma_nm=s, z_det=zd, win=w, **compare(detect(Zal, bias, px, zd, w), base, radii, px),
                            exact_without_merge=bool(raw["recovered"] == len(base) and raw["extra"] == 0)))
        if s == DEFECT_SIGMA_NM:
            for name, sel in (("down sweep only (DS1)", d["ds"] == 1), ("up sweep only (DS2)", d["ds"] == 2),
                              ("negative bias only", bias < -0.05), ("positive bias only", bias > 0.05),
                              ("first scan of each bias only", np.r_[True, np.diff(bias) != 0]),
                              ("|V| <= 1 V only", np.abs(bias) <= 1.0)):
                out.append(dict(kind="subset", subset=name, n_frames=int(sel.sum()), **compare(detect(Zal, bias, px, sel=sel), base, radii, px)))
        print(f"  sigma {s} nm done")
    par = [o for o in out if o["kind"] == "parameters"]
    ok = [o for o in par if o["recovered"] == len(base) and o["extra"] == 0]
    summ = dict(n_parameter_sets=len(par), exactly_the_two_defects=len(ok),
                exactly_the_two_defects_without_merge=sum(o["exact_without_merge"] for o in par),
                exactly_two_at_threshold_le_6=sum(o in ok for o in par if o["z_det"] <= 6),
                n_sets_threshold_le_6=sum(o["z_det"] <= 6 for o in par),
                sets_with_peak_on_halo=sum(o["extra_on_halo"] > 0 for o in par),
                sets_with_peak_elsewhere=sum(o["extra_elsewhere"] > 0 for o in par),
                both_recovered=sum(o["recovered"] == len(base) for o in par),
                both_recovered_nothing_elsewhere=sum(o["recovered"] == len(base) and o["extra_elsewhere"] == 0 for o in par),
                D0_always_found=all(o["score_over_threshold"][0] > 1 for o in par),
                D1_min_score_over_threshold=min(o["score_over_threshold"][1] for o in par),
                max_offset_nm=max(o["max_offset_nm"] for o in par if o["max_offset_nm"] is not None),
                failures=[{k: o[k] for k in ("sigma_nm", "z_det", "win", "n", "recovered", "extra_on_halo", "extra_elsewhere", "score_over_threshold")} for o in par if o not in ok],
                subsets=[{k: v for k, v in o.items() if k != "kind"} for o in out if o["kind"] == "subset"])
    print(f"  parameters: {len(ok)}/{len(par)} give exactly D0 and D1; both recovered in {summ['both_recovered']}, "
          f"with nothing elsewhere in {summ['both_recovered_nothing_elsewhere']}; "
          f"max offset {summ['max_offset_nm']} nm")
    for o in summ["subsets"]:
        print("  subset:", o)
    return summ, par


def similarity():
    a, b = np.load(res("spectro_A.npz")), np.load(res("spectro_B.npz"))
    out = {}
    for k in (0, 1):
        x, ex, y, ey = a[f"D{k}_lnrho"], a[f"D{k}_lnrho_err"], b["D0_lnrho"], b["D0_lnrho_err"]
        m = np.isfinite(x) & np.isfinite(y) & (ex > 0) & (ey > 0)
        s = float(np.sum(x[m] * y[m]) / np.sum(x[m] ** 2))                 # B ~ s * D_k
        c_id = float(np.sum((y[m] - x[m]) ** 2 / (ex[m] ** 2 + ey[m] ** 2)))
        c_sc = float(np.sum((y[m] - s * x[m]) ** 2 / ((s * ex[m]) ** 2 + ey[m] ** 2)))
        n = int(m.sum())
        out[f"B-D{k}"] = dict(n_bias=n, corr=round(float(np.corrcoef(x[m], y[m])[0, 1]), 3), scale=round(s, 2),
                              chi2_identical=round(c_id, 1), p_identical=float(f"{chi2_dist.sf(c_id, n):.2g}"),
                              chi2_scaled=round(c_sc, 1), p_scaled=float(f"{chi2_dist.sf(c_sc, n - 1):.2g}"))
        print(f"  B vs D{k}:", out[f"B-D{k}"])
    return out, (a, b)


def aligned_current(g):
    """Aligned, lightly smoothed, offset-corrected current, averaged per bias: (ub, cube, px)."""
    d = load_group(g)
    de, dr = np.load(res(f"defects_{g}.npz")), np.load(res(f"drift_{g}.npz"))
    for j, dsn in enumerate(np.unique(d["ds"])):
        d["cur"][d["ds"] == dsn] -= de["offsets_A"][j]
    px, bias = d["px_nm"], np.round(d["bias"], 1)
    S = np.array([ndi.shift(ndi.gaussian_filter(c.mean(0), 0.3 / px), s, order=1, mode="constant", cval=np.nan)
                  for c, s in zip(d["cur"], dr["shift"])])
    ub = np.unique(bias)
    cnt = np.array([np.isfinite(S[bias == b]).sum(0) for b in ub])
    Sc = np.array([np.nansum(S[bias == b], 0) for b in ub]) / np.maximum(cnt, 1)
    Sc[cnt == 0] = np.nan
    return ub, Sc, px, de


def profile(ub, Sc, px, c, others=()):
    """ln(I(r)/I(R_OUT ring)) at forward bias in 1 nm rings, mean and scatter over biases; plus,
    where the frame has one, ln(I(R_OUT ring)/I_far)."""
    yy, xx = np.indices(Sc.shape[1:])
    rr = np.hypot(yy - c[0], xx - c[1]) * px
    okm = np.ones(rr.shape, bool)
    for c2, r2 in others:
        okm &= np.hypot(yy - c2[0], xx - c2[1]) >= FAR_R * r2
    sel = np.where((ub >= FWD[0] - 0.01) & (ub <= FWD[1] + 0.01))[0]
    ring = lambda i, lo, hi: np.nanmedian(Sc[i][(rr >= lo) & (rr < hi) & okm])
    rb = np.arange(0, R_OUT[0], 1.0)
    P = np.array([[np.log(ring(i, a, a + 1) / ring(i, *R_OUT)) for a in rb] for i in sel])
    return rb + 0.5, P.mean(0), P.std(0, ddof=1) / np.sqrt(len(sel)), sel, ring, rr, okm


def halo():
    ubA, ScA, pxA, deA = aligned_current("A")
    ubB, ScB, pxB, deB = aligned_current("B")
    cA, rA = deA["centres"][0], deA["radii_px"][0]
    other = [(deA["centres"][1], deA["radii_px"][1])]
    r, pA, eA, selA, ringA, rrA, okA = profile(ubA, ScA, pxA, cA, other)
    _, pB, eB, _, _, _, _ = profile(ubB, ScB, pxB, deB["centres"][0])
    c1, r1 = deA["centres"][1], deA["radii_px"][1]
    _, p1, e1, _, ring1, rr1, ok1 = profile(ubA, ScA, pxA, c1, [(cA, rA)])
    far1 = ok1 & (rr1 >= FAR_R * r1 * pxA)
    step1 = np.array([np.log(ring1(i, *R_OUT) / np.nanmedian(ScA[i][far1])) for i in selA])
    step1_m, step1_e = float(step1.mean()), float(step1.std(ddof=1) / np.sqrt(len(step1)))
    # D0: step from the R_OUT ring to the far field (>= FAR_R radii from both defects)
    far = okA & (rrA >= FAR_R * rA * pxA)
    step = np.array([np.log(ringA(i, *R_OUT) / np.nanmedian(ScA[i][far])) for i in selA])
    step_m, step_e = float(step.mean()), float(step.std(ddof=1) / np.sqrt(len(step)))
    diff = pB - pA
    out = dict(band_V=list(FWD), ring_nm=list(R_OUT), r_nm=r.tolist(),
               profile_D0=[round(float(v), 3) for v in pA], profile_B=[round(float(v), 3) for v in pB],
               profile_D1=[round(float(v), 3) for v in p1],
               rms_difference_B_D0=round(float(np.sqrt(np.mean(diff ** 2))), 3),
               rms_difference_B_D1=round(float(np.sqrt(np.mean((pB - p1) ** 2))), 3),
               core_vs_ring=dict(D0=[round(float(pA[0]), 3), round(float(eA[0]), 3)], B=[round(float(pB[0]), 3), round(float(eB[0]), 3)]),
               D0_ring_vs_far=[round(step_m, 3), round(step_e, 3)],
               D1_ring_vs_far=[round(step1_m, 3), round(step1_e, 3)],
               B_core_pct=dict(vs_ring_inside_frame=round(100 * float(np.expm1(pB[0])), 1),
                               vs_far_if_halo_like_D1=round(100 * float(np.expm1(pB[0] + step1_m)), 1),
                               vs_far_if_halo_like_D0=round(100 * float(np.expm1(pB[0] + step_m)), 1)))
    print("  halo:", {k: v for k, v in out.items() if k not in ("r_nm",)})
    return out, (r, pA, eA, pB, eB, p1, e1)


def drift_step():
    """Step of the drift at pauses of the acquisition (dataset boundaries): default solution vs the
    variant with the smoothness prior cut there (drift.py g cut), and the directly matched step."""
    out = {}
    for g in "AB":
        if not os.path.exists(res(f"drift_{g}_cut.npz")):
            continue
        a, c = np.load(res(f"drift_{g}.npz")), np.load(res(f"drift_{g}_cut.npz"))
        px, t = float(a["px_nm"]), a["t_min"]
        k = int(a["pauses"][0])
        d = (c["shift"] - c["shift"][int(c["ref_frame"])]) - (a["shift"] - a["shift"][int(a["ref_frame"])])
        dist = np.hypot(*d.T) * px
        m = a["rel_across_pauses"]
        direct = m[(m[:, 0] == k) & (m[:, 1] == k + 1)]
        step = lambda z: (z["shift"][k + 1] - z["shift"][k]) * px
        rate = np.hypot(*np.ptp(a["shift"], 0)) * px / t[-1]
        out[g] = dict(pause_after_frame=k, pause_min=round(float(t[k + 1] - t[k]), 2), usual_step_min=round(float(np.median(np.diff(t))), 2),
                      step_nm_default=[round(float(v), 3) for v in step(a)], step_nm_prior_cut=[round(float(v), 3) for v in step(c)],
                      step_nm_direct_match=[round(float(v) * px, 3) for v in direct[0, 2:]] if len(direct) else None,
                      n_matches_across_pause=int(len(m)), step_size_nm=round(float(np.hypot(*step(a))), 3),
                      mean_drift_rate_nm_per_min=round(float(rate), 3),
                      rate_during_pause_nm_per_min=round(float(np.hypot(*step(a)) / (t[k + 1] - t[k])), 3),
                      position_change_by_cut_nm=dict(max=round(float(dist.max()), 3), median=round(float(np.median(dist)), 4),
                                                     n_frames_above_0p1nm=int((dist > 0.1).sum()),
                                                     max_drift_sigma_nm=round(float(np.nanmax(np.sqrt(2) * a["sigma_gap"] * px)), 3)),
                      cv_rms_nm=dict(default=round(float(a["cv"][:, 1].min()), 3), prior_cut=round(float(c["cv"][:, 1].min()), 3)))
        print(f"  {g}:", out[g])
    return out


def reverse_edge():
    """Peak or onset below -1.7 V? What the sweep (ending at -2.0 V) can say: is ln rho still
    accelerating at its last points? Second difference at -1.9 V (independent scans per bias, so
    the errors add in quadrature), the increments per 0.1 V, and the e-folding bias of ln rho."""
    out = {}
    for name, f, k in (("A D0 annulus", "spectro_A.npz", 0), ("A D1 annulus", "spectro_A.npz", 1),
                       ("A D0 far field", "spectro_A_far.npz", 0), ("A D1 far field", "spectro_A_far.npz", 1),
                       ("B annulus", "spectro_B.npz", 0)):
        z = np.load(res(f)); ub = np.round(z["bias"], 1)
        y, e = z[f"D{k}_lnrho"], z[f"D{k}_lnrho_err"]
        i = [int(np.where(ub == v)[0][0]) for v in (-2.0, -1.9, -1.8, -1.7, -1.6)]
        curv = y[i[0]] - 2 * y[i[1]] + y[i[2]]
        ecurv = np.sqrt(e[i[0]] ** 2 + 4 * e[i[1]] ** 2 + e[i[2]] ** 2)
        inc = [float(y[i[j]] - y[i[j + 1]]) for j in range(4)]                 # towards -2 V first
        m = [j for j in i[:4] if y[j] > 0]
        efold = float(-1 / np.polyfit(ub[m], np.log(y[m]), 1)[0]) if len(m) >= 3 else None
        out[name] = dict(lnrho={f"{ub[j]:+.1f}": [round(float(y[j]), 3), round(float(e[j]), 3)] for j in i},
                         increment_per_0p1V_from_m2p0=[round(v, 3) for v in inc],
                         second_difference_at_m1p9=[round(float(curv), 3), round(float(ecurv), 3)],
                         curvature_over_error=round(float(curv / ecurv), 1),
                         efolding_bias_V=round(efold, 3) if efold else None)
        print(f"  {name}: increments {out[name]['increment_per_0p1V_from_m2p0']}  curvature {curv:+.3f} ± {ecurv:.3f}  e-fold {efold}")
    return out


def main():
    print("1. robustness of the detection (area A)")
    rob, par = robustness()
    print("2. is B's defect one of A's?")
    sim, (a, b) = similarity()
    print("3. halo: what area B misses")
    hal, (r, pA, eA, pB, eB, p1, e1) = halo()
    print("4. drift step at the pause between the two sweeps")
    dstep = drift_step()
    print("5. reverse-bias edge: is the excess still accelerating at -2 V?")
    edge = reverse_edge()
    with open(res("checks.json"), "w") as f:
        json.dump(dict(robustness=rob, similarity_B_vs_A=sim, halo_area_B=hal, drift_step_at_pause=dstep, reverse_bias_edge=edge), f, indent=1)

    fig, ax = plt.subplots(1, 3, figsize=(16, 4.4))
    grid = np.array([[np.mean([(o["recovered"] == 2 and o["extra"] == 0) for o in par if o["sigma_nm"] == s and o["z_det"] == zd])
                      for zd in ZDETS] for s in SIGMAS])
    im = ax[0].imshow(grid, cmap="RdYlGn", vmin=0, vmax=1, aspect="auto")
    for i, j in itertools.product(range(len(SIGMAS)), range(len(ZDETS))):
        ns = sorted({o["n"] for o in par if o["sigma_nm"] == SIGMAS[i] and o["z_det"] == ZDETS[j]})
        ax[0].text(j, i, "n = " + ",".join(map(str, ns)), ha="center", va="center", fontsize=8)
    ax[0].set_xticks(range(len(ZDETS)), [f"{z:g}" for z in ZDETS]); ax[0].set_yticks(range(len(SIGMAS)), [f"{s:g}" for s in SIGMAS])
    ax[0].set_xlabel("detection threshold [robust σ]"); ax[0].set_ylabel("smoothing width [nm]")
    ax[0].set_title(f"defects found in area A (window lengths {WINS}); green = exactly D0 and D1", fontsize=9)
    ub = a["bias"]
    for k, col in ((0, "C0"), (1, "C3")):
        ax[1].errorbar(ub, a[f"D{k}_lnrho"], a[f"D{k}_lnrho_err"], fmt="-o", ms=3, lw=1, color=col, label=f"A D{k}")
    ax[1].errorbar(b["bias"], b["D0_lnrho"], b["D0_lnrho_err"], fmt="-s", ms=3, lw=1, color="k", mfc="none", label="B")
    ax[1].axhline(0, color="gray", lw=0.5); ax[1].set_xlabel("sample bias [V]"); ax[1].set_ylabel("ln(I_def/I_bg), annulus")
    ax[1].legend(fontsize=8); ax[1].set_title("B's defect against the two of A", fontsize=9)
    ax[2].errorbar(r, pA, eA, fmt="-o", ms=3, label="A D0"); ax[2].errorbar(r, p1, e1, fmt="-o", ms=3, color="C3", label="A D1"); ax[2].errorbar(r, pB, eB, fmt="-s", ms=3, color="k", mfc="none", label="B")
    ax[2].axhline(hal["D0_ring_vs_far"][0] * -1, color="C0", ls=":", lw=1, label="far field of D0")
    ax[2].axhline(0, color="gray", lw=0.5); ax[2].set_xlabel("distance from centre [nm]")
    ax[2].set_ylabel(f"ln(I(r)/I({R_OUT[0]:g}–{R_OUT[1]:g} nm ring))"); ax[2].legend(fontsize=8)
    ax[2].set_title(f"forward bias ({FWD[0]:g}…{FWD[1]:g} V): profile inside B's field of view", fontsize=9)
    fig.tight_layout(); fig.savefig(os.path.join(HERE, "figs", "checks.png"), dpi=90)


if __name__ == "__main__":
    main()

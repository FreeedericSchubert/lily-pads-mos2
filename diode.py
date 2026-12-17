"""Step 6: diode reading of the forward-bias I-V (sample bias > 0), defect vs background.

Model (thermionic-emission diode with a series resistance), for I >> I0:
    V = n kT/q * ln(I/I0) + Rs * I
which is linear in (ln I, 1, I): one least-squares fit per curve gives the ideality n, the
saturation current I0 and the series resistance Rs. Curves: defect disk, annulus, far field
(area A), for the down sweep and the up sweep separately (the tip state differs between them).

Tip-independent part: in the exponential regime (Rs*I small) the per-scan ratio rho = I_def/I_bg is
    ln rho = ln(I0_def/I0_bg) + (1/n_def - 1/n_bg) * qV/kT.
A line fitted to ln rho(V) in EXP_WIN gives, without any absolute current,
    apparent barrier difference  dPhi = -kT * ln rho   (same contact area and Richardson constant assumed)
    ideality difference          d(1/n) = slope * kT/q.
Errors: bootstrap over scans. T = 295 K is assumed (not in the metadata).

Usage: python diode.py A|B -> results/diode_{g}.json, figs/diode_{g}.png
"""
import os, sys, json
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from common import HERE

KT = 8.617e-5 * 295            # eV
FIT_WIN = (0.3, 1.9)           # V; full fit. +2.0 V is left out: the first scans of the series, current below the 1.9 V value
ALT_WINS = ((0.5, 0.9), (0.8, 1.2), (0.5, 1.5))   # sensitivity of the ratio fit to the window
EXP_WIN = (0.5, 1.2)           # V; exponential regime for the ratio fit
I_MIN = 5e-12                  # A
N_BOOT = 2000
res = lambda *p: os.path.join(HERE, "results", *p)


def fit_curve(V, I):
    """V = a ln I + b + Rs I  ->  n, I0 [A], Rs [Ohm], rms residual [V]."""
    m = (V >= FIT_WIN[0] - 0.01) & (V <= FIT_WIN[1] + 0.01) & np.isfinite(I) & (I > I_MIN)
    if m.sum() < 6:
        return [np.nan] * 4
    A = np.column_stack([np.log(I[m]), np.ones(m.sum()), I[m]])
    (a, b, rs), *_ = np.linalg.lstsq(A, V[m], rcond=None)
    return [a / KT, float(np.exp(-b / a)), rs, float(np.sqrt(np.mean((A @ [a, b, rs] - V[m]) ** 2)))]


def main(g):
    rng = np.random.default_rng(0)
    de = np.load(res(f"defects_{g}.npz"))
    bias, ds = np.round(de["bias"], 1), de["ds"]
    ub = np.unique(bias)
    far_p = res(f"spectro_{g}_far.npz")
    I_far = np.load(far_p)["I_far"] if os.path.exists(far_p) else None
    nd = len(de["centres"])
    out = []
    fig, ax = plt.subplots(nd, 3, figsize=(17, 4.4 * nd), squeeze=False)
    for k in range(nd):
        cur = {"defect": np.nanmean(de["I_def"][k], 1), "annulus": np.nanmean(de["I_bg"][k], 1)}
        if I_far is not None:
            cur["far field"] = np.nanmean(I_far[k], 1)
        idx = {(s, b): np.where((ds == s) & (bias == b) & np.isfinite(cur["defect"]))[0] for s in np.unique(ds) for b in ub}

        def curves(pick):
            """Per sweep and region: mean current per bias."""
            return {(s, r): np.array([c[pick[(s, b)]].mean() if len(pick[(s, b)]) else np.nan for b in ub])
                    for s in np.unique(ds) for r, c in cur.items()}

        def ratio_fit(pick, bg, win=EXP_WIN):
            V, y = [], []
            for (s, b), i in pick.items():
                if win[0] - 0.01 <= b <= win[1] + 0.01:
                    for j in i:
                        if cur["defect"][j] > I_MIN and cur[bg][j] > I_MIN:
                            V.append(b); y.append(np.log(cur["defect"][j] / cur[bg][j]))
            V, y = np.array(V), np.array(y)
            sl, ic = np.polyfit(V - np.mean(win), y, 1)
            return -KT * ic * 1e3, sl * KT, float(np.std(y - np.polyval([sl, ic], V - np.mean(win))))   # meV, d(1/n), scatter

        best = curves(idx)
        pars = {key: fit_curve(ub, c) for key, c in best.items()}
        bgs = [r for r in cur if r != "defect"]
        rat = {bg: ratio_fit(idx, bg) for bg in bgs}
        bp = {key: [] for key in pars}; br = {bg: [] for bg in bgs}
        for _ in range(N_BOOT):
            pick = {key: (rng.choice(i, len(i)) if len(i) else i) for key, i in idx.items()}
            c = curves(pick)
            for key in pars:
                bp[key].append(fit_curve(ub, c[key]))
            for bg in bgs:
                br[bg].append(ratio_fit(pick, bg)[:2])
        perr = {key: np.nanstd(np.array(v, float), 0) for key, v in bp.items()}
        rerr = {bg: np.std(np.array(v), 0) for bg, v in br.items()}

        rec = dict(defect=f"D{k}", T_K=295, fit_window_V=list(FIT_WIN), exp_window_V=list(EXP_WIN), sweeps={}, ratio={})
        for (s, r), p in pars.items():
            e = perr[(s, r)]
            rec["sweeps"].setdefault(f"DS{s}", {})[r] = dict(n=[round(p[0], 2), round(e[0], 2)], I0_fA=[round(p[1] * 1e15, 2), round(e[1] * 1e15, 2)],
                                                            Rs_MOhm=[round(p[2] / 1e6, 1), round(e[2] / 1e6, 1)], rms_V=round(p[3], 3))
        for bg in bgs:
            alt = [ratio_fit(idx, bg, w)[0] for w in ALT_WINS]
            rec["ratio"][bg] = dict(dPhi_meV=[round(float(rat[bg][0]), 1), round(float(rerr[bg][0]), 1)],
                                    dPhi_meV_other_windows={f"{w[0]}-{w[1]} V": round(float(v), 1) for w, v in zip(ALT_WINS, alt)},
                                    d_inv_n=[round(float(rat[bg][1]), 4), round(float(rerr[bg][1]), 4)], scatter_lnrho=round(rat[bg][2], 3))
            # the same shift expressed in bias: dV = n_bg * dPhi (n from the background fits, mean of both sweeps)
            nbg = np.nanmean([pars[(s, bg)][0] for s in np.unique(ds)])
            rec["ratio"][bg]["n_bg_mean"] = round(float(nbg), 2)
            rec["ratio"][bg]["equivalent_bias_shift_V"] = round(float(nbg * rat[bg][0] / 1e3), 3)
        # series resistance, defect relative to background, per sweep
        rec["Rs_ratio_defect_over_bg"] = {f"DS{s}": {bg: round(float(pars[(s, 'defect')][2] / pars[(s, bg)][2]), 2) for bg in bgs} for s in np.unique(ds)}
        rec["n_difference_defect_minus_bg"] = {f"DS{s}": {bg: round(float(pars[(s, 'defect')][0] - pars[(s, bg)][0]), 2) for bg in bgs} for s in np.unique(ds)}
        out.append(rec)
        print(f"D{k}")
        for sname, d in rec["sweeps"].items():
            for r, v in d.items():
                print(f"   {sname} {r:9s} n {v['n'][0]:5.2f} ± {v['n'][1]:.2f}   I0 {v['I0_fA'][0]:8.2f} ± {v['I0_fA'][1]:.2f} fA   "
                      f"Rs {v['Rs_MOhm'][0]:6.1f} ± {v['Rs_MOhm'][1]:.1f} MΩ   rms {v['rms_V']:.3f} V")
        print("   ratio fit:", rec["ratio"]); print("   Rs ratio:", rec["Rs_ratio_defect_over_bg"], " dn:", rec["n_difference_defect_minus_bg"])

        cols = {"defect": "C0", "annulus": "C1", "far field": "C2"}
        a = ax[k, 0]
        for (s, r), c in best.items():
            p = pars[(s, r)]
            m = c > I_MIN
            a.semilogy(ub[m], c[m] * 1e9, "o" if s == np.unique(ds)[0] else "s", ms=4, color=cols[r], mfc="none" if r != "defect" else cols[r],
                       label=f"{r}, DS{s}")
            if np.isfinite(p[0]):
                Ig = np.logspace(np.log10(max(c[m].min(), I_MIN)), np.log10(np.nanmax(c)), 200)
                Vg = p[0] * KT * np.log(Ig / p[1]) + p[2] * Ig
                a.semilogy(Vg, Ig * 1e9, "-", lw=0.8, color=cols[r])
        a.set_xlim(0.2, 2.05); a.set_xlabel("sample bias [V]"); a.set_ylabel("I [nA]"); a.legend(fontsize=6, ncol=2)
        a.set_title(f"D{k}: forward I–V and diode fits (line), V = n·kT·ln(I/I0) + Rs·I", fontsize=9)
        a = ax[k, 1]
        for bg in bgs:
            V, y = [], []
            for (s, b), i in idx.items():
                for j in i:
                    if b > 0.25 and cur["defect"][j] > I_MIN and cur[bg][j] > I_MIN:
                        V.append(b); y.append(np.log(cur["defect"][j] / cur[bg][j]))
            a.plot(V, y, ".", color=cols[bg], ms=5, label=f"vs {bg}")
            vv = np.array(EXP_WIN)
            a.plot(vv, -rat[bg][0] / 1e3 / KT + rat[bg][1] / KT * (vv - vv.mean()), "-", color=cols[bg], lw=2)
        a.axvspan(*EXP_WIN, color="gray", alpha=0.12, lw=0); a.axhline(0, color="gray", lw=0.5)
        a.set_xlabel("sample bias [V]"); a.set_ylabel("ln(I_def/I_bg), per scan"); a.legend(fontsize=7)
        a.set_title("ratio fit in the exponential window (grey)", fontsize=9)
        a = ax[k, 2]
        names = [f"DS{s}\n{r}" for (s, r) in pars]
        x = np.arange(len(names))
        a.bar(x - 0.2, [p[0] for p in pars.values()], 0.4, yerr=[perr[key][0] for key in pars], color=[cols[r] for (_, r) in pars], label="ideality n")
        a.set_ylabel("ideality n"); a.set_xticks(x, names, fontsize=6)
        a2 = a.twinx()
        a2.bar(x + 0.2, [p[2] / 1e6 for p in pars.values()], 0.4, yerr=[perr[key][2] / 1e6 for key in pars], color=[cols[r] for (_, r) in pars], alpha=0.45, hatch="//")
        a2.set_ylabel("series resistance Rs [MΩ] (hatched)")
        a.set_title("fit parameters per sweep and region", fontsize=9)
    fig.tight_layout(); fig.savefig(os.path.join(HERE, "figs", f"diode_{g}.png"), dpi=90)
    with open(res(f"diode_{g}.json"), "w") as f:
        json.dump(out, f, indent=1)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "A")

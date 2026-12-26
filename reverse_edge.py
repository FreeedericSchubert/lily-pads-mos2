"""Reverse-bias edge: does the excess current of a defect below -1.7 V have a bias dependence of its own?

checks.py (part 5) looks at ln rho = ln(I_def/I_bg). That quantity is diluted by the plateau, a current
of 30-50 pA that does not depend on position (limited outside the tip-sample junction). If
    I_def = I_common + k * I_loc(V),   I_bg = I_common + I_loc(V),
ln rho grows with |V| even for a constant k. So here I_def is regressed on I_bg, scan by scan, with a
free offset per sweep (absorbs the plateau, no plateau value is needed):
    I_def = a_s + k_s * I_bg                    constant factor: the defect scales the local turn-on
    I_def = a_s + k_s * I_bg + c_s * I_bg^2     c > 0 (own later onset) / c < 0 (levels off, a peak)
The two sweeps are fitted separately: the tip state changes between them.
Checks: the same fit at defect-free positions (area A), and injected onsets / peaks (power).
Second test, in absolute terms: increments of the excess dI = I_def - I_bg per 0.1 V. A dI/dV peak
inside the sweep needs the increments to fall again before -2.0 V.

Usage: python reverse_edge.py -> results/reverse_edge.json, figs/reverse_edge.png
"""
import os, json
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats
from common import load_group, HERE
from track import disk_annulus
from spectro import far_field_currents, FAR_R

V_RANGE = (-2.0, -1.5)
REL = 0.05          # relative scan-to-scan error, floor of the weights (scatter rescales the errors)
N_POS = 80
res = lambda f: os.path.join(HERE, "results", f)


def wfit(x, y, deg):
    """Weighted polynomial fit; errors scaled by the residual scatter (t statistics)."""
    x0 = x.min(); u = (x - x0) / np.ptp(x)
    w = 1 / np.hypot(0.5, REL * (y - y.min()))           # 0.5 pA: scatter of the plateau difference
    A = np.vander(u, deg + 1, increasing=True)
    C = np.linalg.inv((A * w[:, None] ** 2).T @ A)
    p = C @ ((A * w[:, None] ** 2).T @ y)
    dof = len(x) - deg - 1
    s2 = float(np.sum((w * (y - A @ p)) ** 2) / dof)
    return p, np.sqrt(np.diag(C) * s2), np.ptp(x), dof, s2


def one(x, y):
    """k and curvature t value for one sweep."""
    p, e, span, dof, s2 = wfit(x, y, 1)
    q, f, _, dof2, _ = wfit(x, y, 2)
    t = q[2] / f[2]
    return dict(k=float(p[1] / span), k_err=float(e[1] / span), curv_t=float(t),
                curv_p=float(2 * stats.t.sf(abs(t), dof2)), chi2_red=float(s2), offset=float(p[0] - p[1] / span * x.min()))


def combine_t(ts, dof=9):
    """Stouffer sum of the two sweeps' curvature t values, as a z score."""
    z = [np.sign(t) * stats.norm.isf(stats.t.sf(abs(t), dof)) for t in ts]
    return float(np.sum(z) / np.sqrt(len(z)))


def null_positions(z, sh, cur, ds, use, seed=3):
    """The same fit at N_POS defect-free disks of the size of each defect (area A)."""
    H, W = cur.shape[-2:]; yy, xx = np.indices((H, W)); rng = np.random.default_rng(seed)
    out = []
    for r in z["radii_px"]:
        m = 2.5 * r + np.abs(sh).max() + 1
        rc = np.column_stack([rng.uniform(m, H - m, 8000), rng.uniform(m, W - m, 8000)])
        ok = np.ones(len(rc), bool)
        for c2, r2 in zip(z["centres"], z["radii_px"]):
            ok &= np.hypot(*(rc - c2).T) >= FAR_R * r2 + 2.5 * r
        for c in rc[ok][:N_POS]:
            v = np.array([disk_annulus(cur[i], c - sh[i], r, [], yy, xx) for i in np.where(use)[0]]) * -1e12
            f = [one(v[ds[use] == s, 1], v[ds[use] == s, 0]) for s in np.unique(ds)]
            out.append([f[0]["k"], f[1]["k"], combine_t([a["curv_t"] for a in f])])
    return np.array(out)


def main():
    out, plot = {}, []
    for g in "AB":
        z = np.load(res(f"defects_{g}.npz")); b = np.round(z["bias"], 1); ds = z["ds"]
        use = (b >= V_RANGE[0]) & (b <= V_RANGE[1])
        bgs = {"annulus": z["I_bg"]}
        if g == "A":
            bgs["far"] = far_field_currents(g, z)
        for k in range(len(z["centres"])):
            D = -1e12 * np.nanmean(z["I_def"][k], 1)
            for nm, B in bgs.items():
                B = -1e12 * np.nanmean(B[k], 1); name = f"{g} D{k} {nm}"; r = {}
                for s in np.unique(ds):
                    m = use & (ds == s); f = one(B[m], D[m])
                    V = np.unique(b[m]); dI = np.array([(D - B)[m & (b == v)].mean() for v in V])
                    pair = np.array([np.ptp((D - B)[m & (b == v)]) / 2 for v in V])   # standard error of a pair mean
                    inc = -np.diff(dI)                                             # inc[0]: -1.9 -> -2.0 V
                    f.update(bg_pA=[round(float(B[m].min()), 1), round(float(B[m].max()), 1)],
                             excess_pA={f"{v:+.1f}": [round(float(a), 2), round(float(e), 2)] for v, a, e in zip(V, dI, pair)},
                             increments_pA_from_m2p0=[round(float(a), 2) for a in inc])
                    r[f"DS{s}"] = {q: (round(v, 4) if isinstance(v, float) else v) for q, v in f.items()}
                    plot.append((name, int(s), B[m], D[m], b[m], f))
                r["curvature_z_both_sweeps"] = round(combine_t([r[q]["curv_t"] for q in list(r)]), 2)
                out[name] = r
                print(name, "| k", [f"{v['k']:.2f}±{v['k_err']:.2f}" for q, v in r.items() if q[:2] == "DS"], "| curv t",
                      [f"{v['curv_t']:+.1f}" for q, v in r.items() if q[:2] == "DS"], "z", r["curvature_z_both_sweeps"],
                      "| chi2r", [round(v["chi2_red"], 2) for q, v in r.items() if q[:2] == "DS"],
                      "| increments", [v["increments_pA_from_m2p0"] for q, v in r.items() if q[:2] == "DS"])
        if g == "A":
            d = load_group(g)
            for j, q in enumerate(np.unique(d["ds"])):
                d["cur"][d["ds"] == q] -= z["offsets_A"][j]
            sh = np.load(res("drift_A.npz"))["shift"]
            N = null_positions(z, sh, d["cur"].mean(1), ds, use)
            nz = float(np.quantile(np.abs(N[:, 2]), 0.95))
            out["null_defect_free_A"] = dict(n=len(N), k_mean=[round(float(v), 3) for v in N[:, :2].mean(0)],
                                             k_sd=[round(float(v), 3) for v in N[:, :2].std(0, ddof=1)],
                                             curvature_z_mean=round(float(N[:, 2].mean()), 2), curvature_z_sd=round(float(N[:, 2].std(ddof=1)), 2),
                                             curvature_abs_z_95pct=round(nz, 2))
            print("null:", out["null_defect_free_A"])
            # power: replace D0's excess by an own onset / peak in bias, real I_bg and real residuals kept
            rng = np.random.default_rng(0); B = -1e12 * np.nanmean(z["I_bg"][0], 1); D = -1e12 * np.nanmean(z["I_def"][0], 1)
            fits = {s: one(B[use & (ds == s)], D[use & (ds == s)]) for s in np.unique(ds)}
            def power(factor):
                hit, zs = 0, []
                for _ in range(400):
                    ts = []
                    for s in np.unique(ds):
                        m = use & (ds == s); f = fits[s]; loc = B[m] - B[use & (ds == s) & (b == -1.5)].mean()
                        resid = D[m] - f["offset"] - f["k"] * B[m]
                        scale = np.hypot(0.5, REL * (D[m] - D[m].min()))
                        y = B[m] + (f["k"] - 1) * loc * factor(b[m]) + rng.choice(resid / scale, m.sum()) * scale
                        ts.append(one(B[m], y)["curv_t"])
                    zc = combine_t(ts); zs.append(zc); hit += abs(zc) > max(nz, 1.96)
                return dict(detected=round(hit / 400, 2), median_z=round(float(np.median(zs)), 1))
            out["power_D0_annulus"] = dict(
                constant_factor=power(lambda v: np.ones_like(v)),
                **{f"own onset at {v0:+.2f} V": power(lambda v, v0=v0: 1 / (1 + np.exp((v - v0) / 0.03))) for v0 in (-1.75, -1.85, -1.95)},
                **{f"level peak at {v0:+.2f} V, sigma 0.1 V": power(lambda v, v0=v0: np.exp(-(v - v0) ** 2 / 0.02)) for v0 in (-1.7, -1.8, -1.9, -2.0)})
            for q, v in out["power_D0_annulus"].items(): print("  power", q, v)
    json.dump(out, open(res("reverse_edge.json"), "w"), indent=1)

    names = ["A D0 annulus", "A D1 annulus", "B D0 annulus"]
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.4))
    for a, nm in zip(ax, names):
        for (n, s, x, y, bb, f), col in zip([p for p in plot if p[0] == nm], ("C0", "C3")):
            a.plot(x, y, "o", color=col, ms=5, label=f"DS{s}: k = {f['k']:.2f} ± {f['k_err']:.2f}")
            u = np.array([x.min(), x.max()]); a.plot(u, f["offset"] + f["k"] * u, color=col, lw=1)
        lim = a.get_xlim(); a.plot(lim, lim, "k:", lw=0.8, label="no defect (k = 1)"); a.set_xlim(lim)
        a.set_title(f"{nm}, −1.5 … −2.0 V", fontsize=10); a.set_xlabel("|I| background [pA]"); a.set_ylabel("|I| defect [pA]"); a.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(os.path.join(HERE, "figs", "reverse_edge.png"), dpi=90)


if __name__ == "__main__":
    main()

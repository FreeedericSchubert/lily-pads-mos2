"""Export results/*.npz|json to small JSON tables ({rows, meta}) for the results dashboard.

Run after drift.py and track.py:  python export_dashboard.py
Writes results/dashboard/{groups,defects,iv,drift,cv}.json. The per-bias I-V table repeats
track.py's aggregation (one sample per scan, err = max(scan scatter, spatial null)).
"""
import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "results")
OUT = os.path.join(RES, "dashboard")
I_BG_MIN = 5e-12   # A, as in track.py
CODE = open(os.path.abspath(__file__)).read()


def f(x, nd=4):
    x = float(x)
    return None if not np.isfinite(x) else round(x, nd)


def main():
    os.makedirs(OUT, exist_ok=True)
    groups, defects, iv, drift, cv = [], [], [], [], []
    for g in "AB":
        d = np.load(os.path.join(RES, f"defects_{g}.npz"), allow_pickle=True)
        dr = np.load(os.path.join(RES, f"drift_{g}.npz"), allow_pickle=True)
        js = json.load(open(os.path.join(RES, f"defects_{g}.json")))
        px = float(d["px_nm"]); bias = d["bias"]; n = len(bias)
        sig = dr["sigma_gap"] * px   # with the held-out error of match-less stretches
        groups.append(dict(group=g, datasets="+".join(f"DS{x}" for x in np.unique(d["ds"])),
                           field_nm=f(256 * px, 1), px_nm=f(px, 3), frames=n,
                           duration_min=f(dr["t_min"].max() - dr["t_min"].min(), 0),
                           drift_range_y_nm=f(np.ptp(dr["shift"][:, 0]) * px, 2),
                           drift_range_x_nm=f(np.ptp(dr["shift"][:, 1]) * px, 2),
                           frames_without_match=int((dr["support"] == 0).sum()),
                           cv_prior_nm_min2=f(dr["s_smooth_nm"], 3),
                           drift_sigma_median_nm=f(np.median(sig), 3), drift_sigma_max_nm=f(sig.max(), 3),
                           offset_pA=", ".join(f"{k} {v:+.1f}" for k, v in js[0]["current_offset_pA"].items())
                           if js else ""))
        for i in range(n):
            drift.append(dict(group=g, frame=i, t_min=f(dr["t_min"][i], 2), bias_V=f(bias[i], 2),
                              dy_nm=f(dr["shift"][i, 0] * px, 3), dx_nm=f(dr["shift"][i, 1] * px, 3),
                              sigma_nm=f(sig[i], 3), matches=int(dr["support"][i])))
        for row in dr["cv"]:
            cv.append(dict(group=g, prior_nm_min2=f(row[0], 3), rms_nm=f(row[1], 3), rms_z=f(row[2], 2),
                           blocks=int(row[3])))
        ub = np.unique(bias)
        for k, s in enumerate(js):
            hid_b, unt_b, out_b = (set(s[x]) for x in ("hidden_biases", "untracked_biases", "outside_frame_biases"))
            low_b = set(s["contrast_below_2err_biases"])
            c = d["centres"][k]
            defects.append(dict(group=g, defect=s["defect"], id=f"{g}-{s['defect']}", detection=s["detection"],
                                row_px=int(c[0]), col_px=int(c[1]), radius_nm=s["radius_nm"],
                                drift_sigma_max_nm=s["drift_sigma_nm"]["max"],
                                drift_sigma_frac_radius=s["drift_sigma_nm"]["as_fraction_of_radius"],
                                n_biases=len(ub), n_hidden=len(hid_b), n_untracked=len(unt_b),
                                n_below_2err=len(low_b),
                                n_resolved=int(sum(1 for b in ub if round(float(b), 1) not in
                                                   (hid_b | unt_b | out_b | low_b)))))
            Id_s = np.nanmean(d["I_def"][k], 1); Ib_s = np.nanmean(d["I_bg"][k], 1)
            dI_s = Id_s - Ib_s
            rel_s = np.where(np.abs(Ib_s) > I_BG_MIN, dI_s / np.abs(Ib_s), np.nan)
            sn_all = d["sig_dI"][k]
            for b in ub:
                m = bias == b
                v = dI_s[m & np.isfinite(dI_s)]
                sn = sn_all[m & np.isfinite(sn_all)]
                e_sc = np.std(v, ddof=1) / np.sqrt(len(v)) if len(v) >= 2 else np.nan
                e_nu = np.sqrt(np.mean(sn ** 2)) / np.sqrt(len(v)) if len(sn) and len(v) else np.nan
                Ib = np.nanmean(d["I_bg"][k, m])
                vr = rel_s[m & np.isfinite(rel_s)]
                rel = e_rel = np.nan
                if len(vr) >= 2:
                    rel = vr.mean()
                    enr = np.sqrt(np.mean(sn ** 2)) / abs(Ib) / np.sqrt(len(vr)) if len(sn) else 0
                    e_rel = max(np.std(vr, ddof=1) / np.sqrt(len(vr)), enr)
                bb = round(float(b), 1)
                state = ("outside frame" if bb in out_b else "hidden" if bb in hid_b else
                         "untracked" if bb in unt_b else "below 2 err" if bb in low_b else "resolved")
                iv.append(dict(id=f"{g}-{s['defect']}", group=g, defect=s["defect"], bias_V=f(b, 2),
                               I_def_nA=f(np.nanmean(d["I_def"][k, m]) * 1e9), I_bg_nA=f(Ib * 1e9),
                               dI_nA=f(np.nanmean(d["I_def"][k, m] - d["I_bg"][k, m]) * 1e9),
                               err_nA=f(np.fmax(e_sc, e_nu) * 1e9, 5),
                               rel_pct=f(100 * rel, 1), rel_err_pct=f(100 * e_rel, 1), state=state))
    meta = [dict(label="export_dashboard.py", value=CODE, type="code", lang="python"),
            dict(label="Input", value="results/defects_{A,B}.npz|json, results/drift_{A,B}.npz "
                                      "(from drift.py and track.py)")]
    for name, rows in dict(groups=groups, defects=defects, iv=iv, drift=drift, cv=cv).items():
        with open(os.path.join(OUT, f"{name}.json"), "w") as fh:
            json.dump(dict(rows=rows, meta=meta), fh)
        print(name, len(rows))


if __name__ == "__main__":
    main()

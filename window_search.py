"""Second defect search with a threshold per bias window.

track.py thresholds the maximum of the score over all bias windows. That maximum is set by the
sample texture at forward bias, where the current is about 100 times larger, so a defect that
shows only at reverse bias is missed (shown with simulated series, synth.py). Here every bias
window is normalised by its own robust spread first: z_k = (mean of the signed z-maps of window k
- median) / robust sigma, score = max_k |z_k|. A candidate needs |z_k| >= Z_WIN in at least
N_WIN windows. Candidates within 2 radii of a defect of track.py are 'known', the others 'new'.
The default detection of track.py is not changed.

  python window_search.py A|B   -> results/window_search_{g}.json, figs/window_search_{g}.png
"""
import json, os, sys, warnings
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from skimage.feature import peak_local_max
from common import load_group, zmap, robust_sigma, HERE
from track import shift_stack, merge_same_blob, WIN, MIN_SEP_NM

Z_WIN = 6.0     # threshold in units of the window's own robust spread
N_WIN = 3       # windows (of 4 frames, step 2) in which the candidate must exceed it


def search(g, z_win=Z_WIN, n_win=N_WIN):
    d = load_group(g)
    dr = np.load(os.path.join(HERE, "results", f"drift_{g}.npz"))
    de = np.load(os.path.join(HERE, "results", f"defects_{g}.npz"))
    px, sh, bias = d["px_nm"], dr["shift"], d["bias"]
    n = len(bias)
    Zal = shift_stack(np.array([zmap(c, px) for c in d["cur"]]), sh)
    cover = np.isfinite(Zal).mean(0) > 0.9
    order = np.argsort(bias, kind="stable")
    starts = list(range(0, n - WIN + 1, 2))
    zk = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        for k in starts:
            m = np.nanmean(Zal[order[k:k + WIN]], 0)
            m[~cover] = np.nan
            v = m[np.isfinite(m)]
            zk.append((m - np.median(v)) / (robust_sigma(v) + 1e-30))
        zk = np.array(zk)
        score = np.nanmax(np.abs(zk), 0)
    win_bias = np.array([bias[order[k:k + WIN]].mean() for k in starts])
    cand = peak_local_max(np.nan_to_num(score, nan=0), min_distance=int(MIN_SEP_NM / px),
                          threshold_abs=z_win, exclude_border=int(0.5 / px))
    cand = merge_same_blob(score, cand)
    out = []
    for c in cand:
        zc = zk[:, c[0], c[1]]
        above = np.abs(zc) >= z_win
        if above.sum() < n_win:
            continue
        dist = [np.hypot(*(c - c2)) / r2 for c2, r2 in zip(de["centres"], de["radii_px"])]
        known = int(np.argmin(dist)) if len(dist) and min(dist) < 2 else -1
        out.append(dict(centre_px=[int(c[0]), int(c[1])], score=round(float(score[tuple(c)]), 1),
                        n_windows=int(above.sum()), known_defect=(f"D{known}" if known >= 0 else None),
                        bias_range_V=[round(float(win_bias[above].min()), 2), round(float(win_bias[above].max()), 2)]))
    out.sort(key=lambda x: -x["score"])
    return out, score, de, px


def main(g):
    out, score, de, px = search(g)
    new = [o for o in out if o["known_defect"] is None]
    print(f"{g}: window search, {len(out)} candidates, {len(new)} not among the defects of track.py")
    for o in out:
        print("  ", o)
    with open(os.path.join(HERE, "results", f"window_search_{g}.json"), "w") as f:
        json.dump(dict(z_win=Z_WIN, n_win=N_WIN, candidates=out), f, indent=1)
    fig, ax = plt.subplots(figsize=(5.5, 5))
    im = ax.imshow(score, cmap="magma", vmax=np.nanpercentile(score, 99.9))
    for c, r in zip(de["centres"], de["radii_px"]):
        ax.add_patch(plt.Circle((c[1], c[0]), 2 * r, fill=False, color="c", lw=1))
    for o in new:
        ax.add_patch(plt.Circle(o["centre_px"][::-1], 8, fill=False, color="w", ls="--", lw=1.2))
    ax.set_title(f"area {g}: score with a threshold per bias window\ncyan: defects of track.py, dashed: new candidates", fontsize=9, loc="left")
    ax.set_xticks([]); ax.set_yticks([]); fig.colorbar(im, ax=ax, fraction=0.046)
    fig.tight_layout(); fig.savefig(os.path.join(HERE, "figs", f"window_search_{g}.png"), dpi=90, bbox_inches="tight")
    plt.close(fig)
    return out


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "A")

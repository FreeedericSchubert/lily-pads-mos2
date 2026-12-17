"""Figure for the 2-page summary, built only from saved results. Run from the repo root:
python paper/summary_fig.py  -> paper/summary_fig.pdf"""
import os
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

R = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
ld = lambda *p: np.load(os.path.join(R, *p))
plt.rcParams.update({"font.size": 7, "axes.titlesize": 7.5, "axes.linewidth": 0.6, "lines.linewidth": 0.9,
                     "legend.fontsize": 5.8, "legend.frameon": False, "xtick.major.width": 0.6, "ytick.major.width": 0.6})
de, dr, sp, fa = ld("results", "defects_A.npz"), ld("results", "drift_A.npz"), ld("results", "spectro_A.npz"), ld("results", "spectro_A_far.npz")
# transfer panel: produced by transfer/kpfm_test.py from a separately downloaded public dataset
_tr = os.path.join(R, "transfer", "out", "kpfm_transfer.npz")
tr = np.load(_tr) if os.path.exists(_tr) else None
px = float(de["px_nm"]); H, W = de["score"].shape
ext = [0, W * px, H * px, 0]
fig, ax = plt.subplots(2, 3, figsize=(7.3, 4.5))


def disks(a, col):
    for k, (c, r) in enumerate(zip(de["centres"], de["radii_px"])):
        a.add_patch(plt.Circle((c[1] * px, c[0] * px), r * px, fill=False, ec=col, lw=0.8))
        a.text((c[1] + 1.5 * r) * px, (c[0] - 1.5 * r) * px, f"D{k}", color=col, fontsize=7)
    a.set_xlabel("nm"); a.set_ylabel("nm")


a = ax[0, 0]
im = a.imshow(de["score"], cmap="magma", vmin=0, vmax=120, extent=ext)
plt.colorbar(im, ax=a, fraction=0.046, pad=0.03)
disks(a, "c"); a.set_title("(a) detection score, 86 nm field", loc="left")

a = ax[0, 1]
t, s, sg = dr["t_min"], dr["shift"] * px, dr["sigma_gap"] * px
for j, (lab, col) in enumerate((("y", "C0"), ("x", "C1"))):
    a.plot(t, s[:, j], color=col, label=lab)
    a.fill_between(t, s[:, j] - 3 * sg, s[:, j] + 3 * sg, color=col, alpha=0.3, lw=0)
a.set_xlabel("time [min]"); a.set_ylabel("drift [nm]"); a.legend()
a.set_title("(b) drift ± 3σ (σ ≤ 0.23 nm)", loc="left")

a = ax[0, 2]
ub = sp["bias"]
a.plot(ub, sp["D0_Ib"] * 1e9, "o", ms=2.5, mfc="none", color="C1", label="background (annulus)")
a.plot(ub, sp["D0_Id"] * 1e9, "o", ms=2.5, color="C0", label="defect D0")
a.set_yscale("symlog", linthresh=0.02); a.set_xlabel("sample bias [V]"); a.set_ylabel("I [nA]"); a.legend()
a.set_title("(c) I–V, defect D0 and background", loc="left")

a = ax[1, 0]
for k, col in ((0, "C0"), (1, "C3")):
    a.errorbar(ub, sp[f"D{k}_lnrho"], sp[f"D{k}_lnrho_err"], fmt="-o", ms=2, color=col, elinewidth=0.5, label=f"D{k} vs annulus")
    a.errorbar(fa["bias"], fa[f"D{k}_lnrho"], fa[f"D{k}_lnrho_err"], fmt="--s", ms=2, mfc="none", color=col, elinewidth=0.5,
               alpha=0.7, label=f"D{k} vs far field")
a.axhline(0, color="gray", lw=0.4)
a.axvspan(-2.05, -1.7, color="C2", alpha=0.15, lw=0)
a.axvspan(-1.5, -0.8, color="gray", alpha=0.15, lw=0)
a.text(-1.15, 0.42, "plateau", ha="center", fontsize=5.5, color="0.3"); a.text(-1.88, -1.05, "excess", ha="center", fontsize=5.5, color="C2", rotation=90)
a.set_xlabel("sample bias [V]"); a.set_ylabel("ln(I$_{def}$/I$_{bg}$)"); a.legend(ncol=1, loc="upper right")
a.set_title("(d) defect/background ratio", loc="left")

a = ax[1, 1]
cm = plt.get_cmap("tab10", 10)
a.imshow(np.ma.masked_less(sp["labmap"], 0), cmap=cm, vmin=-0.5, vmax=9.5, extent=ext, interpolation="nearest")
disks(a, "w"); a.set_title("(e) k-means on pixel bias spectra", loc="left")

a = ax[1, 2]
if tr is None:
    a.text(0.5, 0.5, "run transfer/kpfm_test.py\n(see README)", ha="center", va="center", transform=a.transAxes)
else:
    b, spec, ref, rc = tr["bias"], tr["spec"], tr["ref"], tr["region_class"]
    o = np.argsort(b, kind="stable")
    for j, (nm, mk, col) in enumerate((("WSe$_2$", "x", "C0"), ("graphene", "+", "C2"), ("gate", "^", "C1"))):
        a.plot(b[o], spec[rc[j], o], "-", color=col, label=f"class: {nm}")
        a.plot(ref[:, 0], ref[:, j + 1], mk, color="k", ms=3.5, mew=0.6, mfc="none", label=f"authors: {nm}")
    a.set_xlabel("gate bias [V]"); a.set_ylabel("surface potential [V]"); a.legend(ncol=1, loc="upper left", fontsize=5.5, handletextpad=0.3, labelspacing=0.25)
a.set_title("(f) transfer: KPFM, WSe$_2$ FET", loc="left")
fig.tight_layout(pad=0.4, w_pad=0.8, h_pad=0.8)
for ext_, kw in ((".pdf", {}), (".png", {"dpi": 130})):
    fig.savefig(os.path.join(R, "paper", "summary_fig" + ext_), bbox_inches="tight", pad_inches=0.06, **kw)

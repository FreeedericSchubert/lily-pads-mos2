"""Transfer test, part 3: the KPFM defect pipeline (kpfm_defects.analyse) on two more public sets.

1. Zenodo 10.5281/zenodo.15235592 (CC BY 4.0), PRX Energy 2025, photoelectrode: raw_data_fig02b,
   Bruker .spm KPFM frames taken one after another through a dark - light - dark cycle (height and
   potential channels). Series axis = frame number (time); light on/off from the file name.
   Reference: the authors' manual 4-ROI CPD vs time (raw_data_fig02c).
2. Zenodo 10.5281/zenodo.23797502 (CC BY 4.0), few-layer MoS2 devices: Gwyddion text maps of the
   KPFM potential (50 um, 512 px), forward pass at a source bias, backward pass at 0 V, light on
   and off. No height channel -> registration on the potential gradient. Series axis = bias.

Usage (untrusted downloads -> python -I):
  python -I transfer/kpfm_more.py <dir with the .spm files> <dir with the 23797502 .txt files> transfer/out
"""
import sys, os, re, glob, json
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.dirname(HERE))
from kpfm_defects import analyse


# ---------------- Bruker Nanoscope .spm
def read_spm(f):
    raw = open(f, "rb").read()
    hdr = raw[:raw.find(b"\\*File list end") + 20].decode("latin-1").replace("\r", "")
    glob_sens = dict(re.findall(r"\\@Sens\. ([^:]+): V ([-0-9.eE+]+)", hdr))
    out, size = {}, None
    for sec in hdr.split("\\*Ciao image list")[1:]:
        g = lambda k: re.search(r"\\" + re.escape(k) + r": ?(.*)", sec).group(1).strip()
        name = re.search(r'Image Data: S \[[^\]]*\] "([^"]+)"', sec).group(1)
        off, bpp = int(g("Data offset")), int(g("Bytes/pixel"))
        ns, nl = int(g("Samps/line")), int(g("Number of lines"))
        zs = re.search(r"Z scale: V (?:\[Sens\. ([^\]]+)\] )?\(([-0-9.eE+]+) [^/]*/LSB\)", sec)
        sens = float(glob_sens.get(zs.group(1), 1.0)) if zs.group(1) else 1.0
        dt = "<i4" if bpp == 4 else "<i2"
        a = np.frombuffer(raw, dt, count=ns * nl, offset=off).reshape(nl, ns).astype(float)
        out[name] = a * float(zs.group(2)) * sens
        sz = g("Scan Size").split()
        asp = [float(x) for x in g("Aspect Ratio").split(":")] if "Aspect Ratio" in sec else [1, 1]
        size = (float(sz[0]) * (1e3 if "~m" in sec.split("Scan Size")[1][:20] else 1), asp)
    return out, size


def load_photo(folder):
    rec = []
    for f in sorted(glob.glob(os.path.join(folder, "*.spm"))):
        ch, (size_nm, asp) = read_spm(f)
        num = int(re.findall(r"_(\d+)\.spm$", f)[0])
        rec.append(dict(num=num, bias=float(num), light="Light" in os.path.basename(f), lift=re.search(r"LSH_(\d+)nm", f).group(1),
                        pot=ch["Potential"], hgt=ch["Height Sensor"] * 1e-9, shape=ch["Potential"].shape, size=size_nm, asp=asp))
    shapes = [r["shape"] for r in rec]
    main = max(set(shapes), key=shapes.count)
    skip = [r["num"] for r in rec if r["shape"] != main]
    rec = [r for r in rec if r["shape"] == main]
    px = rec[0]["size"] / main[1]
    print(f"photo series: {len(rec)} frames {main}, px {px:.2f} nm; skipped (other frame size) {skip}")
    return rec, px


# ---------------- Gwyddion text export
def read_gwy_txt(f):
    hdr = {}
    with open(f, encoding="utf-8", errors="replace") as fh:
        lines = fh.readlines()
    for l in lines:
        if l.startswith("#") and ":" in l:
            k, v = l[1:].split(":", 1); hdr[k.strip()] = v.strip()
    a = np.loadtxt([l for l in lines if not l.startswith("#")])
    wk = hdr.get("Width") or hdr["Breite"]                                 # English or German Gwyddion export
    w = float(wk.split()[0]) * {"µm": 1e3, "nm": 1.0}.get(wk.split()[1], 1e3)
    return a, w


def bias_of(name):
    """Forward files: the bias after 'F_' / 'f' or the value before '_consequent'; backward: 0 V."""
    if "Backward" in name:
        return 0.0
    m = re.search(r"[Ff]_?([-+]?\d+,?\d*)V", name) or re.search(r"_([-+]?\d+,?\d*)V_consequent", name)
    return float(m.group(1).replace(",", "."))


def load_device(folder, prefix):
    rec = []
    for i, f in enumerate(sorted(glob.glob(os.path.join(folder, prefix + "*KPFM Potential*.txt")))):
        a, w = read_gwy_txt(f)
        name = os.path.basename(f)
        rec.append(dict(num=i, bias=bias_of(name), light="light on" in name, pot=a, hgt=None, name=name))
    px = w / rec[0]["pot"].shape[1]
    print(f"device {prefix!r}: {len(rec)} maps {rec[0]['pot'].shape}, px {px:.0f} nm, biases {sorted(r['bias'] for r in rec)}")
    return rec, px


def summary(path):
    d = json.load(open(path))
    return [(x["id"], x["resolved"], x["n_bias"], x["on_region_edge"], x["height_bump_nm"]) for x in d["defects"]]


def main(spm_dir, txt_dir, outdir):
    res = {}
    rec, px = load_photo(spm_dir)
    analyse(rec, px, outdir, "photo", source="doi:10.5281/zenodo.15235592 fig02b", xlabel="frame number (time) [-]")
    light = {r["num"]: r["light"] for r in rec}
    d = json.load(open(os.path.join(outdir, "kpfm_defects_photo.json")))
    # light response of each spot: mean dV in light frames minus dark frames, with the per-frame errors
    for x in d["defects"]:
        rows = [r for r in x["rows"] if "dV" in r]
        L = np.array([r["dV"] for r in rows if light[int(r["bias"])]]); D = np.array([r["dV"] for r in rows if not light[int(r["bias"])]])
        bgL = np.array([r["V_bg"] for r in rows if light[int(r["bias"])]]); bgD = np.array([r["V_bg"] for r in rows if not light[int(r["bias"])]])
        x["light_minus_dark_dV"] = round(float(L.mean() - D.mean()), 4) if len(L) and len(D) else None
        x["light_minus_dark_dV_err"] = round(float(np.hypot(L.std(ddof=1) / np.sqrt(len(L)), D.std(ddof=1) / np.sqrt(len(D)))), 4) if len(L) > 1 and len(D) > 1 else None
        x["light_minus_dark_bg"] = round(float(bgL.mean() - bgD.mean()), 4) if len(L) and len(D) else None
        print(f"  {x['id']}: light-dark dV {x['light_minus_dark_dV']} +- {x['light_minus_dark_dV_err']} V; background shift {x['light_minus_dark_bg']} V")
    d["light_frames"] = sorted(k for k, v in light.items() if v)
    json.dump(d, open(os.path.join(outdir, "kpfm_defects_photo.json"), "w"), indent=1)
    for prefix, tag in (("sample 2_", "dev_O1"), ("Sample 4_", "dev_D1"), ("sample G2_1_", "dev_D2")):
        rec, px = load_device(txt_dir, prefix)
        analyse(rec, px, outdir, tag, source="doi:10.5281/zenodo.23797502", xlabel="source bias [V]")


if __name__ == "__main__":
    main(*sys.argv[1:4])

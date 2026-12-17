"""Pack the 1.24 MoS2 C-AFM scans into one npz per dataset.

Output: data/ds{N}.npz with
  cur   (n, 2, 256, 256) current, trace/retrace [A]
  hgt   (n, 2, 256, 256) height trace/retrace [m]
  bias  (n,) SurfaceVoltage [V]
  fname (n,) file names, time (n,) acquisition time string, scan_size [m],
  xoff/yoff (n,) stage offsets [m], scan_down (n,)
Order = file number = acquisition order.
"""
import glob, os, sys
import numpy as np
from igor2 import binarywave as bw

HERE = os.path.dirname(os.path.abspath(__file__))
# raw files: $MOS2_DATA, else ./raw (written by get_data.py), else the hackathon project's shared copy
_RAW = os.path.join(HERE, "raw")
SRC = os.environ.get("MOS2_DATA", _RAW if os.path.isdir(_RAW) else os.path.join(HERE, "..", "external", "mos2_cafm"))
OUT = os.path.join(HERE, "data")


def read(f):
    d = bw.load(f)["wave"]
    w = d["wData"]
    note = {}
    for line in d["note"].decode("latin1").split("\r"):
        if ":" in line:
            k, v = line.split(":", 1)
            note[k.strip()] = v.strip()
    labels = [x.decode() for x in d["labels"][2] if x]
    ch = {n: w[:, :, i] for i, n in enumerate(labels)}
    # igor stores [x, y]; transpose to image convention [row=y, col=x]
    cur = np.stack([ch["CurrentTrace"].T, ch["CurrentRetrace"].T])
    hgt = np.stack([ch["HeightTrace"].T, ch["HeightRetrace"].T])
    return cur, hgt, note


def pack(ds):
    files = sorted(glob.glob(os.path.join(SRC, f"Dataset_{ds}", "*.ibw")))
    cur, hgt, meta = [], [], []
    for f in files:
        c, h, n = read(f)
        cur.append(c); hgt.append(h); meta.append(n)
    os.makedirs(OUT, exist_ok=True)
    out = os.path.join(OUT, f"ds{ds}.npz")
    np.savez_compressed(
        out,
        cur=np.array(cur, np.float32), hgt=np.array(hgt, np.float32),
        bias=np.array([float(m["SurfaceVoltage"]) for m in meta]),
        fname=np.array([os.path.basename(f) for f in files]),
        time=np.array([m.get("Date", "") + " " + m.get("Time", "") for m in meta]),
        scan_size=float(meta[0]["ScanSize"]),
        xoff=np.array([float(m["XOffset"]) for m in meta]),
        yoff=np.array([float(m["YOffset"]) for m in meta]),
        scan_down=np.array([int(m.get("ScanDown", 0)) for m in meta]),
    )
    print(out, len(files))


if __name__ == "__main__":
    for ds in (sys.argv[1:] or ["1", "2", "3", "4"]):
        pack(ds)

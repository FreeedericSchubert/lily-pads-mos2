"""List shape, channels, scan size and voltage-like note fields of .ibw files (untrusted data: run with python -I)."""
import sys, glob, os, re
from igor2 import binarywave
for d in sys.argv[1:]:
    for f in sorted(glob.glob(os.path.join(d, "*.ibw"))):
        w = binarywave.load(f)["wave"]
        a = w["wData"]
        note = w["note"].decode("latin-1", "replace")
        kv = dict(l.split(":", 1) for l in note.replace("\r", "\n").split("\n") if ":" in l)
        lab = [x.decode() for x in w["labels"][2] if x] if a.ndim == 3 else []
        g = lambda k: kv.get(k, "?").strip()
        volt = {k: v.strip() for k, v in kv.items() if re.search(r"volt|bias|gate|user", k, re.I) and v.strip() not in ("0", "", "nan")}
        print(os.path.basename(f), a.shape, lab, "size", g("ScanSize"), "lines", g("ScanLines"), "slow", g("SlowScanEnabled"), "mode", g("ImagingMode"),
              "t", g("Time"), {k: volt[k] for k in list(volt)[:8]})

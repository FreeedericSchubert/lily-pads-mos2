"""Minimal xlsx reader (stdlib only). Untrusted data: run with python -I.
read_xlsx(path) -> {sheet name: {(row, col): value}}; as a script it prints the first rows."""
import sys, re, zipfile
import xml.etree.ElementTree as ET
NS = {"m": "http://schemas.openxmlformats.org/spreadsheetml/2006/main",
      "r": "http://schemas.openxmlformats.org/officeDocument/2006/relationships"}


def read_xlsx(path):
    z = zipfile.ZipFile(path)
    ss = []
    if "xl/sharedStrings.xml" in z.namelist():
        for si in ET.fromstring(z.read("xl/sharedStrings.xml")).findall("m:si", NS):
            ss.append("".join(t.text or "" for t in si.iter("{%s}t" % NS["m"])))
    rels = {r.get("Id"): r.get("Target") for r in ET.fromstring(z.read("xl/_rels/workbook.xml.rels"))}
    out = {}
    for sh in ET.fromstring(z.read("xl/workbook.xml")).find("m:sheets", NS):
        tgt = rels[sh.get("{%s}id" % NS["r"])]
        tgt = tgt.lstrip("/") if tgt.startswith("/") else "xl/" + tgt
        cells = {}
        for c in ET.fromstring(z.read(tgt)).iter("{%s}c" % NS["m"]):
            v = c.find("m:v", NS)
            if v is None or v.text is None:
                continue
            m = re.match(r"([A-Z]+)(\d+)", c.get("r"))
            col = 0
            for ch in m.group(1):
                col = col * 26 + ord(ch) - 64
            val = ss[int(v.text)] if c.get("t") == "s" else v.text
            try:
                val = float(val) if c.get("t") != "s" else val
            except ValueError:
                pass
            cells[(int(m.group(2)), col)] = val
        out[sh.get("name")] = cells
    return out


if __name__ == "__main__":
    for f in sys.argv[1:]:
        for name, cells in read_xlsx(f).items():
            nr = max((k[0] for k in cells), default=0); nc = max((k[1] for k in cells), default=0)
            print("==", f.split("/")[-1], "|", name, nr, "x", nc)
            for r in range(1, min(nr, 8) + 1):
                print("  ", [str(cells[(r, c)])[:20] for c in range(1, min(nc, 14) + 1) if (r, c) in cells])

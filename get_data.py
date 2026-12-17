"""Download the public challenge 1.24 data (UC Merced, 327 Igor .ibw files, 702 MB) from Box.

Shared folder: https://ucmerced.box.com/s/spb7ag52o64ahdscqbahuyvs6evp7nsm
box_files.tsv lists dataset, file name, Box file id and size in bytes for every file.
Files already present with the right size are skipped, so the script can be rerun.

Usage: python get_data.py [target dir]     (default: $MOS2_DATA or ./raw)
"""
import os, sys, csv, socket, time, urllib.request
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))

# Try IPv4 addresses first. Python connects to the addresses in the order the resolver gives
# them and waits a full timeout on each; on a network with a broken IPv6 route every file
# would stall for minutes (curl avoids this by racing both).
_getaddrinfo = socket.getaddrinfo
socket.getaddrinfo = lambda *a, **k: sorted(_getaddrinfo(*a, **k), key=lambda r: r[0] != socket.AF_INET)
SHARED = "spb7ag52o64ahdscqbahuyvs6evp7nsm"
URL = "https://ucmerced.box.com/index.php?rm=box_download_shared_file&shared_name=" + SHARED + "&file_id=f_{}"


def fetch(row, out):
    ds, name, fid, size = row[0], row[1], row[2], int(row[3])
    path = os.path.join(out, ds, name)
    if os.path.exists(path) and os.path.getsize(path) == size:
        return "skipped"
    os.makedirs(os.path.dirname(path), exist_ok=True)
    for attempt in range(4):
        try:
            req = urllib.request.Request(URL.format(fid), headers={"User-Agent": "python-urllib"})
            with urllib.request.urlopen(req, timeout=60) as r:
                data = r.read()
            if len(data) != size:
                raise IOError(f"size {len(data)} != {size}")
            with open(path + ".part", "wb") as f:
                f.write(data)
            os.replace(path + ".part", path)
            return "downloaded"
        except Exception as e:                      # network hiccup or rate limit: wait and retry
            err = e
            time.sleep(5 * (attempt + 1))
    return f"FAILED {ds}/{name}: {err}"


def main(out):
    with open(os.path.join(HERE, "box_files.tsv")) as f:
        rows = [r for r in csv.reader(f, delimiter="\t") if len(r) == 4]
    with ThreadPoolExecutor(6) as ex:
        res = list(ex.map(lambda r: fetch(r, out), rows))
    bad = [r for r in res if r.startswith("FAILED")]
    print(f"{res.count('downloaded')} downloaded, {res.count('skipped')} already there, {len(bad)} failed -> {out}")
    for b in bad:
        print(" ", b)
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else os.environ.get("MOS2_DATA", os.path.join(HERE, "raw")))

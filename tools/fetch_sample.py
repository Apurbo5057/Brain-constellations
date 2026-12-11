"""Download the MNE 'sample' dataset in parallel byte ranges (OSF throttles each
connection to ~100 KB/s) and unpack it where MNE expects it, on E:."""
import concurrent.futures as cf
import os
import sys
import tarfile
import time
import urllib.request
from pathlib import Path

URL = "https://files.osf.io/v1/resources/rxvq7/providers/osfstorage/59c0e26f9ad5a1025c4ab159"
SIZE = 1450866891
DEST = Path(sys.argv[1] if len(sys.argv) > 1 else "E:/Apurbo/mne_data")
PART = DEST / "_parts"
N = 48


def fetch(i):
    lo = i * SIZE // N
    hi = (i + 1) * SIZE // N - 1
    f = PART / f"{i:03d}"
    for attempt in range(30):
        have = f.stat().st_size if f.exists() else 0
        if have >= hi - lo + 1:
            return i
        try:
            req = urllib.request.Request(URL, headers={"Range": f"bytes={lo + have}-{hi}"})
            with urllib.request.urlopen(req, timeout=60) as r, open(f, "ab") as out:
                while chunk := r.read(1 << 16):
                    out.write(chunk)
        except Exception as e:  # retry, resuming from what we have
            print(f"part {i} retry {attempt}: {e}", flush=True)
            time.sleep(2)
    raise RuntimeError(f"part {i} failed")


def main():
    PART.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    with cf.ThreadPoolExecutor(N) as ex:
        futs = [ex.submit(fetch, i) for i in range(N)]
        while not all(f.done() for f in futs):
            time.sleep(15)
            got = sum(p.stat().st_size for p in PART.iterdir())
            print(f"{got / 1e6:7.0f} / {SIZE / 1e6:.0f} MB  "
                  f"{got / 1e6 / (time.time() - t0):.2f} MB/s", flush=True)
        [f.result() for f in futs]
    tar = DEST / "MNE-sample-data-processed.tar.gz"
    with open(tar, "wb") as out:
        for i in range(N):
            out.write((PART / f"{i:03d}").read_bytes())
    assert tar.stat().st_size == SIZE
    print("extracting...", flush=True)
    with tarfile.open(tar) as t:
        t.extractall(DEST, filter="data")
    for p in PART.iterdir():
        p.unlink()
    PART.rmdir()
    tar.unlink()
    print("DONE", DEST / "MNE-sample-data", flush=True)


if __name__ == "__main__":
    main()

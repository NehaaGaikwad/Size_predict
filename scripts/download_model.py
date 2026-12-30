"""Download the Multi-HMR 2 weights (1.6 GB) from NAVER LABS Europe.

Run:  .venv\\Scripts\\python.exe scripts\\download_model.py

Licence: non-commercial use only (https://github.com/naver/multi-hmr2).
The server limits the speed of each connection, so the file is fetched in
parallel pieces. Re-run the command to resume an interrupted download.
"""
import hashlib
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

URL = "https://download.europe.naverlabs.com/ComputerVision/MultiHMR/multihmr2.pt"
SIZE = 1_613_132_154
PARTS = 16
CHUNK = 8 * 1024 * 1024  # size of each request
DEST = Path(__file__).resolve().parent.parent / "checkpoints" / "multihmr2.pt"


def fetch(start):
    """Download one chunk into its own file; finished chunks are kept."""
    end = min(start + CHUNK, SIZE) - 1
    part = DEST.parent / "parts" / f"{start:012d}"
    want = end - start + 1
    for attempt in range(20):
        have = part.stat().st_size if part.exists() else 0
        if have == want:
            return
        try:
            req = urllib.request.Request(URL, headers={"Range": f"bytes={start + have}-{end}"})
            with urllib.request.urlopen(req, timeout=60) as r, open(part, "ab") as f:
                if r.status != 206:
                    raise RuntimeError(f"expected partial content, got {r.status}")
                while block := r.read(64 * 1024):
                    f.write(block)
        except Exception as e:
            print(f"retry {attempt + 1} at byte {start}: {e}", flush=True)
            time.sleep(5)
    raise RuntimeError(f"could not download chunk at byte {start}")


def main():
    if DEST.exists() and DEST.stat().st_size == SIZE:
        print(f"Already downloaded: {DEST}")
        return
    (DEST.parent / "parts").mkdir(parents=True, exist_ok=True)
    starts = range(0, SIZE, CHUNK)
    with ThreadPoolExecutor(PARTS) as pool:
        for i, _ in enumerate(pool.map(fetch, starts), 1):
            if i % 10 == 0 or i == len(starts):
                print(f"{i}/{len(starts)} pieces", flush=True)

    tmp = DEST.with_suffix(".joining")
    digest = hashlib.sha256()
    with open(tmp, "wb") as out:
        for start in starts:
            data = (DEST.parent / "parts" / f"{start:012d}").read_bytes()
            digest.update(data)
            out.write(data)
    if tmp.stat().st_size != SIZE:
        sys.exit("Downloaded size is wrong; delete the checkpoints folder and retry.")
    tmp.replace(DEST)
    for p in (DEST.parent / "parts").iterdir():
        p.unlink()
    (DEST.parent / "parts").rmdir()
    print(f"Saved {DEST}\nSHA-256 {digest.hexdigest()}")


if __name__ == "__main__":
    main()

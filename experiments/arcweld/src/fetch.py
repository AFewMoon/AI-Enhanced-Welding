"""Resumable multi-segment download of the Metal Arc Welding processed dataset.

Zenodo record 10017718, file `processed_asimow_dataset.csv` (1,315,236,257 B,
md5 8245bfaa33d432341a2a9e7d4b4082b5).  Downloads four byte ranges in parallel
into `data/raw/metal-arc-welding/.parts/seg{i}.part`, then concatenates and
verifies MD5/SHA-256.  Safe to re-run: finished segments are skipped.

Usage:
    python fetch.py            # download (resumes) + verify
    python fetch.py --verify   # verify an existing file only
"""

import hashlib
import os
import sys
import threading
import time
import urllib.request

BASE_URL = ("https://zenodo.org/api/records/10017718/files/"
            "processed_asimow_dataset.csv/content")
TOTAL = 1_315_236_257
MD5 = "8245bfaa33d432341a2a9e7d4b4082b5"
N_SEG = 4
CHUNK = 1 << 20
RETRIES = 5

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
OUT_DIR = os.path.join(ROOT, "data", "raw", "metal-arc-welding")
OUT = os.path.join(OUT_DIR, "processed_asimow_dataset.csv")
PARTS = os.path.join(OUT_DIR, ".parts")

_progress = {"bytes": 0}
_lock = threading.Lock()
_start = time.time()


def seg_bounds(i):
    base = TOTAL // N_SEG
    start = i * base
    end = TOTAL - 1 if i == N_SEG - 1 else (i + 1) * base - 1
    return start, end


def part_path(i):
    return os.path.join(PARTS, f"seg{i}.part")


def download_segment(i):
    start, end = seg_bounds(i)
    path = part_path(i)
    attempt = 0
    while True:
        have = os.path.getsize(path) if os.path.exists(path) else 0
        pos = start + have
        if pos > end:
            return
        req = urllib.request.Request(BASE_URL, headers={
            "Range": f"bytes={pos}-{end}",
            "User-Agent": "arcweld-audit/1.0 (research replication)",
        })
        try:
            with urllib.request.urlopen(req, timeout=90) as resp:
                if resp.status not in (200, 206):
                    raise RuntimeError(f"HTTP {resp.status}")
                with open(path, "ab") as fh:
                    while pos <= end:
                        buf = resp.read(CHUNK)
                        if not buf:
                            break
                        fh.write(buf)
                        pos += len(buf)
                        with _lock:
                            _progress["bytes"] += len(buf)
            attempt = 0
        except Exception as exc:  # noqa: BLE001 - network flake, retry
            attempt += 1
            if attempt > RETRIES:
                raise RuntimeError(f"segment {i}: giving up after {RETRIES} "
                                   f"retries ({exc})") from exc
            backoff = min(60, 2 ** attempt)
            print(f"[seg{i}] {type(exc).__name__}: {exc} — retry in {backoff}s",
                  flush=True)
            time.sleep(backoff)


def reporter(stop):
    last = 0
    while not stop.wait(10):
        with _lock:
            done = _progress["bytes"]
        rate = done / max(1e-6, time.time() - _start) / 1e6
        print(f"downloaded {done / 1e9:.3f}/{TOTAL / 1e9:.3f} GB "
              f"({100 * done / TOTAL:.1f}%) avg {rate:.2f} MB/s", flush=True)
        last = done
    return last


def concat_and_hash():
    md5 = hashlib.md5()
    sha = hashlib.sha256()
    tmp = OUT + ".tmp"
    with open(tmp, "wb") as dst:
        for i in range(N_SEG):
            with open(part_path(i), "rb") as src:
                while True:
                    buf = src.read(CHUNK)
                    if not buf:
                        break
                    dst.write(buf)
                    md5.update(buf)
                    sha.update(buf)
    os.replace(tmp, OUT)
    return md5.hexdigest(), sha.hexdigest()


def verify(path):
    md5 = hashlib.md5()
    sha = hashlib.sha256()
    with open(path, "rb") as fh:
        while True:
            buf = fh.read(CHUNK)
            if not buf:
                break
            md5.update(buf)
            sha.update(buf)
    return md5.hexdigest(), sha.hexdigest()


def main():
    os.makedirs(PARTS, exist_ok=True)
    if os.path.exists(OUT) and os.path.getsize(OUT) == TOTAL:
        md5, sha = verify(OUT)
        print(f"existing file: {TOTAL} B md5={md5} sha256={sha}")
        return 0 if md5 == MD5 else 2

    threads = [threading.Thread(target=download_segment, args=(i,), daemon=True)
               for i in range(N_SEG)]
    for t in threads:
        t.start()
    stop = threading.Event()
    rep = threading.Thread(target=reporter, args=(stop,), daemon=True)
    rep.start()
    try:
        for t in threads:
            t.join()
    finally:
        stop.set()

    for i in range(N_SEG):
        start, end = seg_bounds(i)
        size = os.path.getsize(part_path(i)) if os.path.exists(part_path(i)) else 0
        if size != end - start + 1:
            print(f"segment {i} incomplete: {size} != {end - start + 1}",
                  flush=True)
            return 1
    print("all segments complete; concatenating + hashing ...", flush=True)
    md5, sha = concat_and_hash()
    print(f"file: {os.path.getsize(OUT)} B\n  md5:    {md5}\n  sha256: {sha}",
          flush=True)
    if md5 != MD5:
        print("MD5 MISMATCH — parts kept, final file removed; rerun to refetch",
              flush=True)
        os.remove(OUT)
        return 2
    for i in range(N_SEG):
        os.remove(part_path(i))
    print(f"OK  sha256={sha}", flush=True)
    return 0


if __name__ == "__main__":
    if "--verify" in sys.argv:
        md5, sha = verify(OUT)
        print(f"{os.path.getsize(OUT)} B\nmd5:    {md5}\nsha256: {sha}")
        sys.exit(0 if md5 == MD5 else 2)
    sys.exit(main())

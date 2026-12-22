#!/usr/bin/env python3
"""16-stream parallel HTTP Range downloader with resume and redirect resolution."""
import os
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path


def resolve_url_and_size(url: str, proxy: str = None):
    handlers = []
    if proxy:
        handlers.append(urllib.request.ProxyHandler({"http": proxy, "https": proxy}))
    opener = urllib.request.build_opener(*handlers)
    req = urllib.request.Request(url, method="HEAD", headers={"User-Agent": "Mozilla/5.0"})
    try:
        with opener.open(req, timeout=25) as resp:
            final_url = resp.geturl()
            cl = resp.headers.get("Content-Length")
            return final_url, int(cl) if cl else None, opener
    except Exception:
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0", "Range": "bytes=0-0"})
        with opener.open(req, timeout=25) as resp:
            final_url = resp.geturl()
            cr = resp.headers.get("Content-Range", "")
            total = int(cr.split("/")[-1]) if "/" in cr else None
            return final_url, total, opener


def download_chunk(opener, url: str, start: int, end: int, out_path: str, chunk_id: int, retries: int = 5):
    for attempt in range(retries):
        try:
            req = urllib.request.Request(
                url,
                headers={"User-Agent": "Mozilla/5.0", "Range": f"bytes={start}-{end}"},
            )
            with opener.open(req, timeout=45) as resp:
                data = resp.read()
            expected = end - start + 1
            if len(data) != expected:
                raise IOError(f"chunk {chunk_id}: got {len(data)} != {expected}")
            with open(out_path, "r+b") as f:
                f.seek(start)
                f.write(data)
            return len(data)
        except Exception as e:
            if attempt == retries - 1:
                raise
            time.sleep(1.5 * (attempt + 1))


def parallel_download(url: str, dest: str, workers: int = 16, chunk_mb: int = 4, proxy: str = None):
    dest_p = Path(dest)
    dest_p.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    final_url, total, opener = resolve_url_and_size(url, proxy=proxy)
    if not total or total < 1024 * 1024:
        # Small file: single GET
        req = urllib.request.Request(final_url, headers={"User-Agent": "Mozilla/5.0"})
        with opener.open(req, timeout=60) as r:
            dest_p.write_bytes(r.read())
        print(f"[fast_dl] {dest_p.name}: {dest_p.stat().st_size}B in {time.time()-t0:.1f}s", flush=True)
        return

    if dest_p.exists() and dest_p.stat().st_size == total:
        print(f"[fast_dl] {dest_p.name}: already complete ({total}B)", flush=True)
        return

    print(f"[fast_dl] {dest_p.name}: {total/1e6:.1f} MB ({workers} streams)...", flush=True)
    tmp_p = dest_p.with_suffix(dest_p.suffix + ".part")
    with open(tmp_p, "wb") as f:
        f.truncate(total)

    chunk_size = chunk_mb * 1024 * 1024
    ranges = []
    pos = 0
    cid = 0
    while pos < total:
        end = min(pos + chunk_size - 1, total - 1)
        ranges.append((cid, pos, end))
        pos = end + 1
        cid += 1

    done_bytes = 0
    last_print = t0
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(download_chunk, opener, final_url, s, e, str(tmp_p), i) for i, s, e in ranges]
        for fut in as_completed(futs):
            done_bytes += fut.result()
            now = time.time()
            if now - last_print > 5.0 or done_bytes == total:
                mbps = done_bytes / max(now - t0, 1e-3) / 1e6
                print(f"  {dest_p.name}: {done_bytes/1e6:.1f}/{total/1e6:.1f} MB ({mbps:.2f} MB/s)", flush=True)
                last_print = now

    if dest_p.exists():
        dest_p.unlink()
    tmp_p.rename(dest_p)
    elapsed = time.time() - t0
    print(f"[fast_dl] DONE {dest_p.name}: {total/1e6:.1f} MB in {elapsed:.1f}s ({total/1e6/elapsed:.2f} MB/s)", flush=True)


if __name__ == "__main__":
    url = sys.argv[1]
    dest = sys.argv[2]
    workers = int(sys.argv[3]) if len(sys.argv) > 3 else 16
    proxy = sys.argv[4] if len(sys.argv) > 4 and sys.argv[4] != "none" else None
    parallel_download(url, dest, workers=workers, proxy=proxy)

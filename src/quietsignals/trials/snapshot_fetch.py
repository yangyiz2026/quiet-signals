"""Pull only the tables we need from a remote AACT snapshot zip.

A snapshot zip is 0.6-3 GB, but we need only a few of its 52 tables. Zip
files keep a directory at the end that says where each member starts.
Storage servers support HTTP Range requests, so we read that directory,
then download only the byte ranges for the members we want. That cuts
traffic by roughly 90-95%.

Download links are pre-signed and expire 5 minutes after AACT issues
them, so each link must be used right away.

Usage:
    python -m quietsignals.trials.snapshot_fetch <snapshot_date> <signed_url>
"""
from __future__ import annotations

import io
import sys
import zipfile
from pathlib import Path

import requests

from ..common.http import ROOT

TABLES = ["studies.txt", "sponsors.txt", "calculated_values.txt", "designs.txt"]
OUT = ROOT / "data" / "raw" / "aact"


class HttpRangeFile(io.RawIOBase):
    """Read-only, seekable file object backed by HTTP Range requests."""

    def __init__(self, url: str, block: int = 8 << 20):
        self.url, self.pos, self.block = url, 0, block
        self.s = requests.Session()
        r = self.s.get(url, headers={"Range": "bytes=0-0"}, timeout=60)
        if r.status_code != 206:
            raise RuntimeError(f"server does not support ranges (HTTP {r.status_code}): {r.text[:200]}")
        self.size = int(r.headers["Content-Range"].split("/")[1])
        self._cache: dict[int, bytes] = {}
        self.bytes_read = 0

    def seekable(self): return True
    def readable(self): return True
    def tell(self): return self.pos

    def seek(self, off, whence=0):
        self.pos = {0: off, 1: self.pos + off, 2: self.size + off}[whence]
        return self.pos

    def _blk(self, i: int) -> bytes:
        if i not in self._cache:
            a = i * self.block
            b = min(a + self.block, self.size) - 1
            r = self.s.get(self.url, headers={"Range": f"bytes={a}-{b}"}, timeout=120)
            r.raise_for_status()
            self._cache = {i: r.content}  # keep only the latest block
            self.bytes_read += len(r.content)
        return self._cache[i]

    def readinto(self, buf):
        n = min(len(buf), self.size - self.pos)
        if n <= 0:
            return 0
        out, got = memoryview(buf), 0
        while got < n:
            i, off = divmod(self.pos, self.block)
            chunk = self._blk(i)[off: off + n - got]
            out[got: got + len(chunk)] = chunk
            got += len(chunk); self.pos += len(chunk)
        return n


def fetch(snapshot_date: str, url: str, tables: list[str] = TABLES) -> dict:
    dest = OUT / snapshot_date
    dest.mkdir(parents=True, exist_ok=True)
    f = HttpRangeFile(url)
    z = zipfile.ZipFile(io.BufferedReader(f, buffer_size=8 << 20))
    names = {Path(n).name: n for n in z.namelist()}
    report = {"zip_bytes": f.size, "members": len(names)}
    for t in tables:
        if t not in names:
            report[t] = "missing"
            continue
        with z.open(names[t]) as src, open(dest / t, "wb") as dst:
            while chunk := src.read(4 << 20):
                dst.write(chunk)
        report[t] = (dest / t).stat().st_size
    report["bytes_downloaded"] = f.bytes_read
    return report


if __name__ == "__main__":
    print(fetch(sys.argv[1], sys.argv[2]))

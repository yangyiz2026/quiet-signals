"""Polite, cached HTTP.

Every raw download is saved under data/raw/ so the pipeline can rebuild
from disk without hitting servers again, and so results stay reproducible
even if a source later changes or removes data.

SEC asks every client to identify itself. Set QS_USER_AGENT, e.g.
    export QS_USER_AGENT="Your Name your.email@umich.edu"
"""
from __future__ import annotations

import hashlib
import json
import os
import time
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[3]
RAW = ROOT / "data" / "raw"
UA = os.environ.get("QS_USER_AGENT", "quietsignals research project (set QS_USER_AGENT)")
_last_call: dict[str, float] = {}


def get(url: str, params: dict | None = None, min_interval: float = 0.25, retries: int = 4) -> requests.Response:
    host = url.split("/")[2]
    for attempt in range(retries):
        wait = min_interval - (time.time() - _last_call.get(host, 0))
        if wait > 0:
            time.sleep(wait)
        _last_call[host] = time.time()
        r = requests.get(url, params=params, headers={"User-Agent": UA}, timeout=60)
        if r.status_code in (429, 500, 502, 503):
            time.sleep(2 ** attempt * 2)
            continue
        r.raise_for_status()
        return r
    r.raise_for_status()
    return r


def cached_json(url: str, params: dict | None = None, subdir: str = "misc", **kw) -> dict:
    key = hashlib.sha1((url + json.dumps(params or {}, sort_keys=True)).encode()).hexdigest()[:16]
    path = RAW / subdir / f"{key}.json"
    if path.exists():
        return json.loads(path.read_text())
    data = get(url, params=params, **kw).json()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data))
    return data

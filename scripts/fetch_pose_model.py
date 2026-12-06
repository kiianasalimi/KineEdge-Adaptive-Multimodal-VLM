"""Download the pinned MediaPipe pose model and verify its SHA-256. Safe to re-run.

    uv run python scripts/fetch_pose_model.py
"""
from __future__ import annotations

import hashlib
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from kineedge.pose import MODEL_PATH, MODEL_SHA256, MODEL_URL  # noqa: E402


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> int:
    path = Path(MODEL_PATH)
    if path.is_file() and sha256(path) == MODEL_SHA256:
        print(f"ok: {path} already present, checksum matches")
        return 0
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".part")
    print(f"downloading {MODEL_URL}")
    with urllib.request.urlopen(MODEL_URL, timeout=60) as res, open(tmp, "wb") as out:
        out.write(res.read())
    got = sha256(tmp)
    if got != MODEL_SHA256:
        tmp.unlink()
        print(f"error: checksum mismatch (got {got}, expected {MODEL_SHA256}); nothing saved", file=sys.stderr)
        return 1
    tmp.replace(path)
    print(f"ok: saved {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

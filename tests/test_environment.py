"""Environment and source hygiene checks."""
import hashlib
import re
from pathlib import Path

import numpy as np
import pytest

from kineedge.pose import MODEL_PATH, MODEL_SHA256, PoseBackend

ROOT = Path(__file__).resolve().parent.parent
have_model = pytest.mark.skipif(not Path(MODEL_PATH).is_file(), reason="pose model not downloaded (scripts/fetch_pose_model.py)")


@have_model
def test_pose_model_is_the_pinned_file():
    assert hashlib.sha256(Path(MODEL_PATH).read_bytes()).hexdigest() == MODEL_SHA256


@have_model
def test_real_pose_model_runs_on_cpu():
    backend = PoseBackend()
    try:
        assert backend.infer(np.zeros((360, 640, 3), np.uint8), 1) is None  # nobody in an empty frame
        with pytest.raises(ValueError):
            backend.infer(np.zeros((360, 640, 3), np.uint8), 1)  # VIDEO mode needs increasing timestamps
    finally:
        backend.close()


def test_sources_contain_no_control_characters():
    # A regex in coach.py once held literal backspace bytes instead of \b and silently never matched.
    bad = re.compile(rb"[\x00-\x08\x0b\x0c\x0e-\x1f]")
    files = [p for d in ("kineedge", "web", "tests", "benchmarks", "scripts") for p in (ROOT / d).rglob("*")
             if p.suffix in {".py", ".js", ".html", ".css", ".json"}]
    assert files
    assert [str(p.relative_to(ROOT)) for p in files if bad.search(p.read_bytes())] == []

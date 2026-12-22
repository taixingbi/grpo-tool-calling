"""Checks against the downloaded raw data. Skipped when data/raw is absent."""
import hashlib
import json
from pathlib import Path

import pytest

from src.datasets.adapters import AdapterError, glaive_to_samples
from src.datasets.schema import validate_sample

ROOT = Path(__file__).resolve().parents[1]
MANIFESTS = ROOT / "data" / "manifests"
pytestmark = pytest.mark.data


def _manifests():
    return sorted(MANIFESTS.glob("*.json")) if MANIFESTS.exists() else []


@pytest.mark.parametrize("mf", _manifests(), ids=lambda p: p.stem)
def test_manifest_hashes_match(mf):
    m = json.loads(mf.read_text())
    for f in m["files"]:
        p = ROOT / f["path"]
        if not p.exists():
            pytest.skip(f"{p} not downloaded")
        assert hashlib.sha256(p.read_bytes()).hexdigest() == f["sha256"], p


def test_bfcl_converts_completely():
    import sys
    sys.path.insert(0, str(ROOT))
    from scripts.dataset_audit import load_bfcl
    samples, errs, n_raw, _ = load_bfcl()
    if samples is None:
        pytest.skip("bfcl not downloaded")
    assert sum(errs.values()) == 0 and len(samples) == n_raw
    # BFCL gold violates its own schemas in a small known fraction (see P0 audit); guard drift
    bad = sum(bool(validate_sample(s)) for s in samples)
    assert bad / len(samples) < 0.05


def test_glaive_sample_converts():
    p = ROOT / "data/raw/glaive_v2/glaive-function-calling-v2.json"
    if not p.exists():
        pytest.skip("glaive not downloaded")
    recs = json.loads(p.read_text())[:5000]
    n_err = n_ok = n_invalid = 0
    for i, r in enumerate(recs):
        try:
            for s in glaive_to_samples(r, i, "all"):
                n_ok += 1
                n_invalid += bool(validate_sample(s))
        except AdapterError:
            n_err += 1
    assert n_err / len(recs) < 0.005
    assert n_invalid / n_ok < 0.02

"""Download the Phase 0 audit datasets at pinned revisions and write sha256 manifests.

Small files only (~400 MB total). Model weights are NOT downloaded here; only the
Qwen tokenizer/chat-template files needed to check native tool-calling support.

Usage: python -I scripts/download_data.py [--only NAME ...]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

from huggingface_hub import hf_hub_download

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
MANIFESTS = ROOT / "data" / "manifests"

GORILLA_COMMIT = "6ea57973c7a6097fd7c5915698c54c17c5b1b6c8"
BFCL_PREFIX = "berkeley-function-call-leaderboard/bfcl_eval/data"
# Single-turn AST categories used for independent evaluation (multi-turn needs the BFCL executor).
BFCL_CATEGORIES = [
    "simple_python", "multiple", "parallel", "parallel_multiple", "irrelevance",
    "live_simple", "live_multiple", "live_parallel", "live_parallel_multiple",
    "live_irrelevance", "live_relevance",
]
BFCL_NO_ANSWER = {"irrelevance", "live_irrelevance", "live_relevance"}

SOURCES = {
    "xlam60k": {
        "kind": "hf_dataset", "repo": "Salesforce/xlam-function-calling-60k",
        "revision": "26d14ebfe18b1f7b524bd39b404b50af5dc97866",
        "files": ["xlam_function_calling_60k.json", "README.md"],
        "license": "cc-by-4.0", "gated": True,
    },
    "glaive_v2": {
        "kind": "hf_dataset", "repo": "glaiveai/glaive-function-calling-v2",
        "revision": "e7f4b6456019f5d8bcb991ef0dd67d8ff23221ac",
        "files": ["glaive-function-calling-v2.json", "README.md"],
        "license": "apache-2.0", "gated": False,
    },
    "xlam_irrelevance": {
        "kind": "hf_dataset", "repo": "MadeAgents/xlam-irrelevance-7.5k",
        "revision": "34323bf09efc7e4a394998a0fa91ff997617c369",
        "files": ["xlam-7.5k-irrelevancek.json", "README.md"],
        "license": "cc-by-4.0", "gated": False,
    },
    "when2call": {
        "kind": "hf_dataset", "repo": "nvidia/When2Call",
        "revision": "0582f7749df63a96fdc3070932e83e72396ace53",
        "files": ["train/when2call_train_sft.jsonl", "train/when2call_train_pref.jsonl",
                  "test/when2call_test_mcq.jsonl", "test/when2call_test_llm_judge.jsonl", "README.md"],
        "license": "cc-by-4.0", "gated": False,
    },
    "bfcl_v4": {
        "kind": "github", "repo": "ShishirPatil/gorilla", "revision": GORILLA_COMMIT,
        "files": [f"{BFCL_PREFIX}/BFCL_v4_{c}.json" for c in BFCL_CATEGORIES]
        + [f"{BFCL_PREFIX}/possible_answer/BFCL_v4_{c}.json"
           for c in BFCL_CATEGORIES if c not in BFCL_NO_ANSWER],
        "license": "apache-2.0", "gated": False,
    },
    # Phase 2: untouched confirmatory benchmark (D-024). Frozen by hash; NOT evaluated until the
    # final pre-specified comparison. live_relevance (16 items, no ground truth) lives in bfcl_v4.
    "bfcl_v4_confirm": {
        "kind": "github", "repo": "ShishirPatil/gorilla", "revision": GORILLA_COMMIT,
        "files": [f"{BFCL_PREFIX}/BFCL_v4_{c}.json" for c in ("simple_java", "simple_javascript")]
        + [f"{BFCL_PREFIX}/possible_answer/BFCL_v4_{c}.json" for c in ("simple_java", "simple_javascript")],
        "license": "apache-2.0", "gated": False,
    },
    # Phase 3: general-capability regression suite (evaluation only; never training data). ~0.84 MB.
    "gsm8k": {
        "kind": "hf_dataset", "repo": "openai/gsm8k", "revision": "740312add88f781978c0658806c59bc2815b9866",
        "files": ["main/test-00000-of-00001.parquet", "README.md"], "license": "mit", "gated": False,
    },
    "nq_open": {
        "kind": "hf_dataset", "repo": "google-research-datasets/nq_open", "revision": "5dd9790a83002ad084ddeb7c420dc716852c6f28",
        "files": ["nq_open/validation-00000-of-00001.parquet", "README.md"], "license": "cc-by-sa-3.0", "gated": False,
    },
    "ifeval": {
        "kind": "hf_dataset", "repo": "google/IFEval", "revision": "966cd89545d6b6acfd7638bc708b98261ca58e84",
        "files": ["ifeval_input_data.jsonl", "README.md"], "license": "apache-2.0", "gated": False,
    },
    "qwen25_1p5b_tokenizer": {
        "kind": "hf_model", "repo": "Qwen/Qwen2.5-1.5B-Instruct",
        "revision": "989aa7980e4cf806f80c7fef2b1adb7bc71aa306",
        "files": ["tokenizer_config.json", "tokenizer.json", "vocab.json", "merges.txt",
                  "config.json", "generation_config.json"],
        "license": "apache-2.0", "gated": False,
    },
}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def fetch(name: str, spec: dict) -> dict:
    out_dir = RAW / name
    out_dir.mkdir(parents=True, exist_ok=True)
    entries = []
    for rel in spec["files"]:
        dest = out_dir / Path(rel).relative_to(BFCL_PREFIX) if spec["kind"] == "github" else out_dir / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        if spec["kind"] == "github":
            url = f"https://raw.githubusercontent.com/{spec['repo']}/{spec['revision']}/{rel}"
            if not dest.exists():
                urllib.request.urlretrieve(url, dest)
        else:
            repo_type = "dataset" if spec["kind"] == "hf_dataset" else "model"
            if not dest.exists():
                p = hf_hub_download(spec["repo"], rel, repo_type=repo_type,
                                    revision=spec["revision"], local_dir=out_dir)
                assert Path(p).resolve() == dest.resolve(), (p, dest)
        entries.append({"path": str(dest.relative_to(ROOT)), "source_path": rel,
                        "bytes": dest.stat().st_size, "sha256": sha256(dest)})
        print(f"  {dest.relative_to(ROOT)}  {dest.stat().st_size/1e6:.2f} MB")
    manifest = {
        "name": name, "kind": spec["kind"], "repo": spec["repo"], "revision": spec["revision"],
        "license": spec["license"], "gated": spec["gated"],
        "downloaded_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "files": entries,
    }
    MANIFESTS.mkdir(parents=True, exist_ok=True)
    (MANIFESTS / f"{name}.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="*", default=None)
    args = ap.parse_args()
    failed = []
    for name, spec in SOURCES.items():
        if args.only and name not in args.only:
            continue
        print(f"[{name}] {spec['repo']}@{spec['revision'][:10]}")
        try:
            fetch(name, spec)
        except Exception as e:  # report and continue: one gated set must not block the rest
            print(f"  FAILED: {type(e).__name__}: {str(e)[:300]}")
            failed.append(name)
    if failed:
        print("failed:", failed)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())

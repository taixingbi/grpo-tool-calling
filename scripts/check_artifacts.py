"""Pre-push artifact check: staged files must not contain credentials, model weights, raw third-party
training-data rows, or oversized blobs. Exit 1 on any finding.
Usage: python scripts/check_artifacts.py [--all]   (--all: every tracked file, not only staged ones)"""
import re
import subprocess
import sys

# published before the Phase 4 policy; attributed in THIRD_PARTY_NOTICES.md
ALLOW = {"results/P2_manual_review_sample.jsonl"} | {
    f"results/p2_runs/{w}/{n}.run_summary.json" for w, n in
    [("w1", "p2_smoke_train"), ("w2", "p2_E1_train"), ("w2", "p2_E2_train"), ("w2", "p2_E3_train"),
     ("w2", "p2_E4_train"), ("w3", "p2_S20k_train")]}
SECRET = re.compile(rb"hf_[A-Za-z0-9]{30,}|sk-[A-Za-z0-9]{20,}|ghp_[A-Za-z0-9]{20,}|BEGIN [A-Z ]*PRIVATE KEY|AKIA[0-9A-Z]{16}")
THIRD_PARTY_ROW = re.compile(rb'"(sample_id|id)":\s*"(xlam60k|xlam_irrelevance|when2call|glaive)[-_:]')
BAD_SUFFIX = (".safetensors", ".bin", ".pt", ".pth", ".ckpt", ".parquet", ".gguf")
MAX_BYTES = 10_000_000
# per-episode / per-item run outputs of Phase 4 and later stay local (artifact policy D-043; P4-E incident D-054);
# aggregate JSON, logs, metadata and training logs are tracked
RUN_OUTPUT = re.compile(r"^results/p4[efgh]?_runs/.*\.jsonl$")
RUN_OUTPUT_ALLOW = re.compile(r"/train_log_[A-Za-z0-9]+\.jsonl$")


def main() -> int:
    cmd = ["git", "ls-files"] if "--all" in sys.argv else ["git", "diff", "--cached", "--name-only", "--diff-filter=AM"]
    files = [f for f in subprocess.run(cmd, capture_output=True, text=True, check=True).stdout.splitlines() if f]
    bad = []
    for f in files:
        try:
            data = open(f, "rb").read()
        except (FileNotFoundError, IsADirectoryError):
            continue
        if RUN_OUTPUT.search(f) and not RUN_OUTPUT_ALLOW.search(f):
            bad.append((f, "per-episode run output (keep local)"))
        if f.endswith(BAD_SUFFIX) or f.startswith(("data/raw/", "data/processed/", "checkpoints/")):
            bad.append((f, "weights/raw data path"))
        if len(data) > MAX_BYTES:
            bad.append((f, f"{len(data)} bytes"))
        if SECRET.search(data):
            bad.append((f, "credential pattern"))
        if f not in ALLOW and not f.endswith(".py") and THIRD_PARTY_ROW.search(data):
            bad.append((f, "raw third-party dataset row"))
    for f, why in bad:
        print(f"BLOCK {f}: {why}")
    print(f"checked {len(files)} files, {len(bad)} findings")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())

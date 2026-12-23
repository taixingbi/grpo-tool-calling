"""Build tokenized SFT mixtures (CPU). The GPU host trains on these exact token ids.

Sampling is nested and seeded: one fixed permutation per pool (seed 42), and every mixture takes a
prefix of it, so E4's xLAM rows are a subset of E3's, of E2's, of E1's. No-tool fraction = share of
no-tool rows in the final mixture. The combined list is shuffled with the same seed.

Writes data/processed/p2/mix/<name>.train.jsonl.gz (+ shared val files) and
data/manifests/derived/p2_mix_<name>.json (composition, token budget, sha256).

Usage: python -I scripts/p2_make_mixtures.py NAME --n 5000 --notool-frac 0.05 [--notool-pool when2call]
       python -I scripts/p2_make_mixtures.py --val          # shared validation files
"""
from __future__ import annotations

import argparse
import collections
import gzip
import hashlib
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.training.masking import TooLong, build_from_sample  # noqa: E402

POOLS = ROOT / "data" / "processed" / "p2"
MIX = POOLS / "mix"
MAN = ROOT / "data" / "manifests" / "derived"
TOK_DIR = ROOT / "data" / "raw" / "qwen25_1p5b_tokenizer"
SEED, MAX_LEN = 42, 2048


def load(pool: str, split: str) -> list[dict]:
    return [json.loads(l) for l in (POOLS / f"{pool}.{split}.jsonl").read_text().splitlines()]


def permuted(rows: list[dict]) -> list[dict]:
    idx = list(range(len(rows)))
    random.Random(SEED).shuffle(idx)
    return [rows[i] for i in idx]


def tokenize(tok, rows, kind):
    out, stats = [], collections.Counter()
    for s in rows:
        try:
            ex = build_from_sample(tok, s, max_len=MAX_LEN)
        except TooLong:
            stats["dropped_too_long"] += 1
            continue
        stats["boundary_inconsistent"] += not ex.boundary_consistent
        stats["tokens"] += ex.n_tokens
        stats["supervised_tokens"] += ex.n_supervised
        stats[f"rows_{kind}"] += 1
        out.append({"sample_id": s["sample_id"], "kind": kind,
                    "decision_type": s["metadata"].get("decision_type"),
                    "input_ids": ex.input_ids, "labels": ex.labels})
    return out, stats


def write_gz(path: Path, rows: list[dict]) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, "wt", compresslevel=6) as f:
        for r in rows:
            f.write(json.dumps(r, separators=(",", ":")) + "\n")
    # hash the uncompressed content (gzip headers carry mtime)
    h = hashlib.sha256()
    with gzip.open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("name", nargs="?")
    ap.add_argument("--n", type=int, default=5000)
    ap.add_argument("--notool-frac", type=float, default=0.0)
    ap.add_argument("--notool-pool", default="when2call")
    ap.add_argument("--val", action="store_true")
    args = ap.parse_args()
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(str(TOK_DIR))
    MAN.mkdir(parents=True, exist_ok=True)
    tpl_sha = hashlib.sha256(tok.chat_template.encode()).hexdigest()

    if args.val:
        man = {"chat_template_sha256": tpl_sha, "files": {}}
        for pool, n in (("xlam", 200), ("when2call", 200), ("xlam_irrelevance", 200), ("glaive_notool", 200)):
            rows, st = tokenize(tok, load(pool, "val")[:n], "tool" if pool == "xlam" else "notool")
            man["files"][f"val_{pool}"] = {"rows": len(rows), "sha256": write_gz(MIX / f"val_{pool}.jsonl.gz", rows),
                                           **dict(st)}
        (MAN / "p2_mix_val.json").write_text(json.dumps(man, indent=2) + "\n")
        print(json.dumps(man, indent=1))
        return 0

    n_nt = round(args.n * args.notool_frac)
    n_x = args.n - n_nt
    xl = permuted(load("xlam", "train"))
    nt = permuted(load(args.notool_pool, "train")) if n_nt else []
    if n_x > len(xl) or n_nt > len(nt):
        raise SystemExit(f"not enough rows: need xlam {n_x}/{len(xl)}, {args.notool_pool} {n_nt}/{len(nt)}")
    # take a little extra so that dropped (too long) rows are replaced deterministically
    tx, sx = tokenize(tok, xl[: n_x + 50], "tool")
    tn, sn = tokenize(tok, nt[: n_nt + 50], "notool") if n_nt else ([], collections.Counter())
    tx, tn = tx[:n_x], tn[:n_nt]
    if len(tx) < n_x or len(tn) < n_nt:
        raise SystemExit("too many over-length rows")
    rows = tx + tn
    random.Random(SEED).shuffle(rows)
    sha = write_gz(MIX / f"{args.name}.train.jsonl.gz", rows)
    comp = collections.Counter(r["decision_type"] for r in rows)
    man = {
        "name": args.name, "seed": SEED, "max_len": MAX_LEN, "chat_template_sha256": tpl_sha,
        "rows": len(rows), "xlam_rows": len(tx), "notool_rows": len(tn), "notool_pool": args.notool_pool if n_nt else None,
        "notool_fraction": round(len(tn) / len(rows), 4), "decision_types": dict(comp),
        "tokens": sum(len(r["input_ids"]) for r in rows),
        "supervised_tokens": sum(sum(l != -100 for l in r["labels"]) for r in rows),
        "tokens_tool_rows": sum(len(r["input_ids"]) for r in tx),
        "tokens_notool_rows": sum(len(r["input_ids"]) for r in tn),
        "max_row_tokens": max(len(r["input_ids"]) for r in rows),
        "dropped_too_long_in_candidates": sx["dropped_too_long"] + sn["dropped_too_long"],
        "boundary_inconsistent_rows": sx["boundary_inconsistent"] + sn["boundary_inconsistent"],
        "sample_ids_sha256": hashlib.sha256("\n".join(r["sample_id"] for r in rows).encode()).hexdigest(),
        "file": f"data/processed/p2/mix/{args.name}.train.jsonl.gz", "content_sha256": sha,
        "pool_manifest_sha256": hashlib.sha256((MAN / "p2_sft_data.json").read_bytes()).hexdigest(),
    }
    (MAN / f"p2_mix_{args.name}.json").write_text(json.dumps(man, indent=2) + "\n")
    print(json.dumps({k: man[k] for k in ("name", "rows", "xlam_rows", "notool_rows", "tokens",
                                          "supervised_tokens", "max_row_tokens", "boundary_inconsistent_rows")}))
    return 0


if __name__ == "__main__":
    sys.exit(main())

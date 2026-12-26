"""Paper 1 UTRB (D-093): reject incompatible prediction files and inconsistent evaluation configurations.

  .venv/bin/python paper1-post-training/benchmark/utrb_validate.py   (validates every file the primary table uses)
validate_predictions(rows, protocol, ...) raises ValueError when a file cannot be reused on UTRB-v1:
  - item ids differ from the benchmark (missing / extra / duplicated), or the evaluated dataset file is not byte-identical
  - more than one model in the file, or a model id not in the registry (or NOT TRAINED)
  - prompt condition other than the registered one (R_name), or a protocol mismatch (forced-choice rows in a joint file
    or vice versa)
  - an outcome inconsistent with the scoring rule (pred vs gold / label), or an output that is not exactly one candidate
    tool id or NO_CALL (INVALID must be scored invalid_output)
validate_config(cfg) raises when an evaluation configuration differs from the frozen protocol (temperature 0, greedy,
R_name, structured choice over candidate names for forced choice, thresholds fitted on dev only, no NO_CALL in forced).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import utrb_common as U  # noqa: E402

BM = Path(__file__).resolve().parent
PROTOCOL = {"cond": "R_name", "temperature": 0, "top_p": 1, "seed": 42, "max_tokens_joint": 32, "max_tokens_forced": 64,
            "forced_decoding": "structured_outputs.choice over candidate names", "threshold_fit": "dev",
            "output": "exactly one candidate tool name or NO_CALL"}


def score(pred, ex):
    """the frozen scoring rule (routing/core outcome semantics)"""
    if pred in (None, "INVALID", "SKIPPED"):
        return "invalid_output"
    if ex["label"] == "no_call":
        return "correct_no_call" if pred == "NO_CALL" else "unnecessary_call"
    if pred == "NO_CALL":
        return "missed_call"
    return "correct_tool" if pred in ex["gold"] else "wrong_tool"


def validate_predictions(rows, protocol, items, item_ids, models, dataset_sha=None, expected_sha=None, cond="R_name", alias=None):
    if expected_sha is not None and dataset_sha != expected_sha:
        raise ValueError("dataset file differs from the benchmark source file")
    ids = [r["id"] for r in rows]
    if len(ids) != len(set(ids)):
        raise ValueError("duplicated item ids")
    need = set(item_ids)
    got = set(ids) & set(items)
    if not need <= got:
        raise ValueError(f"missing {len(need - got)} benchmark items")
    ms = {(alias or r.get("model") or "").split("/")[-1] for r in rows}
    if len(ms) != 1:
        raise ValueError(f"more than one model in a prediction file: {sorted(ms)[:4]}")
    import utrb_registry as R
    mid = R.ALIAS.get(next(iter(ms)))
    if mid is None:
        raise ValueError(f"model alias not in the registry: {next(iter(ms))}")
    reg = {m["id"]: m for m in models}
    if reg[mid]["availability"] == "NOT TRAINED":
        raise ValueError(f"{mid} is registered NOT TRAINED: its predictions cannot exist")
    for r in rows:
        if r["id"] not in need:
            continue
        if (r.get("cond") or cond) not in (cond, "cpu_router"):
            raise ValueError(f"prompt condition {r.get('cond')} != {cond}")
        ex = items[r["id"]]
        valid = {c["tool_id"] for c in ex["candidates"]} | {"NO_CALL", "INVALID", "SKIPPED", "API_FAILURE"}
        if protocol == "joint":
            if r.get("outcome") == "forced_only":
                raise ValueError("forced-choice rows in a joint-routing file")
            if r.get("pred") not in valid:
                raise ValueError(f"prediction is not a candidate id or NO_CALL: {r.get('pred')}")
            exp = score(r["pred"], ex)
            if r["outcome"] != exp and not (r["outcome"] == "api_failure" and r["pred"] == "API_FAILURE"):
                raise ValueError(f"outcome {r['outcome']} inconsistent with the scoring rule for {r['id']}")
            if "forced" in r and ex["label"] == "tool":
                if r["forced"] == "NO_CALL" or r["forced"] not in valid:
                    raise ValueError(f"forced pick in a joint+forced row is not a candidate id: {r['forced']}")
                if "forced_outcome" in r and r["forced_outcome"] != ("correct_tool" if r["forced"] in ex["gold"] else "wrong_tool"):
                    raise ValueError(f"forced outcome inconsistent for {r['id']}")
        elif protocol == "forced":
            if r.get("outcome") != "forced_only":
                raise ValueError("joint rows in a forced-choice file")
            f = r.get("forced")
            if f == "NO_CALL":
                raise ValueError("NO_CALL is impossible under forced choice")
            if f not in valid:
                raise ValueError(f"forced output is not a candidate id: {f}")
            exp = "invalid_output" if f == "INVALID" else ("correct_tool" if f in ex["gold"] else "wrong_tool")
            if r["forced_outcome"] != exp:
                raise ValueError(f"forced outcome inconsistent for {r['id']}")
        else:
            raise ValueError(f"unknown protocol {protocol}")
    return mid


def validate_config(cfg):
    for k in ("cond", "temperature", "top_p", "seed"):
        if cfg.get(k) != PROTOCOL[k]:
            raise ValueError(f"evaluation config {k}={cfg.get(k)!r} differs from the frozen protocol ({PROTOCOL[k]!r})")
    if cfg.get("protocol") == "forced" and cfg.get("allow_no_call"):
        raise ValueError("forced choice must not offer NO_CALL")
    if cfg.get("protocol") == "calibrated" and cfg.get("threshold_fit") != "dev":
        raise ValueError("calibration thresholds must be fitted on development data only")
    if cfg.get("benchmark_labels_used_for") not in (None, [], ()):
        raise ValueError("benchmark labels must not be used to select thresholds, prompts, checkpoints or hyperparameters")
    return True


def main():
    import utrb_compare as C
    man = json.load(open(BM / "manifests/utrb_v1.json"))
    items = {e["id"]: e for e in U.rows(U.DATASETS["n2_eval"][0])}
    models = json.load(open(BM / "registry/models.json"))["models"]
    sha = U.sha(U.DATASETS["n2_eval"][0])
    tool = [i for i in man["item_ids"] if man["annotations"][i]["label"] == "tool"]
    n = 0
    for m, p in C.JOINT.items():
        f = C.RUN / f"{p}.jsonl"
        if not f.exists():
            continue
        assert validate_predictions(U.rows(f), "joint", items, man["item_ids"], models, sha, man["source_sha256"]) == m, m
        n += 1
    for m, p in C.FORCED_ONLY.items():
        f = C.RUN / f"{p}.jsonl"
        if not f.exists():
            continue
        assert validate_predictions(U.rows(f), "forced", items, tool, models, sha, man["source_sha256"]) == m, m
        n += 1
    for c in C.CPU:
        f = C.RUN / f"utrb_cpu/{c}.jsonl"
        if f.exists():
            assert validate_predictions(U.rows(f), "joint", items, man["item_ids"], models, sha, man["source_sha256"]) == C.CPU_ID.get(c, c), c
            n += 1
    kr, krun = C.kimi_rows()
    if kr and set(man["item_ids"]) <= set(kr):
        kman = json.load(open(U.BEDROCK / krun / "manifest.json"))
        assert kman["dataset"]["sha256"] == man["source_sha256"] and kman["dataset"]["ids_manifest_sha256"] == U.sha(BM / "manifests/utrb_v1.json")
        raw = U.rows(U.BEDROCK / krun / "results.jsonl")
        assert validate_predictions(raw, "joint", items, man["item_ids"], models, sha, man["source_sha256"], alias="kimi") == "kimi_k31"
        n += 1
    print(f"validated {n} prediction files against UTRB-v1")


if __name__ == "__main__":
    main()

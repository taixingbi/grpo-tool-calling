"""Paper 1 UTRB (D-093): prediction registry and coverage matrix (CPU; reads only).

  .venv/bin/python paper1-post-training/benchmark/utrb_coverage.py
    -> paper1-post-training/benchmark/registry/predictions.json, results/UTRB_coverage.json
Scans every stored prediction file (results/pt_runs, results/paper1_runs, bedrock-runtime tool_routing runs) and records:
model alias -> registry id, dataset (by item-id membership), rows, protocol (joint greedy / forced choice / P1-B), prompt
condition, and whether the dataset file is byte-identical to the one evaluated (sha256 recorded at run time or in the
dataset's creation manifest). A (model, benchmark, protocol) cell is reusable only if ids, prompt condition, protocol,
dataset file and checkpoint all match (validate.py enforces the same rules).
"""
from __future__ import annotations

import collections
import glob
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import utrb_common as U  # noqa: E402
import utrb_registry as R  # noqa: E402

BM = Path(__file__).resolve().parent
EXTRA = {"pt_f_perturb": U.PT / "f_perturb.jsonl", "pt_f_scale_position": U.PT / "f_scale_position.jsonl", "pt_f_latency": U.PT / "f_latency.jsonl",
         "n2_final_confirm_hard": U.PT / "n2/final_confirm_hard.jsonl", "n2_final_scale_k50_100": U.PT / "n2/final_scale_k50_100.jsonl"}


def creation_shas():
    """dataset sha256 recorded when each dataset was built or evaluated"""
    rec = collections.defaultdict(set)
    for f in glob.glob(str(U.ROOT / "data/manifests/derived/*.json")) + glob.glob(str(U.ROOT / "results/PT_*freeze*.json")):
        def walk(o):
            if isinstance(o, dict):
                for k, v in o.items():
                    if isinstance(v, str) and len(v) == 64 and ("sha" in k.lower()):
                        rec[v].add(Path(f).name)
                    walk(v)
            elif isinstance(o, list):
                for v in o:
                    walk(v)
        walk(json.load(open(f)))
    return rec


def main():
    sets = {**{k: p for k, (p, _) in U.DATASETS.items()}, **U.DEV_SETS, **EXTRA}
    id2ds, sizes, shas, content = collections.defaultdict(list), {}, {}, {}
    for name, p in sets.items():
        rs = U.rows(p)
        sizes[name] = len(rs)
        shas[name] = U.sha(p)
        for e in rs:
            id2ds[e["id"]].append(name)
            key = json.dumps([e["request"], e["candidates"], e["gold"]], sort_keys=True)
            if e["id"] in content and content[e["id"]] != key:
                raise SystemExit(f"item id {e['id']} has different content in two datasets: ids cannot identify items")
            content[e["id"]] = key
    rec = creation_shas()
    kimi_sha = {}
    files = []
    for f in sorted(glob.glob(str(U.ROOT / "results/pt_runs/**/*.jsonl"), recursive=True) + glob.glob(str(U.ROOT / "results/paper1_runs/**/*.jsonl"), recursive=True)):
        files.append(("local", Path(f)))
    for d in sorted(glob.glob(str(U.BEDROCK / "*/"))):
        files.append(("kimi", Path(d) / "results.jsonl"))
        m = json.load(open(Path(d) / "manifest.json"))
        kimi_sha[str(Path(d) / "results.jsonl")] = (m["dataset"]["sha256"], m.get("prompt", {}).get("mode"))
    preds = []
    for kind, f in files:
        try:
            rs = U.rows(f)
        except Exception:
            continue
        rs = [r for r in rs if isinstance(r, dict) and "id" in r]
        if not rs:
            continue
        cnt = collections.Counter(d for r in rs for d in id2ds.get(r["id"], []))
        if not cnt:
            continue
        ds = cnt.most_common(1)[0][0]
        if kind == "kimi":
            alias, cond = "kimi", {"zero": "P1-B zero"}.get(kimi_sha[str(f)][1], kimi_sha[str(f)][1])
            ds_ok = kimi_sha[str(f)][0] == shas.get("baseline_confirm" if "bench/confirm" in str(f) else ds) or kimi_sha[str(f)][0] in (shas[ds], shas.get("baseline_confirm"))
        else:
            alias = (rs[0].get("model") or f.name.split(".")[1]).split("/")[-1]
            cond = rs[0].get("cond") or ("P1-B" if "paper1_runs" in str(f) else None)
            ds_ok = shas[ds] in rec or ds in ("n9_diag", "n9_dev")
        if "paper1_runs" in str(f) and kind == "local":
            alias = f.stem.split(".")[0] if "cpu" in str(f) else ("Qwen2.5-7B-Instruct" if "q7b" in f.name else alias)
            cond = "P1-B" if "cpu" in str(f) else "P1-B zero"
        forced_only = all(r.get("outcome") == "forced_only" for r in rs)
        prot = "forced_choice" if forced_only else ("joint+forced" if any("forced" in r for r in rs) else "joint")
        for ds in [d for d, n in cnt.items() if n]:
          ids = {r["id"] for r in rs if ds in id2ds.get(r["id"], [])}
          ds_ok_ = ds_ok if ds == cnt.most_common(1)[0][0] else (shas[ds] in rec or ds_ok)
          preds.append({"file": str(f.relative_to(U.ROOT.parent.parent)) if kind == "kimi" else str(f.relative_to(U.ROOT)), "sha256": U.sha(f),
                      "alias": alias, "model_id": R.ALIAS.get(alias, "non-selected checkpoint / phase alias"),
                      "dataset": ds, "rows": len(rs), "items_matched": len(ids), "dataset_items": sizes[ds],
                      "protocol": prot, "cond": cond, "dataset_sha_verified": bool(ds_ok_),
                      "has_call_scores": any(r.get("p_call") is not None for r in rs), "has_latency": any("latency_a" in r or "latency_ms" in r or "latency_s" in r for r in rs)})
    (BM / "registry").mkdir(exist_ok=True)
    (BM / "registry/predictions.json").write_text(json.dumps({"decision": "D-093", "files": preds}, indent=1) + "\n")
    # ---- coverage on the primary benchmark UTRB-v1
    man = json.load(open(BM / "manifests/utrb_v1.json"))
    prim = set(man["item_ids"])
    tool = {i for i in prim if man["annotations"][i]["label"] == "tool"}
    models = json.load(open(BM / "registry/models.json"))["models"]

    def cells(ds, ids_all, ids_tool, want_cond="R_name"):
        out = {}
        for m in models:
            mid = m["id"]
            got = {"joint": set(), "forced": set()}
            ok_cond, right_cond = True, False
            for p in preds:
                if p["model_id"] != mid or p["dataset"] != ds:
                    continue
                pc = p["cond"] or "R_name"
                if m["family"] == "traditional" and pc == "cpu_router" and ds == "n2_eval":
                    pc = want_cond                     # CPU routers: same items / candidates / scoring, method-specific input processing
                if pc != want_cond:
                    ok_cond = False
                    continue
                if not p["dataset_sha_verified"]:
                    continue
                right_cond = True
                rs = U.rows(U.ROOT.parent.parent / p["file"] if p["file"].startswith("model-serving") else U.ROOT / p["file"])
                if p["protocol"] in ("joint", "joint+forced"):
                    got["joint"] |= {r["id"] for r in rs if r["id"] in ids_all and r.get("outcome") not in (None, "skipped")}
                if p["protocol"] in ("forced_choice", "joint+forced"):
                    got["forced"] |= {r["id"] for r in rs if r["id"] in ids_tool and (r.get("forced_outcome") or r.get("forced"))}
            row = {}
            for prot, need in (("joint", ids_all), ("forced", ids_tool)):
                n = len(got[prot] & need)
                if m["availability"] == "NOT TRAINED":
                    st = "NOT TRAINED"
                elif m["family"] in ("calibrated", "combined"):
                    st = "DERIVABLE (CPU, from components)"
                elif m["family"] == "frontier" and prot == "forced":
                    st = "INCOMPATIBLE PROTOCOL (no constrained decoding via Bedrock)"
                elif m["family"] == "traditional" and prot == "forced":
                    st = "COMPLETE (argmax score)" if n == len(need) else "DERIVABLE (CPU, argmax score)"
                elif not ok_cond and not right_cond and n == 0:
                    st = "INCOMPATIBLE PROTOCOL"
                elif n == len(need):
                    st = "COMPLETE"
                elif n > 0:
                    st = "PARTIALLY COMPLETE"
                elif m["family"] == "traditional":
                    st = "MISSING (CPU-runnable)"
                elif m["availability"].startswith("CHECKPOINT UNAVAILABLE"):
                    st = "CHECKPOINT UNAVAILABLE"
                else:
                    st = "MISSING"
                row[prot] = {"status": st, "items": n, "needed": len(need)}
            out[mid] = row
        return out
    cov = {"primary_utrb_v1": cells("n2_eval", prim, tool)}
    for ds, cond in (("pt_test", "R_name"), ("pt_confirm_r1", "R_name"), ("pt_f_scale", "R_name"), ("baseline_confirm", "R_name"),
                     ("baseline_confirm", "P1-B zero"), ("baseline_confirm", "P1-B")):
        rs = U.rows(sets[ds])
        cov[f"{ds}|{cond}"] = cells(ds, {e["id"] for e in rs}, {e["id"] for e in rs if e.get("label") == "tool"}, cond)
    res = {"decision": "D-093", "primary_items": len(prim), "primary_tool_items": len(tool), "coverage": cov,
           "prediction_files": len(preds), "files_by_dataset": dict(collections.Counter(p["dataset"] for p in preds))}
    (U.ROOT / "results/UTRB_coverage.json").write_text(json.dumps(res, indent=1) + "\n")
    for ds, c in cov.items():
        print("==", ds)
        for mid, r in c.items():
            print(f"  {mid:20s} joint {r['joint']['status']:35s} {r['joint']['items']:5d}/{r['joint']['needed']:5d}   forced {r['forced']['status']:30s} {r['forced']['items']}/{r['forced']['needed']}")


if __name__ == "__main__":
    main()

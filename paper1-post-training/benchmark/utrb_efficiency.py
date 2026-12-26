"""Paper 1 UTRB (D-094): efficiency on UTRB-v1 (CPU; reads stored rows and run logs) -> results/UTRB_efficiency.json

MEASURED (each in its own environment; not hardware-normalised):
  latency   per-request wall time of the joint-routing request (local: `latency_a`, workstation -> SSH tunnel -> vLLM on
            one RTX 3090 with 48 concurrent client workers inside a maintenance window; 7B: the shared service, conservative
            concurrency; Kimi: Bedrock successful-attempt `latency_ms` and end-to-end `total_ms` incl. retries, concurrency 4,
            120 requests / min client limit; CPU routers: per-item CPU time on one workstation core)
  throughput items per second of the producing run (from the pt_eval log line of the N2-eval run; requests per item = 2
            when joint + forced were collected together)
  tokens    prompt / output tokens per request (local: vLLM usage; Kimi: Bedrock usage incl. reasoning and cache tokens)
  GPU memory peak used memory of the producing window (nvidia-smi log)
ESTIMATED: cost per 1,000 routing decisions. Local: PT-F4 formula, GPU $0.50 / h at 30% utilisation (reference assumption)
  / (joint requests per second). Kimi: measured tokens x "Kimi K3" list prices (K3.1 not listed) = the run's cost_usd; a proxy,
  not billing. CPU routers: ~0 (one core).
"""
from __future__ import annotations

import csv
import glob
import json
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import utrb_common as U  # noqa: E402
import utrb_compare as C  # noqa: E402
import utrb_registry as R  # noqa: E402

RUN = U.ROOT / "results/pt_runs"
GPU_H, UTIL = 0.50, 0.30


def log_rates():
    """alias -> (items/s, requests per item) from pt_eval log lines of N2-eval runs (n = 3000)"""
    out = {}
    for f in ("n4/local.log", "n4g/local.log", "utrb_w1/local.log", "utrb7b/run.log"):
        p = RUN / f
        if not p.exists():
            continue
        cur = ""
        for line in open(p):
            if "job[" in line and "pt_eval" in line:
                cur = line
            m = re.search(r'(\{"model": .*\})', line)
            if m:
                d = json.loads(m.group(1))
                if d.get("n") == 3000:
                    both = "--forced" in cur and "--forced-only" not in cur
                    out[d["model"].split("/")[-1]] = (d["rows_per_s"], 2 if both else 1, f)
    return out


def gpu_peak(window):
    best = 0
    for f in glob.glob(str(RUN / f"{window}/*.gpu.csv")):
        for row in csv.reader(open(f)):
            try:
                best = max(best, float(str(row[1]).strip().split()[0]))
            except (ValueError, IndexError):
                pass
    return best or None


def main():
    man = json.load(open(C.BM / "manifests/utrb_v1.json"))
    ids = man["item_ids"]
    rates = log_rates()
    alias_of = {m: p.split("/")[-1].split(".R_name")[0].split(".", 1)[1] for m, p in C.JOINT.items()}
    window_of = {m: p.split("/")[0] for m, p in C.JOINT.items()}
    res = {}
    for m, p in C.JOINT.items():
        f = RUN / f"{p}.jsonl"
        if not f.exists():
            continue
        rs = {r["id"]: r for r in U.rows(f)}
        lat = [rs[i]["latency_a"] for i in ids if rs[i].get("latency_a") is not None]
        a = alias_of[m]
        r = {"environment": "shared 7B vLLM service (other users possible)" if m == "qwen7b_base" else "vLLM 0.17.1, 1 x RTX 3090, LoRA, 48 workers, maintenance window",
             "latency_s": dict(zip(("p50", "p95", "p99"), [round(float(np.quantile(lat, q)), 3) for q in (.5, .95, .99)])) if lat else None,
             "prompt_tokens_mean": round(float(np.mean([rs[i]["n_prompt"] for i in ids])), 1), "output_tokens_mean": round(float(np.mean([rs[i]["n_out"] for i in ids])), 2)}
        if a in rates:
            ips, rpi, src = rates[a]
            r.update(items_per_s=ips, requests_per_item=rpi, joint_requests_per_s_est=round(ips * rpi, 1), throughput_source=src)
            r["cost_per_1k_usd_est"] = round(GPU_H / (ips * rpi * 3600 * UTIL) * 1000, 4)
            if m == "qwen7b_base":
                r["cost_note"] = "shared service at 8 conservative workers (not its capacity; PT-F4 measured 17.6 req/s at 16 workers): indicative only"
        r["gpu_peak_mib_window"] = gpu_peak(window_of[m]) if m != "qwen7b_base" else "shared (~20 GB resident)"
        res[m] = r
    kr, krun = C.kimi_rows()
    if krun:
        s = json.load(open(U.BEDROCK / krun / "summary.json"))
        rs = [kr[i] for i in ids if i in kr]
        ok = [x for x in rs if x.get("ok")]
        e = s["efficiency"]
        res["kimi_k31"] = {"environment": "Bedrock us-east-1, concurrency 4, 120 req/min client limit, internet",
                           "latency_s": {k: round(v / 1000, 3) for k, v in e["latency_ms_successful_attempt"].items()},
                           "latency_s_end_to_end": {k: round(v / 1000, 3) for k, v in e["latency_ms_total_incl_retries"].items()},
                           "items_per_s": e.get("throughput_successful_req_per_s"), "input_tokens_incl_cache_mean": round(e["input_tokens_all_incl_cache"] / len(rs), 1),
                           "output_tokens_incl_reasoning_mean": round(e["output_tokens_incl_reasoning"] / len(rs), 1),
                           "cost_usd_run_est": round(sum(x.get("cost_usd") or 0 for x in rs), 3),
                           "cost_per_1k_usd_est": round(1000 * sum(x.get("cost_usd") or 0 for x in rs) / len(rs), 3),
                           "retries": s["reliability"].get("retries_total"), "throttled_attempts": s["reliability"].get("throttled_attempts"),
                           "truncated": s["reliability"].get("truncated"), "api_failures": len(rs) - len(ok), "run": krun,
                           "price_source": e["price_usd_per_mtok"]["source"]}
    for c in C.CPU:
        mp = RUN / f"utrb_cpu/{c}.meta.json"
        if mp.exists():
            meta = json.load(open(mp))
            emb_ms = 20.0 if c in ("embedding", "supervised_lr_emb") else 0.0   # bge-m3 request embedding on CPU (18.4 s / 920 texts)
            res[C.CPU_ID.get(c, c)] = {"environment": "workstation CPU, one core", "latency_s": {"p50": round((meta["ms_per_item_cpu_one_core"] + emb_ms) / 1000, 6)},
                                       "request_embedding_ms_included": emb_ms,
                                       "items_per_s": round(1000 / meta["ms_per_item_cpu_one_core"], 0), "cost_per_1k_usd_est": 0.0,
                                       "note": "latency includes ~20 ms bge-m3 request embedding (CPU, batch 32) for embedding-based routers"}
    train = {"sft_orig": 0.35, "sft_orig_s43": 0.35, "sft_orig_s44": 0.35, "grpo_orig": 0.61, "grpo_orig_s43": 0.61, "grpo_orig_s44": 0.61,
             "grpo_extended": 1.22, "sft_then_grpo": "0.35 + ~0.2 (est.)", "grpo_filtered": "0.35 + ~0.2 (est.)", "sft_ctrl": 0.39, "sft_hn": 0.40,
             "sft_hn_merged": 0.40, "sft_cur": 0.30, "grpo_uni": 0.90, "grpo_dyn": 0.90, "grpo_anc": 0.90}
    for m, v in train.items():
        if m in res:
            res[m]["training_gpu_hours"] = v
    out = {"decision": "D-094", "assumptions": {"local_gpu_usd_per_hour": GPU_H, "utilisation": UTIL, "formula": "PT-F4"}, "methods": res}
    (U.ROOT / "results/UTRB_efficiency.json").write_text(json.dumps(out, indent=1, default=float) + "\n")
    for m, r in res.items():
        print(m, r.get("latency_s"), r.get("items_per_s"), r.get("cost_per_1k_usd_est"))


if __name__ == "__main__":
    main()

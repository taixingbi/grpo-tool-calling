"""Paper 1 Unified Tool Routing Benchmark (UTRB, D-093): shared definitions (CPU; reads only).

Datasets, training sets per model, tool groups / held-out families, embeddings and text-overlap helpers used by
utrb_audit.py (inventory + contamination), utrb_coverage.py (prediction registry), utrb_compare.py and utrb_quality.py.
"""
from __future__ import annotations

import collections
import hashlib
import json
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
for p in ("", "paper1-tool-routing", "paper1-tool-routing/scripts", "paper1-post-training/data"):
    if str(ROOT / p) not in sys.path:
        sys.path.insert(0, str(ROOT / p))
PROC, PT = ROOT / "data/processed/paper1", ROOT / "data/processed/pt"
BEDROCK = ROOT.parent.parent / "model-serving/bedrock-runtime/results/tool_routing"

# evaluation datasets (name -> path, role); the reported sizes in the brief are verified by utrb_audit.py
DATASETS = {
    "baseline_confirm": (PROC / "bench/confirm.jsonl", "Original Tool Routing Baseline confirm (P1-B)"),
    "pt_test": (PT / "test.jsonl", "Original Paper 1 sealed test (PT, D-076)"),
    "pt_confirm_r1": (PT / "confirm.jsonl", "Paper 1 replication confirm split (PT-R1, D-079)"),
    "pt_f_scale": (PT / "f_scale.jsonl", "Historical candidate-scale benchmark (PT-F, D-081 / D-083)"),
    "n2_eval": (PT / "n2/eval.jsonl", "N2 hard-negative eval (D-085; inspected since D-086)"),
    "n9_diag": (PT / "n9/diag.jsonl", "N9 controlled-density diagnostic (D-092; sealed, never evaluated)"),
    "confirm2": (PT / "n8/confirm2.jsonl", "N2-confirm2 final confirmation (D-090; sealed, never evaluated)"),
}
DEV_SETS = {"baseline_dev": PROC / "bench/dev.jsonl", "pt_dev": PT / "dev.jsonl", "n2_dev": PT / "n2/dev.jsonl", "n9_dev": PT / "n9/dev.jsonl"}
LICENSE = {"xlam60k": "CC BY 4.0", "xlam_irrelevance": "CC BY 4.0", "when2call_train": "CC BY 4.0", "when2call": "CC BY 4.0",
           "glaive_v2": "Apache 2.0", "bfcl_v4": "Apache 2.0"}


def licence(source):
    """licence of a provenance source (BFCL subsets Apache 2.0; When2Call CC BY 4.0; env_* = project-generated tasks)"""
    if source is None:
        return "unknown"
    if source in LICENSE:
        return LICENSE[source]
    if source.startswith("bfcl"):
        return "Apache 2.0"
    if source.startswith("when2call"):
        return "CC BY 4.0"
    if source.startswith("env_"):
        return "project-generated (repository licence)"
    return "unknown"

# training data of every trained method (request-level and tool-level contamination)
TRAIN = {
    "pt_sft": [PT / "train_sft.jsonl"],                    # original SFT (seeds 42 / 43 / 44; P1200 / P2400 are subsets)
    "pt_grpo": [PT / "train_grpo.jsonl"],                  # GRPO from base (C), extended C300; filtered D2 is a subset
    "n2_hn": [PT / "n2/train_hn.jsonl"],
    "n2_ctrl": [PT / "n2/train_ctrl.jsonl"],
    "n2_cur": [PT / "n2/train_hn_cur.jsonl"],
    "n2_grpo_pool": [PT / "n2/grpo_pool_hn.jsonl"],
    "n9_train": [PT / "n9/train.jsonl"],
    "baseline_train": [PROC / "bench/train.jsonl"],        # CPU supervised baselines (P1-B)
}


def sha(p) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def rows(p):
    with open(p) as f:
        return [json.loads(l) for l in f]


def pid(e):
    return (e.get("provenance") or {}).get("pid") or e.get("pid")


@lru_cache(None)
def registry():
    """(reg, M, E, group array, is_held array, name2idx) exactly as N2 / N9 (pt_n9_build)"""
    import p1b_build as PB
    from pt_build import BASELINE_FILES
    from pt_n9_build import families, load_registry
    from routing.core import norm_name
    reg, M = load_registry()
    exposed = set()
    for f in BASELINE_FILES:
        for l in open(f):
            for c in json.loads(l)["candidates"]:
                exposed.add(norm_name(c["name"]))
    grp = np.array(["seen" if PB.tool_group(t["name"]) == "seen" else ("dev_unseen" if PB.tool_group(t["name"]) == "unseen" else
                    ("exposed" if norm_name(t["name"]) in exposed else "test_unseen")) for t in reg])
    _, is_held = families(reg, M, grp)
    E = {(t["name"], t["description"]): M[i] for i, t in enumerate(reg)}
    n2i = {}
    for i, t in enumerate(reg):
        n2i.setdefault((t["name"], t["description"]), i)
    held_names = {norm_name(reg[i]["name"]) for i in np.flatnonzero(is_held)}
    return reg, M, E, grp, is_held, n2i, held_names


def gold_tool(e):
    if e.get("label") != "tool":
        return None
    return next((c for c in e["candidates"] if c["tool_id"] in e["gold"]), None)


def density70(e):
    """number of distractors with bge-m3 cosine >= 0.70 to the gold (N7-E definition); None if not computable"""
    _, _, E, *_ = registry()
    g = gold_tool(e)
    if g is None or (g["name"], g["description"]) not in E:
        return None
    gv = E[(g["name"], g["description"])]
    return int(sum(float(gv @ E[(c["name"], c["description"])]) >= 0.70 for c in e["candidates"]
                   if c["tool_id"] not in e["gold"] and (c["name"], c["description"]) in E))


class TextIndex:
    """request-overlap index: pid, exact normalised text, template skeleton, trigram Jaccard >= 0.5, TF-IDF >= 0.80"""

    def __init__(self, texts, pids):
        from pt_n8_build import Tfidf
        from scripts.p4g_audit import grams, norm as anorm, skeleton
        self.g, self.n, self.sk = grams, anorm, skeleton
        self.pids = set(pids)
        self.norm = {anorm(t) for t in texts}
        self.skel = {skeleton(t) for t in texts}
        self.gr = [grams(anorm(t)) for t in texts]
        self.inv = collections.defaultdict(list)
        for k, g_ in enumerate(self.gr):
            for x in g_:
                self.inv[x].append(k)
        self.tf = Tfidf(list(texts))

    def hits(self, text, p):
        g_ = self.g(self.n(text))
        cand = collections.Counter(k for x in g_ for k in self.inv.get(x, ())[:4000])
        return {"pid": p in self.pids, "exact_normalised": self.n(text) in self.norm, "template": self.sk(text) in self.skel,
                "trigram_j50": any(len(g_ & self.gr[k]) / max(1, len(g_ | self.gr[k])) >= 0.5 for k, _ in cand.most_common(40)),
                "tfidf_80": self.tf.best(text) >= 0.80}


def tool_sets(paths):
    """normalised names of training golds and of every training candidate"""
    from routing.core import norm_name
    gold, cand = set(), set()
    for p in paths:
        for e in rows(p):
            for c in e.get("candidates", []):
                cand.add(norm_name(c["name"]))
            g = gold_tool(e)
            if g is not None:
                gold.add(norm_name(g["name"]))
    return gold, cand

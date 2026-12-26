"""Paper 1 UTRB (D-093): unified model registry -> paper1-post-training/benchmark/registry/models.json (CPU; reads only).

Every method, its checkpoint path and adapter / weight sha256 (from the serve logs fetched after each window:
results/pt_runs/*/serve_*.adapters_sha256 and the window manifests), its training data, seed, served aliases, and its
availability. Checkpoints live on gpu-node-1 only; availability is "recorded" (hash logged when last served), not
re-verified (no node contact in this phase). N9 methods are registered as NOT TRAINED.
"""
from __future__ import annotations

import glob
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import utrb_common as U  # noqa: E402

OUT = Path(__file__).resolve().parent / "registry"

M = [  # id, family, display, checkpoint, base, training sets, seed, served aliases, notes
    ("random_uniform", "traditional", "Random (uniform over candidates + NO_CALL)", None, None, [], 0, ["random_uniform"], "P1-B; seed 0"),
    ("random_prior", "traditional", "Random (NO_CALL at the training prior)", None, None, ["baseline_train"], 0, ["random_prior"], "P1-B; prior from Baseline train"),
    ("keyword", "traditional", "Keyword overlap routing", None, None, [], None, ["keyword"], "P1-B CPU router; N2-dev threshold"),
    ("bm25", "traditional", "BM25 lexical routing", None, None, [], None, ["bm25"], "P1-B CPU router; N2-dev NO_CALL threshold"),
    ("bge_m3", "traditional", "bge-m3 embedding routing", None, "BAAI/bge-m3", [], None, ["embedding"], "P1-B CPU router; dev-tuned threshold"),
    ("supervised_lr", "traditional", "Supervised two-stage LR, lexical features", None, None, ["baseline_train"], None,
     ["supervised_lr"], "P1-C; fitted on the Baseline train split (refit reproduces the stored P1-C predictions 5,600 / 5,600)"),
    ("supervised_lr_emb", "traditional", "Supervised two-stage LR, lexical + bge-m3 features", None, None, ["baseline_train"], None,
     ["supervised_lr_emb"], "P1-C; fitted on the Baseline train split (reproduction 5,600 / 5,600)"),
    ("p1e_hybrid", "hybrid", "P1-E hybrid: BM25 retrieval, confidence gate, LLM fallback", None, None, [], None, [],
     "P1-E4, D-070 (reports/P1E_hybrid_routing.md); needs BM25 + 1.5B/7B fallback outputs on the same items"),
    ("qwen15_base", "base", "Qwen2.5-1.5B-Instruct (base)", "base", "Qwen/Qwen2.5-1.5B-Instruct@989aa79", [], None,
     ["base", "fbase", "n3sft", "n7sft"], "aliases n3sft / n7sft / fbase are the base model served under a phase name"),
    ("qwen7b_base", "base", "Qwen2.5-7B-Instruct (shared service)", "shared vLLM :8000", "Qwen/Qwen2.5-7B-Instruct", [], None,
     ["Qwen2.5-7B-Instruct"], "the shared 7B service; inference needs no downtime but uses the shared server"),
    ("sft_orig", "post-trained", "Original SFT (seed 42)", "ckpt/pt/sft/selected", "base", ["pt_sft"], 42, ["sftsel", "sftconv", "sft42", "sft500"], "D-076"),
    ("sft_orig_s43", "post-trained", "Original SFT seed 43", "ckpt/pt/r/sft_s43/trainer/checkpoint-500", "base", ["pt_sft"], 43, ["s43_500", "sft43"], "D-079"),
    ("sft_orig_s44", "post-trained", "Original SFT seed 44", "ckpt/pt/r/sft_s44/trainer/checkpoint-500", "base", ["pt_sft"], 44, ["s44_500", "sft44"], "D-079"),
    ("grpo_orig", "post-trained", "Original GRPO from base (C, step 150)", "ckpt/pt/grpoC/step150", "base", ["pt_grpo"], 42, ["gC150", "grpoconv", "g42"], "D-076"),
    ("grpo_orig_s43", "post-trained", "Original GRPO seed 43 (step 150)", "ckpt/pt/r/grpoC_s43/step150", "base", ["pt_grpo"], 43, ["g43_150", "g43"], "D-079"),
    ("grpo_orig_s44", "post-trained", "Original GRPO seed 44 (step 150)", "ckpt/pt/r/grpoC_s44/step150", "base", ["pt_grpo"], 44, ["g44_150", "g44"], "D-079"),
    ("sft_then_grpo", "post-trained", "SFT -> GRPO (D, step 50)", "ckpt/pt/grpoD/step050", "ckpt/pt/sft_sel_merged", ["pt_sft", "pt_grpo"], 42, ["gD050"], "D-076"),
    ("grpo_filtered", "post-trained", "Filtered GRPO (D2, step 50)", "ckpt/pt/grpoD2/step050", "ckpt/pt/sft_sel_merged", ["pt_sft", "pt_grpo"], 42, ["gD2050"], "D-077; pool = filtered subset of train_grpo"),
    ("grpo_extended", "post-trained", "Extended GRPO (C, step 300)", "ckpt/pt/grpoC/step300", "base", ["pt_grpo"], 42, ["gC300"], "D-077"),
    ("sft_ctrl", "post-trained", "Matched-control SFT (N3)", "ckpt/pt/n3/ctrl/trainer/checkpoint-248", "base", ["n2_ctrl"], 42, ["ctrl248"], "D-086"),
    ("sft_hn", "post-trained", "Hard-negative SFT (N3)", "ckpt/pt/n3/hn/trainer/checkpoint-248", "base", ["n2_hn"], 42, ["hn248"], "D-086"),
    ("sft_hn_merged", "post-trained", "Hard-negative SFT, merged (GRPO start)", "ckpt/pt/n3/hn_merged", "base", ["n2_hn"], 42, ["n4grpo", "n7grpo"], "merged copy of hn248; numerically ~ S-HN"),
    ("sft_cur", "post-trained", "Curriculum SFT (N3)", "ckpt/pt/n3/cur/trainer/checkpoint-186", "base", ["n2_cur"], 42, ["cur186"], "D-086"),
    ("grpo_uni", "post-trained", "Uniform GRPO (N4, step 25)", "ckpt/pt/n4g/uni/step025", "ckpt/pt/n3/hn_merged", ["n2_hn", "n2_grpo_pool"], 42, ["uni025"], "D-087"),
    ("grpo_dyn", "post-trained", "Dynamic-sampling GRPO (N4, step 50)", "ckpt/pt/n4g/dyn/step050", "ckpt/pt/n3/hn_merged", ["n2_hn", "n2_grpo_pool"], 42, ["dyn050"], "D-087"),
    ("grpo_anc", "post-trained", "Label-anchoring GRPO (N4, step 25)", "ckpt/pt/n4g/anchor/step025", "ckpt/pt/n3/hn_merged", ["n2_hn", "n2_grpo_pool"], 42, ["anc025"], "D-087"),
    ("cal_sft_orig", "calibrated", "Calibrated original SFT (dev threshold on S1)", "= sft_orig", "base", ["pt_sft"], 42, [], "derived on CPU from joint rows; threshold fit on N2 dev only"),
    ("cal_sft_hn", "calibrated", "Calibrated hard-negative SFT (dev threshold on S1)", "= sft_hn", "base", ["n2_hn"], 42, [], "derived on CPU from joint rows; threshold fit on N2 dev only"),
    ("router_hn_anc", "combined", "Combined router: S-HN detector + G-anchor chooser (N7-B R3 pair)", "= sft_hn + grpo_anc", None, ["n2_hn", "n2_grpo_pool"], 42, [], "D-090 frozen pair; ~2x inference"),
    ("router_hn_sftorig", "combined", "Combined router: S-HN detector + original-SFT chooser", "= sft_hn + sft_orig", None, ["n2_hn", "pt_sft"], 42, [], "D-090 user-primary pair; ~2x inference"),
    ("kimi_k31", "frontier", "Kimi K3.1 (Bedrock, us.moonshotai.kimi-k3.1)", "API", None, ["unknown (frontier pre-training)"], None, ["kimi"], "existing paid runs only"),
    ("n9_e1", "n9", "E1 matched-data SFT", None, "base", ["n9_train"], 42, [], "NOT TRAINED (D-092 prepared; paused)"),
    ("n9_e1w", "n9", "E1w name-weighted SFT", None, "base", ["n9_train"], 42, [], "NOT TRAINED"),
    ("n9_e2", "n9", "E2 SFT + InfoNCE over mined near-duplicates", None, "base", ["n9_train"], 42, [], "NOT TRAINED"),
    ("n9_e3", "n9", "E3 SFT + listwise (tau 0.5)", None, "base", ["n9_train"], 42, [], "NOT TRAINED"),
]


# checkpoints whose sha256 was re-computed on gpu-node-1 on 2026-12-26 before the D-094 window (all matched)
VERIFIED_D094 = {"ckpt/pt/r/sft_s43/trainer/checkpoint-500", "ckpt/pt/r/sft_s44/trainer/checkpoint-500", "ckpt/pt/r/grpoC_s43/step150",
                 "ckpt/pt/r/grpoC_s44/step150", "ckpt/pt/grpoC/step300", "ckpt/pt/grpoC/step150", "ckpt/pt/grpoD/step050", "ckpt/pt/grpoD2/step050"}


def adapter_hashes():
    h = {}
    for f in glob.glob(str(U.ROOT / "results/pt_runs/*/serve_*.adapters_sha256")) + glob.glob(str(U.ROOT / "results/pt_runs/*/serve_*.weights_sha256")):
        for line in open(f):
            parts = line.split()
            if len(parts) == 2:
                h[parts[1].replace("/adapter_model.safetensors", "").replace("/model.safetensors", "")] = parts[0]
    for k, v in json.load(open(U.ROOT / "data/manifests/derived/pt_n7b.json"))["checkpoint_sha256_verified_on_node"].items():
        h[k.replace("/adapter_model.safetensors", "").replace("/model.safetensors", "")] = v
    return h


def build():
    H = adapter_hashes()
    out = []
    for mid, fam, disp, ck, base, tr, seed, alias, note in M:
        sha_ = H.get(ck) if ck else None
        if fam == "n9":
            avail = "NOT TRAINED"
        elif fam == "hybrid":
            avail = "derivable after its components (BM25, 1.5B / 7B fallback) exist on the benchmark"
        elif fam in ("traditional",):
            avail = "available (CPU; P1-B implementation)"
        elif fam == "frontier":
            avail = "API (paid; new calls need approval)"
        elif fam in ("calibrated", "combined"):
            avail = "derived from component predictions"
        elif ck in ("base", "shared vLLM :8000"):
            avail = "available (pinned hub revision / shared service)"
        else:
            avail = "recorded on gpu-node-1 (sha256 logged when served; not re-verified)" if sha_ else "CHECKPOINT UNAVAILABLE (no recorded hash)"
            if ck in VERIFIED_D094:
                avail = "verified on gpu-node-1 before the D-094 window (sha256 matches the registry)"
        out.append({"id": mid, "family": fam, "display": disp, "checkpoint": ck, "base": base, "training_sets": tr, "seed": seed,
                    "served_aliases": alias, "sha256": sha_, "availability": avail, "notes": note,
                    "training_files": [str(p.relative_to(U.ROOT)) for t in tr if t in U.TRAIN for p in U.TRAIN[t]]})
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "models.json").write_text(json.dumps({"decision": "D-093", "models": out}, indent=1) + "\n")
    return out


ALIAS = {a: m[0] for m in M for a in m[7]}

if __name__ == "__main__":
    for m in build():
        print(m["id"], m["availability"], (m["sha256"] or "")[:16])

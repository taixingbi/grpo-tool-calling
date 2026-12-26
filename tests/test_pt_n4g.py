"""Paper 1 N4-G (D-087): the GRPO pilot rerun changes memory settings only; the registered configuration is unchanged."""
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
CFG = ROOT / "paper1-post-training/configs"


def test_registered_grpo_configs_unchanged_except_generation_chunk():
    base = {"method": "grpo", "lora_rank": 16, "lora_alpha": 32, "learning_rate": 1e-5, "group_size": 8, "prompts_per_step": 8,
            "max_steps": 75, "save_every": 25, "clip_eps": 0.2, "kl_beta": 0.04, "max_grad_norm": 1.0, "max_new_tokens": 32,
            "gradient_checkpointing": True, "seed": 42, "gen_chunk": 16}
    extra = {"uni": {}, "dyn": {"dyn_oversample": 2}, "anchor": {"anchor": True}}
    for arm, ex in extra.items():
        c = yaml.safe_load(open(CFG / f"pt_n4_grpo_{arm}.yaml"))
        assert c.pop("lora_target_modules") == ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
        assert c == {**base, **ex}, arm


def test_trainer_memory_options_do_not_touch_the_objective():
    s = (ROOT / "paper1-post-training/train/grpo_routing.py").read_text()
    assert 'ap.add_argument("--gen-chunk"' in s and 'ap.add_argument("--preflight"' in s
    # reward, advantage and loss lines of the registered recipe are still present verbatim
    assert 'return (1.0 if o in ("correct_tool", "correct_no_call") else 0.0), pred, o' in s
    assert "adv += [x - m for x in g_]" in s
    assert 'episode_loss(lp, lp.detach(), lr_, A, n_tok, cfg["clip_eps"], cfg["kl_beta"])' in s
    for f in ("drawn_", "pre_anchor_", "train_", "nonzero_adv", "within_group_reward_var", "mixed_groups_per_gpu_min", "tool_prompt_nocall_rate"):
        assert f in s, f


def test_window_plan_starts_all_arms_from_the_frozen_checkpoint():
    p = (ROOT / "scripts/gpu/plans/pt_n4g.plan").read_text()
    jobs = [l for l in p.splitlines() if l.startswith("pt_n4g_grpo_")]
    assert len(jobs) == 3
    for j in jobs:
        assert "--init ckpt/pt/n3/hn_merged" in j and "--max-minutes 30" in j and "grpo_pool_hn_rendered.jsonl" in j
        assert "expandable_segments:True" in j and "gpu-node-2" not in j

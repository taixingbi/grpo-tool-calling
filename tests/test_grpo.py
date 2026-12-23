"""Phase 4 GRPO implementation tests. Episode construction is torch-free; the loss/log-prob tests need
torch + peft (run on gpu-node-1's CPU: `CUDA_VISIBLE_DEVICES= .venv-gpu/bin/python -m pytest tests/test_grpo.py`)."""
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
TOK = ROOT / "data/raw/qwen25_1p5b_tokenizer"
pytestmark = pytest.mark.skipif(not TOK.exists(), reason="tokenizer not downloaded")


@pytest.fixture(scope="module")
def tok():
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(str(TOK))


@pytest.fixture(scope="module")
def store():
    from src.environment import taskgen
    from src.environment.env import TaskStore
    return TaskStore([taskgen.make_task(f, 0, "t", 0, 99) for f in
                      ["C2_retrieve_then_calculate", "G1_transient_retry", "A1_service_status", "E2_no_suitable_tool", "C1_search_then_get"]])


def oracle_generate(builder, store, tok, eps_ref):
    def gen(batch):
        out = []
        for ids in batch:
            e = next(x for x in eps_ref if x.ids is ids)
            o = store[e.task_id]["hidden"]["oracle"]
            k = len(e.turns)
            txt = ("<tool_call>\n" + json.dumps({"name": o["steps"][k]["tool"], "arguments": o["steps"][k]["arguments"]}) + "\n</tool_call>"
                   if k < len(o["steps"]) else o["answer"])
            out.append(tok(txt, add_special_tokens=False)["input_ids"] + [builder.im_end])
        return out
    return gen


def rollouts(store, tok, builder=None, jobs=None):
    from src.training.grpo.episode import EpisodeBuilder, run_rollouts
    b = builder or EpisodeBuilder(store, tok)
    eps = []
    orig = b.start

    def start(t, s):
        e = orig(t, s)
        eps.append(e)
        return e
    b.start = start
    return run_rollouts(b, jobs or [(t, g) for t in store.tasks for g in range(2)], oracle_generate(b, store, tok, eps)), b


# ------------------------------------------------------------------ torch-free
def test_tokens_equal_template_and_mask_only_policy(store, tok):
    eps, b = rollouts(store, tok)
    for e in eps:
        assert e.env.validate_task()["success"] and e.reason == "final_answer"
        full = tok.apply_chat_template(e.messages, tools=e.env.get_available_tools(), tokenize=False)
        dec = tok.decode(e.ids, skip_special_tokens=False)
        assert full.rstrip("\n") == dec.rstrip("\n")
        assert tok(dec, add_special_tokens=False)["input_ids"] == e.ids
        pol = tok.decode([i for i, m in zip(e.ids, e.mask) if m], skip_special_tokens=False)
        assert "<tool_response>" not in pol and "<|im_start|>" not in pol and "# Tools" not in pol
        assert pol.count("<|im_end|>") == len(e.turns)  # every policy turn ends with the token it sampled
        assert all(m == 0 for m in e.mask[:e.prompt_len])


def test_each_rollout_has_its_own_environment(store, tok):
    eps, _ = rollouts(store, tok)
    envs = [id(e.env) for e in eps]
    assert len(set(envs)) == len(envs)
    g1 = [e for e in eps if e.task_id.startswith("G1")]
    # the scripted transient failure hits each episode's first call independently
    assert all(e.env.get_execution_trace()[0]["error"]["code"] == "TEMPORARY_UNAVAILABLE" for e in g1)


def test_truncation_and_limits(store, tok):
    from src.environment.env import EnvConfig
    from src.training.grpo.episode import EpisodeBuilder
    b = EpisodeBuilder(store, tok, EnvConfig(max_turns=2), max_new_tokens=8)
    tid = next(iter(store.tasks))
    e = b.start(tid, 0)
    b.step(e, tok("I am still thinking about", add_special_tokens=False)["input_ids"])  # no end-of-turn token
    assert e.done and e.reason == "truncated" and e.env.termination_reason == "truncated"
    assert not e.env.validate_task()["success"] and sum(e.mask) > 0
    e2 = b.start(tid, 1)
    call = tok('<tool_call>\n{"name": "calculate", "arguments": {"expression": "1+1"}}\n</tool_call>', add_special_tokens=False)["input_ids"] + [b.im_end]
    b.step(e2, call)
    b.step(e2, call)
    assert e2.done and e2.reason == "max_turns"


def test_malformed_call_recorded_not_executed(store, tok):
    from src.training.grpo.episode import EpisodeBuilder
    b = EpisodeBuilder(store, tok)
    e = b.start(next(iter(store.tasks)), 0)
    b.step(e, tok('<tool_call>\n{"name": "get_email", "arguments": \n</tool_call>', add_special_tokens=False)["input_ids"] + [b.im_end])
    tr = e.env.get_execution_trace()
    assert tr[0]["error"]["code"] == "MALFORMED_TOOL_CALL" and not e.done


# ------------------------------------------------------------------ torch
try:
    import torch
    HAVE_TORCH = True
except ImportError:  # the workstation venv has no torch; run these on the GPU host's CPU
    HAVE_TORCH = False
needs_torch = pytest.mark.skipif(not HAVE_TORCH, reason="needs torch + peft")


@pytest.fixture(scope="module")
def tiny(tok):
    if not HAVE_TORCH:
        pytest.skip("needs torch + peft")
    from peft import LoraConfig, get_peft_model
    from transformers import Qwen2Config, Qwen2ForCausalLM
    torch.manual_seed(0)
    m = Qwen2ForCausalLM(Qwen2Config(vocab_size=len(tok), hidden_size=64, intermediate_size=128, num_hidden_layers=2,
                                     num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=16384,
                                     tie_word_embeddings=True))
    pm = get_peft_model(m, LoraConfig(r=4, lora_alpha=8, lora_dropout=0.0, target_modules=["q_proj", "v_proj", "down_proj"],
                                      task_type="CAUSAL_LM"))
    # move LoRA B away from zero so adapter-on and adapter-off differ
    with torch.no_grad():
        for n, p in pm.named_parameters():
            if "lora_B" in n:
                p.normal_(0, 0.02)
    return pm


@needs_torch
def test_selective_logprobs_match_full_forward(store, tok, tiny):
    from src.training.grpo.loss import seq_logprobs
    eps, _ = rollouts(store, tok)
    e = eps[0]
    clm = tiny.get_base_model()
    with torch.no_grad():
        lp = seq_logprobs(clm, e.ids, e.mask, "cpu")
        full = torch.log_softmax(tiny(input_ids=torch.tensor([e.ids])).logits[0].float(), -1)
    pos = [t for t in range(1, len(e.ids)) if e.mask[t]]
    ref = torch.stack([full[t - 1, e.ids[t]] for t in pos])
    assert lp.numel() == sum(e.mask) and torch.allclose(lp, ref, atol=1e-4)


@needs_torch
def test_no_gradient_from_tool_or_prompt_tokens(store, tok, tiny):
    """d loss / d logits is non-zero only at positions that predict policy tokens."""
    from src.training.grpo.loss import episode_loss
    eps, _ = rollouts(store, tok)
    e = next(x for x in eps if x.task_id.startswith("C2"))
    out = tiny(input_ids=torch.tensor([e.ids]))
    logits = out.logits[0].float()
    logits.retain_grad()
    pos = [t for t in range(1, len(e.ids)) if e.mask[t]]
    lp = torch.log_softmax(logits[[p - 1 for p in pos]], -1).gather(1, torch.tensor([e.ids[p] for p in pos])[:, None]).squeeze(1)
    loss, _ = episode_loss(lp, lp.detach(), lp.detach(), 1.0, len(pos))
    loss.backward()
    g = logits.grad.abs().sum(-1)
    allowed = {p - 1 for p in pos}
    assert all(g[i] == 0 for i in range(len(e.ids)) if i not in allowed)
    assert all(g[i] > 0 for i in allowed)
    # tool-response tokens are present in the sequence but never predicted targets
    tool_positions = [i for i, m in enumerate(e.mask) if m == 0 and i >= e.prompt_len]
    assert tool_positions and not (set(tool_positions) & set(pos))


@needs_torch
def test_ratio_one_on_policy_and_clipping_and_kl():
    from src.training.grpo.loss import grpo_token_terms
    lp = torch.tensor([-1.0, -2.0, -0.5])
    surr, kl, clipped = grpo_token_terms(lp, lp.clone(), lp.clone(), 0.7)
    assert torch.allclose(surr, torch.full_like(lp, 0.7)) and torch.allclose(kl, torch.zeros(3)) and clipped.sum() == 0
    surr, kl, clipped = grpo_token_terms(lp + 1.0, lp, lp, 1.0)   # ratio e > 1.2: clipped for positive advantage
    assert torch.allclose(surr, torch.full_like(lp, 1.2)) and clipped.all() and (kl > 0).all()
    surr, _, clipped = grpo_token_terms(lp + 1.0, lp, lp, -1.0)   # negative advantage: unclipped (pessimistic min)
    assert torch.allclose(surr, -torch.exp(torch.ones(3))) and clipped.sum() == 0


@needs_torch
def test_reference_is_adapter_disabled(store, tok, tiny):
    from src.training.grpo.loss import seq_logprobs
    eps, _ = rollouts(store, tok)
    e = eps[1]
    clm = tiny.get_base_model()
    with torch.no_grad():
        on = seq_logprobs(clm, e.ids, e.mask, "cpu")
        with tiny.disable_adapter():
            off = seq_logprobs(clm, e.ids, e.mask, "cpu")
        on2 = seq_logprobs(clm, e.ids, e.mask, "cpu")
    assert not torch.allclose(on, off) and torch.allclose(on, on2)  # deterministic old-policy log-probs


def test_group_advantages_and_zero_variance():
    from src.rewards.grpo_reward import advantages
    a = advantages([1.3, 0.1, 0.1, -0.3])
    assert abs(sum(a)) < 1e-9 and a[0] > 0 > a[3]
    assert advantages([0.2] * 8) == pytest.approx([0.0] * 8, abs=1e-12)   # zero-variance group: no policy gradient


@needs_torch
def test_cpu_end_to_end_two_steps(tmp_path, store):
    """Tiny random model, 2 GRPO steps through the real trainer entry point."""
    import subprocess
    import sys
    pool = tmp_path / "pool.jsonl"
    with open(pool, "w") as f:
        for t in store:
            f.write(json.dumps(t) + "\n")
    cfg = tmp_path / "g.yaml"
    cfg.write_text((ROOT / "configs/grpo.yaml").read_text().replace("group_size: 8", "group_size: 2")
                   .replace("tasks_per_step: 4", "tasks_per_step: 2").replace("max_new_tokens: 384", "max_new_tokens: 12")
                   .replace("curriculum: true", "curriculum: false"))
    r = subprocess.run([sys.executable, "-m", "src.training.grpo_train", "--config", str(cfg), "--init", "base", "--pool", str(pool),
                        "--out", str(tmp_path / "run"), "--steps", "2", "--save-every", "2", "--cpu-test"],
                       cwd=ROOT, capture_output=True, text=True, timeout=900)
    assert r.returncode == 0, r.stderr[-2000:]
    logs = [json.loads(l) for l in open(tmp_path / "run/train_log.jsonl")]
    assert len(logs) == 2 and all(l["episodes"] == 4 for l in logs)
    assert all(l["max_abs_ratio_logdev"] < 1e-4 for l in logs)   # lp_old equals the policy before the update
    assert (tmp_path / "run/step002/adapter_model.safetensors").exists()

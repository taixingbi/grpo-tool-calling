"""Token-level tests of assistant-only loss masking (src/training/masking.py) with the real
Qwen2.5-1.5B-Instruct tokenizer + chat template @ 989aa79 (data/raw/qwen25_1p5b_tokenizer)."""
import json
from pathlib import Path

import pytest

from src.evaluation.parser import parse_tool_calls
from src.training.masking import (IGNORE, TemplateError, TooLong, build_example, build_from_sample,
                                  chat_tools, collate, render, target_message)

ROOT = Path(__file__).resolve().parents[1]
TOK = ROOT / "data" / "raw" / "qwen25_1p5b_tokenizer"
pytestmark = [pytest.mark.data,
              pytest.mark.skipif(not TOK.exists(), reason="tokenizer not downloaded")]

IM_END, IM_START, ENDOFTEXT = 151645, 151644, 151643
TOOLS = [{"name": "get_weather", "description": "Weather for a city.",
          "parameters": {"type": "object", "properties": {"city": {"type": "string"},
                                                          "unit": {"type": "string"}},
                         "required": ["city"]}},
         {"name": "get_time", "description": "Local time.",
          "parameters": {"type": "object", "properties": {"tz": {"type": "string"}}, "required": ["tz"]}}]


@pytest.fixture(scope="module")
def tok():
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(str(TOK))


def sample(calls=None, text=None, messages=None, tools=TOOLS):
    return {"sample_id": "t", "messages": messages or [{"role": "user", "content": "Weather in Paris?"}],
            "tools": tools, "expected_tool_calls": calls or [],
            "metadata": {"target_text": text}}


def supervised(ex):
    return [i for i, l in zip(ex.input_ids, ex.labels) if l != IGNORE]


def first_sup(ex):
    return next(k for k, l in enumerate(ex.labels) if l != IGNORE)


def test_tool_call_target_exact_tokens(tok):
    s = sample(calls=[{"name": "get_weather", "arguments": {"city": "Paris"}}])
    ex = build_from_sample(tok, s)
    sup = tok.decode(supervised(ex), skip_special_tokens=False)
    assert sup == '<tool_call>\n{"name": "get_weather", "arguments": {"city": "Paris"}}\n</tool_call><|im_end|>'
    assert supervised(ex)[-1] == IM_END                       # terminator supervised
    assert ex.input_ids[-1] == tok("\n")["input_ids"][0] and ex.labels[-1] == IGNORE  # trailing \n not
    assert ex.boundary_consistent


def test_everything_before_target_is_masked(tok):
    """System prompt, tool definitions, user turn and the assistant header are all -100, and the
    masked prefix is token-identical to the inference prompt."""
    s = sample(calls=[{"name": "get_weather", "arguments": {"city": "Paris"}}])
    ex = build_from_sample(tok, s)
    k = first_sup(ex)
    prompt = render(tok, s["messages"], chat_tools(s), generation_prompt=True)
    prompt_ids = tok(prompt, add_special_tokens=False)["input_ids"]
    assert ex.input_ids[:k] == prompt_ids
    assert all(l == IGNORE for l in ex.labels[:k])
    masked = tok.decode(ex.input_ids[:k], skip_special_tokens=False)
    assert "You are Qwen" in masked and "<tools>" in masked and '"get_time"' in masked
    assert "Weather in Paris?" in masked and masked.endswith("<|im_start|>assistant\n")
    assert all(l == IGNORE for l in ex.labels[k + len(supervised(ex)):])


def test_custom_system_prompt_masked(tok):
    msgs = [{"role": "system", "content": "SYSTEM-SECRET-RULES"}, {"role": "user", "content": "hi"}]
    ex = build_from_sample(tok, sample(text="Hello!", messages=msgs))
    k = first_sup(ex)
    assert "SYSTEM-SECRET-RULES" in tok.decode(ex.input_ids[:k])
    assert "SYSTEM" not in tok.decode(supervised(ex))


def test_direct_answer_and_clarification_targets(tok):
    for text in ("Paris is sunny today.", "Which city do you mean? Could you please specify it?"):
        ex = build_from_sample(tok, sample(text=text))
        assert tok.decode(supervised(ex), skip_special_tokens=False) == text + "<|im_end|>"
        assert ex.boundary_consistent


def test_no_tool_without_text_rejected(tok):
    with pytest.raises(TemplateError):
        build_from_sample(tok, sample(text=None))


def test_parallel_calls_all_supervised(tok):
    calls = [{"name": "get_weather", "arguments": {"city": "Paris"}},
             {"name": "get_time", "arguments": {"tz": "Europe/Paris"}}]
    ex = build_from_sample(tok, sample(calls=calls))
    sup = tok.decode(supervised(ex), skip_special_tokens=False)
    assert sup.count("<tool_call>") == 2 and sup.count("</tool_call>") == 2
    assert supervised(ex).count(151657) == 2       # <tool_call> special token id
    assert sup.endswith("</tool_call><|im_end|>")


def test_tool_response_masked_multi_turn(tok):
    msgs = [{"role": "user", "content": "Weather in Paris?"},
            {"role": "assistant", "content": "", "tool_calls": [{"name": "get_weather", "arguments": {"city": "Paris"}}]},
            {"role": "tool", "content": "TOOL-RESULT-SUNNY-21C"},
            {"role": "assistant", "content": "It is sunny and 21C in Paris."}]
    ex = build_example(tok, msgs, chat_tools(sample()))
    sup = tok.decode(supervised(ex), skip_special_tokens=False)
    assert sup == "It is sunny and 21C in Paris.<|im_end|>"      # last turn only (default)
    k = first_sup(ex)
    assert "TOOL-RESULT-SUNNY-21C" in tok.decode(ex.input_ids[:k])
    assert "<tool_response>" in tok.decode(ex.input_ids[:k])
    ex_all = build_example(tok, msgs, chat_tools(sample()), supervise="all")
    sup_all = tok.decode(supervised(ex_all), skip_special_tokens=False)
    assert "TOOL-RESULT" not in sup_all and "tool_response" not in sup_all
    assert sup_all.count("<|im_end|>") == 2 and sup_all.startswith("<tool_call>")
    assert ex_all.supervised_text == ['<tool_call>\n{"name": "get_weather", "arguments": {"city": "Paris"}}\n</tool_call><|im_end|>',
                                      "It is sunny and 21C in Paris.<|im_end|>"]


def test_target_must_be_last(tok):
    with pytest.raises(TemplateError):
        build_example(tok, [{"role": "user", "content": "hi"}], None)


def test_no_tools_template(tok):
    ex = build_from_sample(tok, sample(text="I can't do that without a tool.", tools=[]))
    assert "<tools>" not in tok.decode(ex.input_ids)
    assert tok.decode(supervised(ex), skip_special_tokens=False) == "I can't do that without a tool.<|im_end|>"


def test_truncation_never_silent(tok):
    s = sample(calls=[{"name": "get_weather", "arguments": {"city": "Paris"}}])
    n = build_from_sample(tok, s).n_tokens
    assert build_from_sample(tok, s, max_len=n).n_tokens == n
    with pytest.raises(TooLong):
        build_from_sample(tok, s, max_len=n - 1)


def test_padding_masked():
    batch = [{"input_ids": [1, 2, 3], "labels": [IGNORE, 2, 3]}, {"input_ids": [4], "labels": [4]}]
    out = collate(batch, pad_id=ENDOFTEXT)
    assert out["input_ids"][1] == [4, ENDOFTEXT, ENDOFTEXT]
    assert out["labels"][1] == [4, IGNORE, IGNORE]
    assert out["attention_mask"] == [[1, 1, 1], [1, 0, 0]]


def test_supervised_target_parses_with_phase1_evaluator(tok):
    calls = [{"name": "get_weather", "arguments": {"city": "São Paulo", "unit": "C"}},
             {"name": "get_time", "arguments": {"tz": "America/Sao_Paulo"}}]
    ex = build_from_sample(tok, sample(calls=calls))
    text = tok.decode(supervised(ex), skip_special_tokens=False).removesuffix("<|im_end|>")
    for mode in ("bfcl", "lenient"):
        r = parse_tool_calls(text, mode=mode)
        assert [{"name": c["name"], "arguments": c["arguments"]} for c in r.calls] == calls


def test_target_message_shapes():
    assert target_message(sample(text="x")) == {"role": "assistant", "content": "x"}
    m = target_message(sample(calls=[{"name": "a", "arguments": {}}]))
    assert m["tool_calls"] == [{"name": "a", "arguments": {}}] and m["content"] == ""


POOLS = ROOT / "data" / "processed" / "p2"


@pytest.mark.skipif(not (POOLS / "xlam.val.jsonl").exists(), reason="run scripts/p2_build_data.py")
@pytest.mark.parametrize("pool", ["xlam", "when2call", "xlam_irrelevance", "glaive_notool"])
def test_real_pool_samples(tok, pool):
    """Every validation-split sample of every pool: prefix masked == inference prompt, target
    round-trips, boundaries consistent, ends with <|im_end|>."""
    rows = [json.loads(l) for l in (POOLS / f"{pool}.val.jsonl").read_text().splitlines()]
    assert rows
    for s in rows:
        ex = build_from_sample(tok, s)
        k = first_sup(ex)
        prompt = render(tok, s["messages"], chat_tools(s), generation_prompt=True)
        assert ex.input_ids[:k] == tok(prompt, add_special_tokens=False)["input_ids"], s["sample_id"]
        sup = supervised(ex)
        assert sup[-1] == IM_END and IM_START not in sup
        assert len(sup) == ex.n_supervised == len(ex.input_ids) - k - 1
        text = tok.decode(sup, skip_special_tokens=False).removesuffix("<|im_end|>")
        if s["expected_tool_calls"]:
            got = [{"name": c["name"], "arguments": c["arguments"]} for c in parse_tool_calls(text, "bfcl").calls]
            assert got == s["expected_tool_calls"], s["sample_id"]
        else:
            assert text == s["metadata"]["target_text"]
            assert parse_tool_calls(text, "lenient").calls == []

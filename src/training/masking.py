"""Assistant-only loss masking for Qwen2.5's native (Hermes-style) tool-calling chat template.

The Qwen2.5 template has no `{% generation %}` markers, so `return_assistant_tokens_mask` cannot
be used (D-007). Instead, assistant spans are found by *prefix rendering*:

    prefix_i = render(messages[:i], add_generation_prompt=True)   # ends "<|im_start|>assistant\n"
    full_i   = render(messages[:i+1])                             # ... + target + "<|im_end|>\n"

The supervised text of assistant turn i is full_i[len(prefix_i) : -1]: the reply (text and/or
`<tool_call>` blocks) **including** the `<|im_end|>` terminator (the model must learn to stop), and
**excluding** the template's trailing "\n" (never generated: decoding stops at <|im_end|>).

Token ids are built by tokenizing the unsupervised / supervised text segments separately and
concatenating them. The prompt part is therefore tokenized exactly as at inference time (vLLM
tokenizes the rendered prompt on its own), so no token straddles a mask boundary.
`boundary_consistent` reports whether whole-text tokenization would give the same ids.

Never truncates: an example longer than max_len raises TooLong, and callers count the drop.
"""
from __future__ import annotations

from dataclasses import dataclass

IGNORE = -100


class TooLong(ValueError):
    pass


class TemplateError(ValueError):
    pass


def target_message(sample: dict) -> dict:
    """The gold assistant turn of a canonical sample."""
    calls = sample["expected_tool_calls"]
    if calls:
        return {"role": "assistant", "content": "",
                "tool_calls": [{"name": c["name"], "arguments": c["arguments"]} for c in calls]}
    text = (sample.get("metadata") or {}).get("target_text")
    if not text:
        raise TemplateError(f"{sample.get('sample_id')}: no-tool sample without target_text")
    return {"role": "assistant", "content": text}


def chat_tools(sample: dict):
    return [{"type": "function", "function": t} for t in sample["tools"]] or None


def render(tok, messages, tools, generation_prompt=False) -> str:
    return tok.apply_chat_template(messages, tools=tools, tokenize=False,
                                   add_generation_prompt=generation_prompt)


@dataclass
class Example:
    input_ids: list[int]
    labels: list[int]
    n_supervised: int
    n_tokens: int
    boundary_consistent: bool
    supervised_text: list[str]


def build_example(tok, messages: list[dict], tools, max_len: int | None = None,
                  supervise: str = "last") -> Example:
    """messages must end with the assistant turn to learn. supervise='last' trains only on that
    turn (one decision point per sample); 'all' trains on every assistant turn."""
    if not messages or messages[-1]["role"] != "assistant":
        raise TemplateError("last message must be the assistant target")
    a_idx = [i for i, m in enumerate(messages) if m["role"] == "assistant"]
    if supervise == "last":
        a_idx = a_idx[-1:]
    elif supervise != "all":
        raise ValueError(supervise)
    full = render(tok, messages, tools)
    spans = []
    for i in a_idx:
        prefix = render(tok, messages[:i], tools, generation_prompt=True)
        upto = render(tok, messages[: i + 1], tools)
        if not upto.startswith(prefix) or not full.startswith(upto):
            raise TemplateError("template is not prefix-stable; cannot locate assistant span")
        if not upto.endswith("<|im_end|>\n"):
            raise TemplateError("assistant turn does not end with <|im_end|>\\n")
        spans.append((len(prefix), len(upto) - 1))   # keep <|im_end|>, drop trailing "\n"
    segs, pos = [], 0
    for s, e in spans:
        if s < pos:
            raise TemplateError("overlapping spans")
        segs.append((full[pos:s], False))
        segs.append((full[s:e], True))
        pos = e
    segs.append((full[pos:], False))
    ids, labels, sup_text = [], [], []
    for text, sup in segs:
        if not text:
            continue
        t = tok(text, add_special_tokens=False)["input_ids"]
        ids += t
        labels += t if sup else [IGNORE] * len(t)
        if sup:
            sup_text.append(text)
    if max_len is not None and len(ids) > max_len:
        raise TooLong(f"{len(ids)} tokens > max_len {max_len}")
    whole = tok(full, add_special_tokens=False)["input_ids"]
    return Example(input_ids=ids, labels=labels, n_supervised=sum(l != IGNORE for l in labels),
                   n_tokens=len(ids), boundary_consistent=(whole == ids), supervised_text=sup_text)


def build_from_sample(tok, sample: dict, max_len: int | None = None) -> Example:
    return build_example(tok, list(sample["messages"]) + [target_message(sample)], chat_tools(sample),
                         max_len=max_len)


def collate(batch: list[dict], pad_id: int) -> dict:
    """Right-pad to the longest sequence: padding is masked in labels (-100) and attention (0)."""
    n = max(len(b["input_ids"]) for b in batch)
    out = {"input_ids": [], "labels": [], "attention_mask": []}
    for b in batch:
        k = n - len(b["input_ids"])
        out["input_ids"].append(list(b["input_ids"]) + [pad_id] * k)
        out["labels"].append(list(b["labels"]) + [IGNORE] * k)
        out["attention_mask"].append([1] * len(b["input_ids"]) + [0] * k)
    return out

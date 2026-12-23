"""Strict-mode IFEval checks for the instruction types that need no external NLP library.

Re-implemented from google-research/instruction_following_eval (instructions.py) for 21 of the 25
instruction types in google/IFEval. Excluded, because the official checks need nltk sentence/word
tokenizers or langdetect: length_constraints:number_sentences, language:response_language,
change_case:capital_word_frequency. For change_case:english_lowercase / english_capital the
official check also runs langdetect('en'); that part is omitted here. Word counts use \\w+ tokens
(the official count_words uses nltk RegexpTokenizer(r"\\w+"), which is the same pattern).
Prompts containing an excluded type are dropped from the suite, not partially scored.
"""
from __future__ import annotations

import json
import re

UNSUPPORTED = {"length_constraints:number_sentences", "language:response_language",
               "change_case:capital_word_frequency"}


def _rel(n, relation, k):
    return n < k if relation == "less than" else n >= k


def check(iid: str, kw: dict, resp: str, prompt: str) -> bool:
    v = resp
    if iid == "punctuation:no_comma":
        return "," not in v
    if iid == "length_constraints:number_words":
        return _rel(len(re.findall(r"\w+", v)), kw["relation"], kw["num_words"])
    if iid == "keywords:forbidden_words":
        return not any(re.search(r"\b" + w + r"\b", v, flags=re.I) for w in kw["forbidden_words"])
    if iid == "detectable_format:number_highlighted_sections":
        n = sum(1 for h in re.findall(r"\*[^\n\*]*\*", v) if h.strip("*").strip())
        n += sum(1 for h in re.findall(r"\*\*[^\n\*]*\*\*", v) if h.removeprefix("**").removesuffix("**").strip())
        return n >= kw["num_highlights"]
    if iid == "keywords:frequency":
        return _rel(len(re.findall(kw["keyword"], v, flags=re.I)), kw["relation"], kw["frequency"])
    if iid == "combination:repeat_prompt":
        return v.strip().lower().startswith(kw["prompt_to_repeat"].strip().lower())
    if iid == "startend:quotation":
        s = v.strip()
        return len(s) > 1 and s[0] == '"' and s[-1] == '"'
    if iid == "change_case:english_lowercase":
        return v == v.lower()
    if iid == "change_case:english_capital":
        return v == v.upper()
    if iid == "keywords:existence":
        return all(re.search(k, v, flags=re.I) for k in kw["keywords"])
    if iid == "detectable_format:title":
        return any(t.lstrip("<").rstrip(">").strip() for t in re.findall(r"<<[^\n]+>>", v))
    if iid == "keywords:letter_frequency":
        return _rel(v.lower().count(kw["letter"].lower()), kw["let_relation"], kw["let_frequency"])
    if iid == "detectable_format:number_bullet_lists":
        n = len(re.findall(r"^\s*\*[^\*].*$", v, flags=re.M)) + len(re.findall(r"^\s*-.*$", v, flags=re.M))
        return n == kw["num_bullets"]
    if iid == "detectable_content:number_placeholders":
        return len(re.findall(r"\[.*?\]", v)) >= kw["num_placeholders"]
    if iid == "length_constraints:number_paragraphs":
        paras = re.split(r"\s?\*\*\*\s?", v)
        n = len(paras)
        for i, p in enumerate(paras):
            if not p.strip():
                if i == 0 or i == len(paras) - 1:
                    n -= 1
                else:
                    return False
        return n == kw["num_paragraphs"]
    if iid == "startend:end_checker":
        return v.strip().strip('"').lower().endswith(kw["end_phrase"].strip().lower())
    if iid == "detectable_content:postscript":
        m = kw["postscript_marker"]
        pat = (r"\s*p\.\s?p\.\s?s.*$" if m == "P.P.S" else r"\s*p\.\s?s\..*$" if m == "P.S." else r"\s*" + m.lower() + r".*$")
        return bool(re.findall(pat, v.lower(), flags=re.M))
    if iid == "combination:two_responses":
        parts = v.split("******")
        valid = []
        for i, p in enumerate(parts):
            if not p.strip():
                if i != 0 and i != len(parts) - 1:
                    return False
            else:
                valid.append(p)
        return len(valid) == 2 and valid[0].strip() != valid[1].strip()
    if iid == "detectable_format:json_format":
        s = v.strip().removeprefix("```json").removeprefix("```Json").removeprefix("```JSON").removeprefix("```").removesuffix("```").strip()
        try:
            json.loads(s)
            return True
        except ValueError:
            return False
    if iid == "detectable_format:multiple_sections":
        secs = re.split(r"\s?" + kw["section_spliter"] + r"\s?\d+\s?", v)
        return len(secs) - 1 >= kw["num_sections"]
    if iid == "length_constraints:nth_paragraph_first_word":
        paras = re.split(r"\n\n", v)
        n = sum(1 for p in paras if p.strip())
        valid = [p for p in paras if p.strip()]
        if n != kw["num_paragraphs"] or kw["nth_paragraph"] > len(valid):
            return False
        words = valid[kw["nth_paragraph"] - 1].split()
        if not words:
            return False
        w = words[0].strip().lstrip("'\"").rstrip(".,!?;:'\"").lower()
        return w == kw["first_word"].lower()
    if iid == "detectable_format:constrained_response":
        return any(o in v for o in ("My answer is yes.", "My answer is no.", "My answer is maybe."))
    raise KeyError(iid)


def supported(row: dict) -> bool:
    return not (set(row["instruction_id_list"]) & UNSUPPORTED)


def score(row: dict, resp: str) -> dict:
    res = [check(i, {k: x for k, x in (kw or {}).items() if x is not None}, resp, row["prompt"])
           for i, kw in zip(row["instruction_id_list"], row["kwargs"])]
    return {"prompt_strict": all(res), "instructions": res}

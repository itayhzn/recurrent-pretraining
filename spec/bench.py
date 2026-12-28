"""Prompts with worked examples, stopping rule and IFEval scoring for the wavefront evaluation."""
from __future__ import annotations

import json
import re

import followup_approx as fa
import followup_flow as ff

STEP = "Let's think step by step."
# (question, reasoning ending in the answer). Written for this evaluation, not taken from any benchmark.
SHOTS = {
    "mc": [
        ("Which gas do plants mainly take in from the air for photosynthesis?\nA. Oxygen\nB. Carbon dioxide\nC. Nitrogen\nD. Helium",
         "Photosynthesis turns carbon dioxide and water into sugar and oxygen. So the gas taken in is carbon dioxide, "
         "which is option B. The answer is B."),
        ("A train travels 180 km in 3 hours at constant speed. How far does it travel in 5 hours?\nA. 240 km\nB. 280 km\nC. 300 km\nD. 360 km",
         "The speed is 180 / 3 = 60 km per hour. In 5 hours the train travels 60 * 5 = 300 km, which is option C. The answer is C."),
        ("Which of the following is a primary source for a historian studying the First World War?\nA. A soldier's diary from 1916\n"
         "B. A 2005 textbook\nC. A modern documentary\nD. An encyclopedia entry",
         "A primary source was produced at the time of the events by someone involved in them. Only the diary fits, which is option A. "
         "The answer is A."),
    ],
    "short": [
        ("Three books stand on a shelf. The red book is to the left of the blue book. The green book is to the right of the blue book. "
         "Which statement is true?\nOptions:\n(A) The red book is the rightmost\n(B) The blue book is the leftmost\n(C) The green book is the rightmost",
         "Red is left of blue, and green is right of blue, so the order is red, blue, green. The rightmost book is the green one, "
         "which is option (C). The answer is (C)."),
        ("Is the following sentence true? If today is Monday, then the day after tomorrow is Thursday.\nOptions:\n- Yes\n- No",
         "If today is Monday, tomorrow is Tuesday and the day after tomorrow is Wednesday, not Thursday. The answer is No."),
        ("I have two apples, a chair and three pears. How many fruits do I have?",
         "The chair is not a fruit. There are 2 apples and 3 pears, and 2 + 3 = 5. The answer is 5."),
    ],
}
TAIL = {"mc": "\nThink step by step, then finish with 'The answer is X.', where X is the letter of the correct option.",
        "short": "\nThink step by step, then finish with 'The answer is X.'"}


TAIL_NUM = "\nFinish with 'The answer is N.', where N is the final number."


def final_answer(ad, toks):
    """Text after the reasoning of a thinking model, empty if the reasoning never ended."""
    end = ad.tok.convert_tokens_to_ids("</think>")
    if end not in toks:
        return ""
    return ad.decode([t for t in toks[len(toks) - toks[::-1].index(end):] if t not in ad.stop_ids]).strip()


def plain(text):
    """Without the markup that chat models put around answers."""
    for _ in range(3):  # nested: \\boxed{\\text{B}}
        text = re.sub(r"\\(?:boxed|text|textbf|mathrm)\s*\{([^{}]*)\}", r"\1", text)
    return re.sub(r"\\[()\[\]]|\*\*|\$", "", text)


def prompt_ids(ad, ex, proto, shots=True):
    kind = ex.get("kind", "num")
    if getattr(ad, "think", False):  # thinking models: their own chat format, no worked examples
        q = ex["question"].strip()
        if kind == "mc":
            q += "\n" + "\n".join(f"{c}. {t}" for c, t in zip("ABCD", ex["choices"]))
        if proto == "cot":
            q += {"num": TAIL_NUM, "mc": TAIL["mc"], "short": TAIL["short"]}[kind].replace("Think step by step, then finish", "Finish")
        msgs = [{"role": "system", "content": fa.SYS2}, {"role": "user", "content": q}]
        return ad.tok.encode(ad.tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=True),
                             add_special_tokens=False)
    if proto != "cot" or kind not in SHOTS or not shots:
        return ff.prompt_ids(ad, ex, proto)
    q = ex["question"].strip()
    if kind == "mc":
        q += "\n" + "\n".join(f"{c}. {t}" for c, t in zip("ABCD", ex["choices"]))
    if ad.chat:
        msgs = [{"role": "system", "content": fa.SYS2}]
        for u, a in SHOTS[kind]:
            msgs += [{"role": "user", "content": u + TAIL[kind]}, {"role": "assistant", "content": a}]
        msgs.append({"role": "user", "content": q + TAIL[kind]})
        return ad.tok.encode(ad.tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True), add_special_tokens=False)
    text = "".join(f"Question: {u}\nAnswer: {STEP} {a}\n\n" for u, a in SHOTS[kind]) + f"Question: {q}\nAnswer: {STEP}"
    return ad.tok(text, add_special_tokens=True)["input_ids"]


def stop_rule(ad, ex_kind, proto):
    if ad.chat or proto == "free":
        return None
    if ex_kind == "num":
        return ff.stop_cot_base
    return lambda text: "Question:" in text or re.search(r"answer is[^\n]*\n", text, flags=re.I) is not None


# ======================================================================================================================
# BBH tasks whose answer is a sequence
# ======================================================================================================================

def bbh_sequence(task, gold, text):
    """1 or 0 for word_sorting and dyck_languages, None for every other task. `fa.score2` compares whole strings, which rejects a sorted
    list with commas and drops round brackets. Here only the words, or only the brackets, have to agree. `text`: the answer of the model."""
    if task not in ("word_sorting", "dyck_languages"):
        return None
    m = re.findall(r"answer is[:\s]*([^\n]*)", text or "", flags=re.I)
    s = m[-1] if m else ((text or "").strip().split("\n") or [""])[-1]
    if task == "dyck_languages":
        key = lambda x: re.findall(r"[][(){}<>]", x)  # noqa: E731
    else:
        s = s.split(":")[-1]
        key = lambda x: re.findall(r"[^\s,;.]+", re.sub(r"[()\"'`*\u2018\u2019]", "", x.lower()))  # noqa: E731
    return int(key(s) == key(gold))


# ======================================================================================================================
# IFEval: the 25 instruction types, re-implemented from their published definitions (strict scoring)
# ======================================================================================================================

SCRIPTS = dict(ar="\u0600-\u06ff", fa="\u0600-\u06ff", ur="\u0600-\u06ff", hi="\u0900-\u097f", mr="\u0900-\u097f", ne="\u0900-\u097f",
               bn="\u0980-\u09ff", pa="\u0a00-\u0a7f", gu="\u0a80-\u0aff", ta="\u0b80-\u0bff", te="\u0c00-\u0c7f", kn="\u0c80-\u0cff",
               th="\u0e00-\u0e7f", ko="\uac00-\ud7af", ru="\u0400-\u04ff", bg="\u0400-\u04ff", ja="\u3040-\u30ff", zh="\u4e00-\u9fff")
WORDS = dict(de="der die das und ist nicht ein eine mit", es="el la los que de y es una por", fr="le la les et est une des que pour",
             it="il la che di e un per non sono", pt="o a que de e um uma para não", fi="ja on ei se että hän oli mutta kun",
             sw="na ya wa kwa ni katika la za kuwa", vi="và là của có không một những được cho", en="the and is of to a in that it")


def is_lang(text, code):
    if code in SCRIPTS:
        letters = [c for c in text if c.isalpha()]
        return bool(letters) and len(re.findall(f"[{SCRIPTS[code]}]", text)) > 0.5 * len(letters)
    toks = re.findall(r"\w+", text.lower())
    n = {k: sum(t in v.split() for t in toks) for k, v in WORDS.items()}
    return bool(toks) and n.get(code, 0) > 0 and n.get(code, 0) == max(n.values())


def cmp(n, rel, ref):
    return n < ref if rel == "less than" else n >= ref


def n_sentences(text):
    return len([s for s in re.split(r"(?<=[.!?])[\"')\]]*\s+", text.strip()) if s.strip()])


def follows(name, kw, text, prompt):
    t, low = text, text.lower()
    if name == "keywords:existence":
        return all(re.search(k, t, flags=re.I) for k in kw["keywords"])
    if name == "keywords:forbidden_words":
        return not any(re.search(r"\b" + w + r"\b", t, flags=re.I) for w in kw["forbidden_words"])
    if name == "keywords:frequency":
        return cmp(len(re.findall(kw["keyword"], t, flags=re.I)), kw["relation"], kw["frequency"])
    if name == "keywords:letter_frequency":
        return cmp(low.count(kw["letter"].lower()), kw["let_relation"], kw["let_frequency"])
    if name == "language:response_language":
        return is_lang(t, kw["language"])
    if name == "length_constraints:number_sentences":
        return cmp(n_sentences(t), kw["relation"], kw["num_sentences"])
    if name == "length_constraints:number_words":
        return cmp(len(re.findall(r"\w+", t)), kw["relation"], kw["num_words"])
    if name == "length_constraints:number_paragraphs":
        ps = re.split(r"\s?\*\*\*\s?", t)
        if any(not p.strip() for p in ps[1:-1]):
            return False
        return sum(bool(p.strip()) for p in ps) == kw["num_paragraphs"]
    if name == "length_constraints:nth_paragraph_first_word":
        ps = re.split(r"\n\n", t)
        n = sum(bool(p.strip()) for p in ps)
        if kw["nth_paragraph"] > n or not ps[kw["nth_paragraph"] - 1].strip():
            return False
        w = re.split(r"[.,?!'\"]", ps[kw["nth_paragraph"] - 1].strip().split()[0].lstrip("'\"").lower())[0]
        return n == kw["num_paragraphs"] and w == kw["first_word"].lower()
    if name == "detectable_content:number_placeholders":
        return len(re.findall(r"\[.*?\]", t)) >= kw["num_placeholders"]
    if name == "detectable_content:postscript":
        m = kw["postscript_marker"]
        pat = r"\s*p\.\s?p\.\s?s.*$" if m == "P.P.S" else r"\s*p\.\s?s\..*$" if m == "P.S." else r"\s*" + m.lower() + r".*$"
        return bool(re.findall(pat, low, flags=re.M))
    if name == "detectable_format:number_bullet_lists":
        n = len(re.findall(r"^\s*\*[^\*].*$", t, flags=re.M)) + len(re.findall(r"^\s*-.*$", t, flags=re.M))
        return n == kw["num_bullets"]
    if name == "detectable_format:constrained_response":
        return any(o in t.strip() for o in ("My answer is yes.", "My answer is no.", "My answer is maybe."))
    if name == "detectable_format:number_highlighted_sections":
        n = sum(bool(h.strip("*").strip()) for h in re.findall(r"\*[^\n\*]*\*", t))
        n += sum(bool(h.removeprefix("**").removesuffix("**").strip()) for h in re.findall(r"\*\*[^\n\*]*\*\*", t))
        return n >= kw["num_highlights"]
    if name == "detectable_format:multiple_sections":
        return len(re.split(r"\s?" + kw["section_spliter"].strip() + r"\s?\d+\s?", t)) - 1 >= kw["num_sections"]
    if name == "detectable_format:json_format":
        s = t.strip()
        for p in ("```json", "```Json", "```JSON", "```"):
            s = s.removeprefix(p)
        try:
            json.loads(s.removesuffix("```").strip())
            return True
        except ValueError:
            return False
    if name == "detectable_format:title":
        return any(x.lstrip("<").rstrip(">").strip() for x in re.findall(r"<<[^\n]+>>", t))
    if name == "combination:two_responses":
        ps = t.split("******")
        if any(not p.strip() for p in ps[1:-1]):
            return False
        v = [p.strip() for p in ps if p.strip()]
        return len(v) == 2 and v[0] != v[1]
    if name == "combination:repeat_prompt":
        return low.strip().startswith(kw["prompt_to_repeat"].strip().lower())
    if name == "startend:end_checker":
        return low.strip().strip('"').endswith(kw["end_phrase"].strip().lower())
    if name == "startend:quotation":
        s = t.strip()
        return len(s) > 1 and s[0] == s[-1] == '"'
    if name == "change_case:capital_word_frequency":
        return cmp(sum(w.isupper() for w in re.findall(r"[\w'-]+", t)), kw["capital_relation"], kw["capital_frequency"])
    if name == "change_case:english_capital":
        return t.isupper()
    if name == "change_case:english_lowercase":
        return t.islower()
    if name == "punctuation:no_comma":
        return "," not in t
    raise KeyError(name)


def ifeval(ex, text):
    """One 0/1 per instruction of the prompt. An empty response follows nothing."""
    m = ex["meta"]
    return [int(bool(text.strip()) and bool(follows(n, k, text, ex["question"]))) for n, k in zip(m["instruction_id_list"], m["kwargs"])]


def test_set(args, bench, n):
    """The first n test prompts in the hashed order. Nothing is trained here, so the whole GSM8K and SVAMP files are test data."""
    if bench in fa.NUMERIC:
        exs = fa.load2(args.data, bench)
        return fa.rx.ordered_sample(exs, min(n, len(exs)))
    return fa.test_set(args, bench, n)

"""Phase split of reasoning traces (Sec. 3.2, tab:phase; rules in Appendix A).

A sentence *commits* to a candidate option if it contains a conclusion cue
followed within 40 characters by a capital option letter, or an option letter
followed by "is correct/best" or "fits/matches", excluding negated mentions.
  first  = end of the first committing sentence (end of pre-commitment)
  stable = start of the run of commitments to the final answer that is never
           left again (end of oscillation); the rest is verification.
Positions are character fractions of the trace; token counts per phase are the
fraction times the response's completion_tokens.
"""
import collections, re

import numpy as np

from . import loaders

CUE = r"(?i:\b(?:answer|correct|choose|chose|pick|go with|select|so|thus|therefore|hence|must be|should be|would be|it'?s|it is|likely|best|right|final))"
PAT = [re.compile(CUE + r"\b[^.\n?]{0,40}?(?<![A-Za-z])(?i:(?:option|choice)\s*)?\(?\*{0,2}([A-D])\*{0,2}\)?(?![A-Za-z'\u2019])"),
       re.compile(r"(?i:\b(?:option|choice))\s*\(?([A-D])\)?\s*(?i:(?:is|seems|fits|matches|makes|works|captures|aligns))\b"),
       re.compile(r"(?<![A-Za-z])\(?([A-D])\)?\s+(?i:(?:is|seems)\s+(?:the\s+)?(?:correct|right|best|answer))")]
SPLIT = re.compile(r"(?<=[.!?\n])\s+")
NEG = re.compile(r"(?i)^[\s)*:,-]*(?:is |seems |would be |are )?(?:\w+ ){0,2}(?:wrong|incorrect|inaccurate|not\b|no\b|isn'?t|doesn'?t|unlikely|eliminat|rule[sd]? out|out\b|false|off\b|weak|irrelevant|less\b|partial|might be|may be|could be)")


def commits(reason):
    """[(char end of committing sentence, letter)]"""
    out, pos = [], 0
    reason = re.sub(r"\(A/B/C/D\)", "", reason)   # a restated "(A/B/C/D)" instruction is not a commitment
    for s in SPLIT.split(reason):
        i = reason.find(s, pos); pos = i + len(s) if i >= 0 else pos
        hits = [m for p in PAT for m in p.finditer(s) if not NEG.match(s[m.end():m.end() + 40])]
        if hits:
            m = max(hits, key=lambda m: m.start()); out.append((pos, m.group(1).upper()))
    return out


def split(reason, final):
    c = commits(reason); n = len(reason) or 1
    if not c or not final:
        return None
    seq = [l for _, l in c]
    flips = sum(1 for a, b in zip(seq, seq[1:]) if a != b)
    k = len(c) - 1
    if seq[-1] != final:
        return {"first": c[0][0] / n, "stable": None, "flips": flips}
    while k > 0 and seq[k - 1] == final:
        k -= 1
    return {"first": c[0][0] / n, "stable": c[k][0] / n, "flips": flips}


def _traces(model, data):
    q = lambda f: loaders.path(data, "quality", f)
    if model == "glyph":
        for d in loaders.read_jsonl(q("glyph.jsonl")):
            if d["arm"] not in ("glyph_text", "glyph_img"):
                continue
            m = re.search(r"(?s)<think>(.*?)</think>", d["out"]); reason = m.group(1) if m else d["out"]
            yield d["arm"], (d["qi"],), 0, bool(d["ok"]), d["dec_tok"], reason, d["pred"]
        return
    if model in ("qwen", "glm"):
        arms = {"qwen": ["text", "img_fs19_fw1750", "img_base"], "glm": ["text", "img_fs18", "img_fs16"]}[model]
        for d in loaders.read_jsonl(q(f"{model}.jsonl")):
            if d["arm"] not in arms:
                continue
            pred = (d.get("answer_full") or "").strip()[:1] if d.get("ans_starts_letter") else ""
            ok = bool(d["correct"])
            yield d["arm"], (d["art"], d["qi"]), d["rep"], ok, d["completion_tokens"], d.get("reasoning") or "", d["gold"] if ok else pred
        return
    fn, arms, repk = {"k3": ("k3.jsonl", ["text_t08", "img_base_t08"], "seed"), "ds": ("ds.jsonl", ["text", "img_ds_fs20"], "rep")}[model]
    for d in loaders.read_jsonl(q(fn)):
        if d["arm"] not in arms or "reasoning" not in d:
            continue
        ok = bool(d["correct"]); pred = (d.get("answer") or d.get("answer_full") or "").strip()[:1]
        yield d["arm"], (d["art"], d["qi"]), d[repk], ok, d["completion_tokens"], d.get("reasoning") or "", d["gold"] if ok else pred


def split_table(model, data):
    """{(arm, q, rep): (ok, dec, first, stable, flips)}; first/stable rounded to 4 decimals (None if not detected)."""
    R = {}
    for arm, q, rep, ok, dec, reason, final in _traces(model, data):
        s = split(reason, final)
        if s is None:
            R[(arm, q, rep)] = (ok, dec, None, None, 0)
        else:
            R[(arm, q, rep)] = (ok, dec, round(s["first"], 4), None if s["stable"] is None else round(s["stable"], 4), s["flips"])
    return R


PAIRS = {"qwen": [("text", "img_fs19_fw1750"), ("text", "img_base")], "glm": [("text", "img_fs18"), ("text", "img_fs16")],
         "glyph": [("glyph_text", "glyph_img")], "k3": [("text_t08", "img_base_t08")], "ds": [("text", "img_ds_fs20")]}


def phase_shares(R, ta, ia):
    """Pairs answered correctly in both modes with a detected stable commitment in both traces."""
    keys = [(q, rp) for (a, q, rp) in R if a == ta and (ia, q, rp) in R]
    cov = {a: float(np.mean([R[(a, q, rp)][3] is not None for q, rp in keys])) for a in (ta, ia)}
    both = [(R[(ta, q, rp)], R[(ia, q, rp)]) for q, rp in keys
            if R[(ta, q, rp)][0] and R[(ia, q, rp)][0] and R[(ta, q, rp)][3] is not None and R[(ia, q, rp)][3] is not None]
    seg = lambda x: float(x[1]) * np.array([x[2], x[3] - x[2], 1 - x[3]])
    d = np.array([seg(i) - seg(t) for t, i in both]); tot = d.sum()
    ex = d.sum(1); top = ex >= np.quantile(ex, 0.9)
    fl_t = np.array([t[4] for t, _ in both], float); fl_v = np.array([i[4] for _, i in both], float)
    return dict(pairs=len(both), cov_t=cov[ta], cov_v=cov[ia], extra=float(ex.mean()),
                pre=float(d[:, 0].sum() / tot), osc=float(d[:, 1].sum() / tot), verify=float(d[:, 2].sum() / tot),
                top10_flips_img=float(fl_v[top].mean()), top10_flips_text=float(fl_t[top].mean()))

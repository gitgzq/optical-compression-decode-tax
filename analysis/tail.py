"""Heavy tail of image-mode decode and related descriptive statistics (Sec. 2.2, 3.4, 3.5, 5.1)."""
import collections

import numpy as np

from . import loaders
from .cost import all_image_bill


def _by_q(fn, ta, ia, okf=None):
    R = collections.defaultdict(lambda: collections.defaultdict(dict))
    for x in loaders.read_jsonl(fn):
        if x["arm"] in (ta, ia):
            ok = float((okf or (lambda y: y["correct"]))(x))
            R[(x["art"], x["qi"])]["t" if x["arm"] == ta else "v"][x.get("rep", x.get("tier"))] = (x["prompt_tokens"], x["completion_tokens"], ok)
    return R


def top10_share(dv):
    s = np.sort(dv)[::-1]; k = int(np.ceil(0.1 * len(s)))
    return float(s[:k].sum() / s.sum())


def persistence(R):
    """P(next sample of the same question is above the p90 | this one is), image mode; first two samples."""
    reps = sorted(set.intersection(*[set(R[q]["v"]) for q in R])); qs = sorted(R)
    M = np.array([[R[q]["v"][r][1] for r in reps] for q in qs], float)
    a, b = M[:, 0], M[:, 1]; m = a > np.percentile(a, 90)   # first two samples of each question
    return float(np.mean(b[m] > np.percentile(b, 90)))


def easiest_quintile_dv(R):
    """Image-mode decode mean/median in the easiest quintile (binned by text-mode decode of the other samples)."""
    reps = sorted(set.intersection(*[set(R[q]["t"]) & set(R[q]["v"]) for q in R])); qs = sorted(R); r1 = reps[1]
    dto = np.array([np.mean([R[q]["t"][r][1] for r in reps if r != r1]) for q in qs])
    dv = np.array([R[q]["v"][r1][1] for q in qs], float)
    b = np.digitize(dto, np.percentile(dto, [20, 40, 60, 80])); m = b == 0
    return float(dv[m].mean()), float(np.median(dv[m]))


def mean_residual_life(dv, t):
    return float((dv[dv > t] - t).mean())


def qwen_sweep(data, arms):
    """Qwen compression sweep: c, r, accuracy, p90 of image decode and share of outputs over 3k tokens."""
    out = {}
    for a in arms:
        d = loaders.quality(loaders.path(data, "quality", "qwen.jsonl"), "text", a)
        out[a] = dict(c=float(d["pt"].sum() / d["pv"].sum()), r=float(d["dv"].sum() / d["dt"].sum()), acc=float(d["si"].mean()), acc_t=float(d["st"].mean()),
                      p90=float(np.percentile(d["dv"], 90)), p90_idx=float(np.sort(d["dv"])[int(0.9 * len(d["dv"]))]), over3k=float(np.mean(d["dv"] > 3000)), d=d)
    return out


def think_answer(d):
    """Split completion tokens into reasoning / final answer by character share (LongBench)."""
    def sp(rec):
        rs, pr = rec.get("reasoning") or "", rec.get("pred") or ""; n = len(rs) + len(pr) or 1; c = rec["completion_tokens"]
        return c * len(rs) / n, c * len(pr) / n
    t = np.array([sp(r) for r in d["rec_t"]]); v = np.array([sp(r) for r in d["rec_v"]])
    return dict(ans_ratio=float(v[:, 1].sum() / t[:, 1].sum()), extra_think_share=float((v - t).sum(0)[0] / (v - t).sum()))


def by_subset(d, w):
    out = {}
    for g in sorted(set(d["grp"])):
        m = d["grp"] == g; e = loaders.subset(d, m)
        out[g] = dict(r=float(e["dv"].sum() / e["dt"].sum()), c=float(e["pt"].sum() / e["pv"].sum()), bill=all_image_bill(e, w),
                      trunc_v=float(e["tri"].mean()), trunc_t=float(e["trt"].mean()))
    return out


def length_bins(d, w, edges=(2000, 4000, 16000)):
    out = {}
    for lo, hi in zip((0,) + edges[:-1], edges):
        m = (d["pt"] > lo) & (d["pt"] <= hi)
        if m.any():
            out[(lo, hi)] = all_image_bill(loaders.subset(d, m), w)
    return out

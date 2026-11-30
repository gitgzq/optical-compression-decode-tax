"""Serving-side reasoning effort (Sec. 5.1, tab:effort).

The method (gate P_t > 4000 and c_i >= 1.60, fallback at T = (P_t - P_v)/w) is
evaluated at each effort setting relative to text at the same effort ("same")
and relative to text at the default effort ("default").
"""
import collections, os

import numpy as np

from . import loaders
from .cost import macro

P0, C0 = 4000, 1.60


# ---------------------------------------------------------------- QuALITY full sets (3 samples; per-sample means)
def _load_q(fn, ta, ia):
    R = {}
    for x in loaders.read_jsonl(fn):
        if "error" in x or x["arm"] not in (ta, ia):
            continue
        rep = x.get("rep", x.get("seed"))
        if rep not in (0, 1, 2):
            continue
        x = dict(x)
        if "answer" in x:
            x["correct"] = loaders.effort_tol(x["answer"]) == x["gold"]
        R[("t" if x["arm"] == ta else "v", rep, x["art"], x["qi"])] = x
    return R


def quality_full(spec, base_spec, W):
    """spec = (file, text arm, image arm); base_spec = default-effort spec. Averages per-sample statistics over samples 0-2."""
    R, base = _load_q(*spec), _load_q(*base_spec); rows = []
    for rep in (0, 1, 2):
        ks = sorted(k[2:] for k in R if k[0] == "t" and k[1] == rep and ("v", rep) + k[2:] in R and ("t", rep) + k[2:] in base)
        g = lambda D, s, f: np.array([float(D[(s, rep) + k][f]) for k in ks])
        Pt, Dt, Ct = g(R, "t", "prompt_tokens"), g(R, "t", "completion_tokens"), g(R, "t", "correct")
        Pv, Dv, Cv = g(R, "v", "prompt_tokens"), g(R, "v", "completion_tokens"), g(R, "v", "correct")
        Bt = (g(base, "t", "prompt_tokens") + W * g(base, "t", "completion_tokens")).sum(); Ca = g(base, "t", "correct")
        T = (Pt - Pv) / W; gate = (Pt > P0) & (Pt / Pv >= C0); fb = gate & (Dv > T)
        mb = np.where(~gate, Pt + W * Dt, np.where(fb, Pv + W * T + Pt + W * Dt, Pv + W * Dv)).sum(); macc = np.where(gate & ~fb, Cv, Ct).mean()
        rows.append([Dt.mean(), Dv.mean(), Dv.mean() / Dt.mean(), np.median(T[gate]), fb.sum() / gate.sum(),
                     mb / (Pt + W * Dt).sum(), 100 * (macc - Ct.mean()), (Pt + W * Dt).sum() / Bt, mb / Bt, 100 * (macc - Ca.mean())])
    m = np.mean(rows, 0)
    return dict(Dt=m[0], Dv=m[1], ratio=m[2], T_med=m[3], fb=m[4], same_bill=m[5], same_dacc=m[6], text_bill=m[7], def_bill=m[8], def_dacc=m[9])


# ---------------------------------------------------------------- LongBench / validation sets (pooled over 3 samples)
def lb_eval(d, W):
    G = sorted(set(d["grp"])); acc = lambda s: np.mean([s[d["grp"] == x].mean() for x in G])
    ct = d["pt"] + W * d["dt"]; T = (d["pt"] - d["pv"]) / W; g = (d["pt"] > P0) & (d["pt"] / d["pv"] >= C0); fb = g & (d["dv"] > T)
    b = np.where(~g, ct, np.where(fb, d["pv"] + W * T + ct, d["pv"] + W * d["dv"])).sum() / ct.sum(); s = np.where(~g | fb, d["st"], d["si"])
    return dict(n=len(d["pt"]), ta=acc(d["st"]), b=b, dl=acc(s) - acc(d["st"]), tb=ct.sum())


def lb_pair(d, d0, W):
    """(same bill, same dacc, default bill, default dacc) of run d against default-effort run d0."""
    e, e0 = lb_eval(d, W), lb_eval(d0, W)
    scale = e["tb"] / e0["tb"] * e0["n"] / e["n"]
    return e["b"], e["dl"], e["b"] * scale, e["ta"] + e["dl"] - e0["ta"]


# ---------------------------------------------------------------- 200-question probes (1 sample)
def _probe_load(fn, keep):
    R = {}
    for x in loaders.read_jsonl(fn):
        if "error" in x:
            continue
        x = dict(x)
        if "answer" in x and "gold" in x:
            x["correct"] = loaders.effort_tol(x["answer"]) == x["gold"]
        k = keep(x)
        if k:
            R[k] = x
    return R


def probe_stats(R, ta, ia, W):
    ks = [k[1:] for k in R if k[0] == ta and (ia,) + k[1:] in R]
    g = lambda a, f: np.array([float(R[(a,) + k][f]) for k in ks])
    Pt, Dt, Ct, Pv, Dv, Cv = g(ta, "prompt_tokens"), g(ta, "completion_tokens"), g(ta, "correct"), g(ia, "prompt_tokens"), g(ia, "completion_tokens"), g(ia, "correct")
    T = (Pt - Pv) / W; tb = (Pt + W * Dt).sum(); gate = (Pt > P0) & (Pt / Pv >= C0); fb = gate & (Dv > T)
    gb = np.where(~gate, Pt + W * Dt, np.where(fb, Pv + W * T + Pt + W * Dt, Pv + W * Dv)).sum()
    ga = np.where(gate & ~fb, Cv, Ct).mean()
    return dict(n=len(ks), tacc=100 * Ct.mean(), iacc=100 * Cv.mean(), Dt=Dt.mean(), Dv=Dv.mean(), gb=gb / tb, gd=100 * (ga - Ct.mean()),
                gate=gate.mean(), fb=fb.sum() / max(gate.sum(), 1), tb=tb)


def probes(data):
    q = lambda f: loaders.path(data, "quality", f)
    qkeep = lambda arms, sub=None: (lambda x: (x["arm"], x["art"], x["qi"]) if x.get("rep", 0) == 0 and x["arm"] in arms and (sub is None or (x["art"], x["qi"]) in sub) else None)
    out = {}
    # Kimi-K3: default = full run sample 0 on the same 200 questions
    E = _probe_load(q("probe_k3_effort.jsonl"), lambda x: (x["arm"], x["art"], x["qi"])); sub = {k[1:] for k in E}
    Bk = _probe_load(q("k3.jsonl"), lambda x: (x["arm"], x["art"], x["qi"]) if x["seed"] == 0 and x["arm"] in ("text_t08", "img_base_t08") and (x["art"], x["qi"]) in sub else None)
    base = probe_stats(Bk, "text_t08", "img_base_t08", 5)
    for e in ("low", "high"):
        out[("k3", e)] = (probe_stats(E, f"text_t08_eff{e}", f"img_base_t08_eff{e}", 5), base)
    out[("k3", "max")] = (base, base)
    A = ("text", "img_ds_fs20")
    base = probe_stats(_probe_load(q("probe_ds_fontsize.jsonl"), qkeep(A)), *A, 4)
    out[("ds", "75")] = (base, base)
    for e in ("50", "100"):
        out[("ds", e)] = (probe_stats(_probe_load(q(f"probe_ds_eff{e}.jsonl"), qkeep(A)), *A, 4), base)
    sub = {(x["art"], x["qi"]) for x in loaders.read_jsonl(q("probe_glm_efflow.jsonl"))}
    A = ("text", "img_fs16")
    base = probe_stats(_probe_load(q("glm.jsonl"), qkeep(A, sub)), *A, 5)
    for e in ("low", "high"):
        out[("glm", e)] = (probe_stats(_probe_load(q(f"probe_glm_eff{e}.jsonl"), qkeep(A)), *A, 5), base)
    out[("glm", "max")] = (base, base)
    res = {}
    for k, (s, b) in out.items():
        tabs = s["tb"] / b["tb"] * b["n"] / s["n"]
        res[k] = dict(Dt=s["Dt"], Dv=s["Dv"], ratio=s["Dv"] / s["Dt"], fb=s["fb"], text_bill=tabs, same_bill=s["gb"], same_dacc=s["gd"],
                      def_bill=s["gb"] * tabs, def_dacc=s["tacc"] + s["gd"] - b["tacc"], img_dacc=s["iacc"] - s["tacc"])
    return res

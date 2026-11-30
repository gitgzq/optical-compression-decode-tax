"""Reasoning budgets on both paths (Sec. 5.1, Figure 4).

Six arms per model: {text, image} x B in {none, 1000, 300} ("Keep your thinking
within B tokens."), first three samples of each question. Saving = 1 - bill
relative to unbudgeted text; accuracy change in points. Kimi-K3 answers are
parsed with the generic rule (tol2), DeepSeek with its harness's correct field.
Fallback = unbudgeted image path with gate P_t > 4000, c_i >= 1.60 and saving
budget T; 'fallback_tb300' sends its text requests (gated-out and retries) with B=300.
"""
import collections

import numpy as np

from . import loaders

POL = [("text", 0), ("text", 1000), ("text", 300), ("img", 0), ("img", 1000), ("img", 300)]


def load(data, m):
    C = collections.defaultdict(dict)
    q = lambda f: loaders.path(data, "quality", f)
    J = lambda f: (d for d in loaders.read_jsonl(f) if "error" not in d)
    if m == "k3":
        src = [d for d in J(q("k3.jsonl")) if d["arm"] in ("text_t08", "img_base_t08") and d["seed"] in (0, 1, 2)] + list(J(q("k3_budget.jsonl")))
        for d in src:
            mode = "text" if d["arm"].startswith("text") else "img"; b = int(d["arm"].rsplit("budget", 1)[1]) if "budget" in d["arm"] else 0
            C[(d["art"], d["qi"], d["seed"])][(mode, b)] = (d["prompt_tokens"], d["completion_tokens"], loaders.tol2(d.get("answer")) == d["gold"])
    else:
        src = [d for d in J(q("ds.jsonl")) if d["arm"] in ("text", "img_ds_fs20")] + list(J(q("ds_budget.jsonl")))
        for d in src:
            if d["rep"] not in (0, 1, 2):
                continue
            mode = "text" if d["arm"].startswith("text") else "img"; b = int(d["arm"].rsplit("budget", 1)[1]) if "budget" in d["arm"] else 0
            C[(d["art"], d["qi"], d["rep"])][(mode, b)] = (d["prompt_tokens"], d["completion_tokens"], bool(d["correct"]))
    return {k: v for k, v in C.items() if all(p in v for p in POL)}


def _arrays(C, keys):
    return {p: np.array([C[k][p] for k in keys], float) for p in POL}


def points(P, w, ix=None):
    if ix is not None:
        P = {p: v[ix] for p, v in P.items()}
    t = P[("text", 0)]; base = (t[:, 0] + w * t[:, 1]).sum(); a0 = t[:, 2].mean()
    res = {p: (1 - (P[p][:, 0] + w * P[p][:, 1]).sum() / base, 100 * (P[p][:, 2].mean() - a0)) for p in POL}
    v = P[("img", 0)]; Pt, Dt, st = t[:, 0], t[:, 1], t[:, 2]; Pv, Dv, sv = v[:, 0], v[:, 1], v[:, 2]; T = (Pt - Pv) / w
    gate = (Pt > 4000) & (Pt / Pv >= 1.60); fb = gate & (Dv > T)
    cost = np.where(~gate, Pt + w * Dt, np.where(fb, Pv + w * T + Pt + w * Dt, Pv + w * Dv)); sc = np.where(~gate | fb, st, sv)
    res[("fallback", 0)] = (1 - cost.sum() / base, 100 * (sc.mean() - a0))
    t3 = P[("text", 300)]
    cost3 = np.where(~gate, t3[:, 0] + w * t3[:, 1], np.where(fb, Pv + w * T + t3[:, 0] + w * t3[:, 1], Pv + w * Dv)); sc3 = np.where(~gate | fb, t3[:, 2], sv)
    res[("fallback_tb300", 0)] = (1 - cost3.sum() / base, 100 * (sc3.mean() - a0))
    return res


def decode_ratio(P, b):
    return float(P[("img", b)][:, 1].sum() / P[("text", b)][:, 1].sum())


def best_mix(pts, s0):
    """Best accuracy of a random mix of any two budgeted paths at saving s0."""
    best = -99
    for p in POL:
        for q in POL:
            (s1, a1), (s2, a2) = pts[p], pts[q]
            if s1 <= s0 <= s2 and s2 > s1:
                lam = (s0 - s1) / (s2 - s1); best = max(best, (1 - lam) * a1 + lam * a2)
    return best


def figure(data, m, w, B=1000, seed=20261103):
    C = load(data, m); keys = sorted(C); P = _arrays(C, keys); e = points(P, w)
    arts = sorted({k[0] for k in keys}); by = collections.defaultdict(list)
    for j, k in enumerate(keys):
        by[k[0]].append(j)
    rng = np.random.default_rng(seed); bs = collections.defaultdict(list)
    for _ in range(B):
        ix = np.array([x for j in rng.integers(0, len(arts), len(arts)) for x in by[arts[j]]]); r = points(P, w, ix)
        for p, v in r.items():
            bs[p].append(v)
    ci = {p: tuple(map(tuple, np.percentile(np.array(v), [2.5, 97.5], axis=0))) for p, v in bs.items()}
    s0, a0 = e[("fallback_tb300", 0)]
    # random mix of the two B=300 paths at the saving of plain fallback
    (st3, at3), (si3, ai3) = e[("text", 300)], e[("img", 300)]; sf = e[("fallback", 0)][0]
    lam = (sf - st3) / (si3 - st3); mix_at_fallback = (1 - lam) * at3 + lam * ai3
    return dict(points=e, ci=ci, n=len(keys), mix300_at_fallback=float(mix_at_fallback), best_mix_at_combo=float(best_mix(e, s0)),
                r_none=decode_ratio(P, 0), r_1000=decode_ratio(P, 1000), r_300=decode_ratio(P, 300), P=P, keys=keys)


def combo_vs_mix_boot(fig, w, B=2000, seed=0):
    """Paired article bootstrap of (fallback with text B=300) minus (best mix at the same saving)."""
    P, keys = fig["P"], fig["keys"]
    art = np.array([str(k[0]) for k in keys]); ua = np.unique(art); idx = {a: np.where(art == a)[0] for a in ua}
    rng = np.random.default_rng(seed); D = []
    for _ in range(B):
        ix = np.concatenate([idx[a] for a in rng.choice(ua, len(ua))]); r = points(P, w, ix)
        D.append(r[("fallback_tb300", 0)][1] - best_mix(r, r[("fallback_tb300", 0)][0]))
    e = fig["points"]
    return float(e[("fallback_tb300", 0)][1] - fig["best_mix_at_combo"]), tuple(np.percentile(D, [2.5, 97.5]))

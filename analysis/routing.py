"""Per-question routing (Sec. 5): oracle headroom, predictors before generation, Measure Transport.

A router sends a question to the image path when its predicted difficulty is
low (or predicted saving high); thresholds are swept over percentiles and the
lowest bill within an accuracy budget relative to all-text is reported.
"""
import collections, csv, json

import numpy as np

from . import loaders
from .cost import bill_acc, macro


def rank(v):
    """Average ranks (ties share the mean rank)."""
    v = np.asarray(v, float); o = np.argsort(v, kind="mergesort"); r = np.empty(len(v)); r[o] = np.arange(len(v))
    u, inv = np.unique(v, return_inverse=True)
    return (np.bincount(inv, r) / np.bincount(inv))[inv]


def spearman(a, b):
    return float(np.corrcoef(rank(a), rank(b))[0, 1])


# ---------------------------------------------------------------- question-level tables (Kimi-K3 QuALITY)
def k3_question_means(data, ta="text_t08", ia="img_base_t08", tiers=None):
    """{(art, qi): {arm: [P, D, ok] means over samples}} with lenient Kimi-K3 parsing."""
    R = collections.defaultdict(lambda: collections.defaultdict(list))
    for x in loaders.read_jsonl(loaders.path(data, "quality", "k3.jsonl")):
        if x["arm"] in (ta, ia) and (tiers is None or x["tier"] in tiers):
            R[(x["art"], x["qi"])][x["arm"]].append((x["prompt_tokens"], x["completion_tokens"], float(loaders.k3_ok(x))))
    return {q: {a: np.mean(v[a], 0) for a in (ta, ia)} for q, v in R.items() if ta in v and ia in v}


def threshold_sweep(score, ct, ci, at, ai, tols=(0.005, 0.01), step=5):
    """Send the questions with score <= percentile p to images (p = 0, step, ..., 100). Returns {tol: (bill, acc, pct)}."""
    base = ct.sum(); a0 = at.mean(); best = {}
    for pct in range(0, 101, step):
        m = score <= np.percentile(score, pct) if pct else np.zeros(len(score), bool)
        b = np.where(m, ci, ct).sum() / base; a = np.where(m, ai, at).mean()
        for t in tols:
            if a >= a0 - t and b < best.get(t, (9,))[0]:
                best[t] = (float(b), float(a), pct)
    return best


def router_eval(data, scores, w=5):
    """Route Kimi-K3 (t=0.8, 5 samples) by question-level scores {name: {(art,qi): score}} (low = easy = image)."""
    Q = k3_question_means(data); qs = sorted(Q)
    A = {a: np.array([Q[q][a] for q in qs]) for a in ("text_t08", "img_base_t08")}
    ct = A["text_t08"][:, 0] + w * A["text_t08"][:, 1]; ci = A["img_base_t08"][:, 0] + w * A["img_base_t08"][:, 1]
    dT = A["text_t08"][:, 1]; out = {}
    for name, S in scores.items():
        s = np.array([S[q] for q in qs], float)
        out[name] = dict(rho=spearman(s, dT), **{f"bill@{t}": v[0] for t, v in threshold_sweep(s, ct, ci, A["text_t08"][:, 2], A["img_base_t08"][:, 2]).items()})
    bi = ci.sum() / ct.sum(); at, ai = A["text_t08"][:, 2].mean(), A["img_base_t08"][:, 2].mean()
    out["random"] = {"bill@0.01": float(1 - (1 - bi) * min(1, 0.01 / max(at - ai, 1e-9)))}
    return out


def router_scores_csv(p):
    S = collections.defaultdict(dict)
    for r in csv.DictReader(open(p)):
        for k, v in r.items():
            if k not in ("art", "qi"):
                S[k][(int(r["art"]), int(r["qi"]))] = float(v)
    return S


def oracle_curve(data, ta="text_t08", ia="img_base_t08", w=5):
    """Figure 3: easiest questions by text-mode length (mean over all samples) sent to images; same samples."""
    R = collections.defaultdict(dict)
    for x in loaders.read_jsonl(loaders.path(data, "quality", "k3.jsonl")):
        if x["arm"] in (ta, ia):
            R[((x["art"], x["qi"]), x.get("rep", x.get("tier")))][x["arm"]] = (x["prompt_tokens"], x["completion_tokens"], float(loaders.k3_ok(x)))
    keys = sorted(k for k in R if ta in R[k] and ia in R[k])
    A = {a: np.array([R[k][a] for k in keys], float) for a in (ta, ia)}
    qs = sorted({k[0] for k in keys}); qidx = {q: i for i, q in enumerate(qs)}; qi = np.array([qidx[k[0]] for k in keys])
    c = {a: A[a][:, 0] + w * A[a][:, 1] for a in (ta, ia)}; base = c[ta].sum()
    dq = (np.bincount(qi, A[ta][:, 1]) / np.bincount(qi))[qi]; rows = []
    for pct in range(0, 101, 5):
        m = dq <= np.percentile(dq, pct) if pct > 0 else np.zeros(len(keys), bool)
        rows.append(dict(pct=pct, frac=float(m.mean()), acc=float(100 * np.where(m, A[ia][:, 2], A[ta][:, 2]).mean()),
                         bill=float(np.where(m, c[ia], c[ta]).sum() / base)))
    return rows


def oracle_disjoint(data, rank_tiers=(1, 2), bill_tiers=(3, 4, 5), w=5):
    """Rank questions by text-mode length on two samples, bill on three others (Sec. 5)."""
    Qr = k3_question_means(data, tiers=set(rank_tiers)); Qb = k3_question_means(data, tiers=set(bill_tiers))
    qs = sorted(set(Qr) & set(Qb)); s = np.array([Qr[q]["text_t08"][1] for q in qs])
    A = {a: np.array([Qb[q][a] for q in qs]) for a in ("text_t08", "img_base_t08")}
    ct = A["text_t08"][:, 0] + w * A["text_t08"][:, 1]; ci = A["img_base_t08"][:, 0] + w * A["img_base_t08"][:, 1]
    best = threshold_sweep(s, ct, ci, A["text_t08"][:, 2], A["img_base_t08"][:, 2])
    rho = spearman(s, A["text_t08"][:, 1])
    return dict(rho=rho, b1=best[0.01][0], b05=best[0.005][0], allimg=float(ci.sum() / ct.sum()))


def proxy_router(data, w=5):
    """Route Kimi-K3 by the text-mode reasoning length of a cheaper model (Qwen / GLM), tab:pred.
    Gross: question-level means, P_t > 4000 gate, Delta >= -1 pt. Net: router cost charged at a price relative to Kimi-K3."""
    q = lambda f: loaders.path(data, "quality", f)

    def mean_arm(fn, arm, okf=None, rep0=False):
        R = collections.defaultdict(list)
        for x in loaders.read_jsonl(q(fn)):
            if x["arm"] == arm and (not rep0 or x["rep"] == 0):
                R[(x["art"], x["qi"])].append((x["prompt_tokens"], x["completion_tokens"], float((okf or (lambda y: y["correct"]))(x))))
        return {k: np.mean(v, 0) for k, v in R.items()}
    KT, KI = mean_arm("k3.jsonl", "text_t08", loaders.k3_ok), mean_arm("k3.jsonl", "img_base_t08", loaders.k3_ok)
    RT = {"qwen": mean_arm("qwen.jsonl", "text"), "glm": mean_arm("glm.jsonl", "text")}
    qs = sorted(set(KT) & set(KI) & set(RT["qwen"]) & set(RT["glm"]))
    A = lambda M, j: np.array([M[k][j] for k in qs])
    pt, dt, at, pv, dv, av = A(KT, 0), A(KT, 1), A(KT, 2), A(KI, 0), A(KI, 1), A(KI, 2)
    BT = (pt + w * dt).sum(); g = pt > 4000
    ev = lambda m: (np.where(m, pv + w * dv, pt + w * dt).sum() / BT, (np.where(m, av, at).mean() - at.mean()) * 100, m.mean())
    rk = lambda x: (np.argsort(np.argsort(x)) + 0.5) / len(x)
    out = {}
    for name in ("qwen", "glm"):
        u = rk(A(RT[name], 1))
        best = min((ev(g & (u <= qq)) for qq in np.linspace(0, 1, 101) if ev(g & (u <= qq))[1] >= -1.0), key=lambda t: t[0])
        out[name] = dict(rho=spearman(A(RT[name], 1), dt), gross=float(best[0]))
    # Qwen net: router priced at 5% of Kimi-K3, reads the full prompt, decode capped at the threshold length (q <= 0.6)
    dq = A(RT["qwen"], 1); u = rk(dq); cap = np.quantile(dq, 0.6); b, _, _ = ev(g & (u <= 0.6))
    out["qwen"]["net_5pct"] = float(b + (0.05 * (pt + w * np.minimum(dq, cap)))[g].sum() / BT)
    # GLM net at list prices (GLM $0.15/$0.50 vs Kimi-K3 $3/$15 per M tokens), single router sample, per-sample Kimi-K3 rows
    out["glm"].update(_glm_priced(data, w))
    return out


def _glm_priced(data, w):
    K = collections.defaultdict(dict)
    for x in loaders.read_jsonl(loaders.path(data, "quality", "k3.jsonl")):
        if x["arm"] in ("text_t08", "img_base_t08"):
            K[(x["art"], x["qi"], x.get("rep", x.get("tier")))]["t" if x["arm"] == "text_t08" else "v"] = (x["prompt_tokens"], x["completion_tokens"], float(loaders.k3_ok(x)))
    S = {}
    for x in loaders.read_jsonl(loaders.path(data, "quality", "glm.jsonl")):
        if x["arm"] == "text" and x["rep"] == 0:
            S[(x["art"], x["qi"])] = (x["prompt_tokens"], x["completion_tokens"])
    Sq = {}
    for x in loaders.read_jsonl(loaders.path(data, "quality", "qwen.jsonl")):
        if x["arm"] == "text" and x["rep"] == 0:
            Sq[(x["art"], x["qi"])] = 1
    rows = [k for k in K if len(K[k]) == 2 and k[:2] in S and k[:2] in Sq]
    A = lambda a, j: np.array([K[k][a][j] for k in rows], float)
    pt, dt, st, pv, dv, si = A("t", 0), A("t", 1), A("t", 2), A("v", 0), A("v", 1), A("v", 2)
    BT = (pt + w * dt).sum(); g = pt > 4000
    rp = np.array([S[k[:2]][0] for k in rows], float); rd = np.array([S[k[:2]][1] for k in rows], float)
    u = (np.argsort(np.argsort(rd)) + 0.5) / len(rd); kin, kout = 0.15 / 3, 0.5 / 3; best = None
    for q in np.linspace(0.05, 1, 96):
        cap = np.quantile(rd, q); m = g & (u <= q)
        b = np.where(~m, pt + w * dt, pv + w * dv).sum() / BT; d = (np.where(~m, st, si).mean() - st.mean()) * 100
        rc = (kin * rp[g] + kout * np.minimum(rd[g], cap)).sum() / BT
        if d >= -1 and (best is None or b + rc < best[0]):
            best = (b + rc, b)
    return dict(net_list=float(best[0]), gross_single=float(best[1]))


# ---------------------------------------------------------------- LongBench oracles (greedy Kimi-K3 run; DeepSeek)
def lb_oracles(d, w=5, tol=1.0):
    """(B) difficulty threshold d_t <= tau and (D) per-question knapsack oracle on the true saving and accuracy change."""
    DS = sorted(set(d["grp"])); M = {g: d["grp"] == g for g in DS}
    BT = (d["pt"] + w * d["dt"]).sum()

    def ev(mask):
        s = np.where(mask, d["si"], d["st"]); b = np.where(mask, d["pv"] + w * d["dv"], d["pt"] + w * d["dt"]).sum() / BT
        return b, macro(d, s) - macro(d, d["st"])
    best = None
    for t in np.unique(np.percentile(-d["dt"], np.linspace(0, 100, 401))):
        bb, dd = ev(-d["dt"] >= t)
        if dd >= -tol and (best is None or bb < best[0]):
            best = (bb, dd)
    S = (d["pt"] + w * d["dt"]) - (d["pv"] + w * d["dv"])
    wq = np.array([1 / (len(DS) * M[g].sum()) for g in d["grp"]]); loss = (d["st"] - d["si"]) * wq
    free = (S > 0) & (loss <= 0); mask = free.copy(); budget = tol + (-loss[free]).sum()
    cand = np.where((S > 0) & (loss > 0))[0]; cand = cand[np.argsort(-S[cand] / loss[cand])]
    for i in cand:
        if loss[i] <= budget:
            mask[i] = True; budget -= loss[i]
    ob = ev(mask)
    return dict(thr_bill=float(best[0]), thr_dacc=float(best[1]), knap_bill=float(ob[0]), knap_dacc=float(ob[1]))


def simple_oracle(d, w):
    """Image iff it is cheaper for this sample and not less accurate (DeepSeek, Sec. 5)."""
    ci = d["pv"] + w * d["dv"]; ct = d["pt"] + w * d["dt"]; use = (d["si"] >= d["st"]) & (ci < ct)
    return float(np.where(use, ci, ct).sum() / ct.sum()), macro(d, np.where(use, d["si"], d["st"])) - macro(d, d["st"])


def _knapsack(S, loss, budget):
    """Take every sample with S > 0 that loses no accuracy, then add the rest by S / loss until the accuracy budget is used."""
    m = (S > 0) & (loss <= 0); b = budget - loss[m].sum()
    c = np.where((S > 0) & (loss > 0))[0]; c = c[np.argsort(-S[c] / loss[c])]
    for i in c:
        if loss[i] <= b: m[i] = True; b -= loss[i]
    return m


def cross_sample_oracle(data, model, arm, w=5, budget=1.0):
    """Qwen/GLM (Sec. 6, "oracle that decides from other samples"): for each sample, the saving S and the accuracy
    difference are replaced by their means over the OTHER samples of the same question; questions are then chosen by a
    knapsack within a `budget`-point accuracy budget, and the decision is billed on the held-out sample. Because the
    decision uses other samples, the realised loss can exceed the budget."""
    fn = loaders.path(data, "quality", f"{model}.jsonl"); R = collections.defaultdict(dict)
    for x in loaders.read_jsonl(fn):
        if x["arm"] in ("text", arm):
            R[(x["art"], x["qi"])].setdefault(x["rep"], {})[x["arm"]] = (x["prompt_tokens"], x["completion_tokens"], float(x["correct"]))
    qs = sorted(R); reps = sorted({r for q in qs for r in R[q] if len(R[q][r]) == 2})
    rows = [(q, r) for q in qs for r in reps if len(R[q].get(r, {})) == 2]
    A = lambda a, j: np.array([R[q][r][a][j] for q, r in rows], float)
    pt, dt, st, pv, dv, si = A("text", 0), A("text", 1), A("text", 2), A(arm, 0), A(arm, 1), A(arm, 2)
    def other(a, j):
        return np.array([np.mean([R[q][s][a][j] for s in reps if s != r and len(R[q].get(s, {})) == 2] or [np.nan]) for q, r in rows])
    n = len(rows); bt = (pt + w * dt).sum()
    So = (pt + w * other("text", 1)) - (pv + w * other(arm, 1)); losso = (other("text", 2) - other(arm, 2)) / n * 100
    m = _knapsack(So, losso, budget)
    return float(np.where(m, pv + w * dv, pt + w * dt).sum() / bt), float(100 * (np.where(m, si, st).mean() - st.mean()))


# ---------------------------------------------------------------- Measure Transport (Tang et al. 2026)
MT_PARAMS = {"4B": (0.213, 0.627, 0.069, 1.28), "32B": (0.053, 0.233, 0.241, 1.55)}


def mt_C(feats, model, d, quality):
    """Dataset-level C per row from derived/mt_features.json."""
    lam = None
    if quality:
        f = feats["quality"]; return lambda l1, l2: np.full(len(d["pt"]), l1 * f["W"] + l2 * f["L"] * (1 - f["TRR"]))
    F = feats["longbench"][model]
    return lambda l1, l2: np.array([l1 * F[g]["W"] + l2 * F[g]["L"] * (1 - F[g]["TRR"]) for g in d["grp"]])


def mt_route(d, w, Cfn, variant):
    l1, l2, gm, tau = MT_PARAMS[variant]; ci = d["pt"] / d["pv"]
    if variant == "32B":   # diagnostic bounded-benefit rule (their App. F.2)
        ci = 1 + np.minimum(ci - 1, 0.30)
    te = (1 + gm - Cfn(l1, l2)) * ci; im = te >= tau; never = np.zeros(len(im), bool)
    return bill_acc(d, im, never, w, np.zeros(len(im)))


def random_at_equal_acc(d, w, dacc):
    """Random routing: expected bill when sending the fraction p of inputs to images, with p set to match dacc."""
    never = np.zeros(len(d["pt"]), bool)
    b1, a1, _ = bill_acc(d, ~never, never, w, np.zeros(len(never)))
    p = min(1.0, dacc / a1) if a1 < 0 else 1.0
    return float(1 - p * (1 - b1))


def ci_threshold_best(d, w, budget=1.0, grid=np.round(np.arange(1.0, 2.6, 0.01), 2)):
    """Lowest bill within a 1-point budget when only inputs with c_i >= t go to images (no fallback)."""
    never = np.zeros(len(d["pt"]), bool); best = None
    for t in grid:
        r = bill_acc(d, d["pt"] / d["pv"] >= t, never, w, np.zeros(len(never)))
        if r[1] >= -budget and (best is None or r[0] < best[0]):
            best = r
    return best


def mt_tau_best(d, w, Cfn, budget=1.0):
    l1, l2, gm, _ = MT_PARAMS["4B"]; te = (1 + gm - Cfn(l1, l2)) * d["pt"] / d["pv"]; never = np.zeros(len(te), bool); best = None
    for tau in np.unique(np.round(te, 4)).tolist() + [1e9]:
        r = bill_acc(d, te >= tau, never, w, np.zeros(len(te)))
        if r[1] >= -budget and (best is None or r[0] < best[0]):
            best = r
    return best


# ---------------------------------------------------------------- routers evaluated on subsets (tab:pred)
def qrank(x):
    """Average-rank quantiles in (0, 1)."""
    x = np.asarray(x, float); u, inv, cnt = np.unique(x, return_inverse=True, return_counts=True)
    start = np.r_[0, np.cumsum(cnt)[:-1]]
    return (start + (cnt - 1) / 2 + 0.5)[inv] / len(x)


def qspearman(a, b):
    return float(np.corrcoef(qrank(a), qrank(b))[0, 1])


def k3_labels(data):
    """Per-question Kimi-K3 outcomes keyed like the router files: LongBench (greedy run) by (subset, i), QuALITY by ("quality", 1000*art + qi)."""
    K = {}; KL = collections.defaultdict(dict)
    for x in loaders.read_jsonl(loaders.path(data, "longbench", "k3_greedy.jsonl")):
        if "error" not in x and "score" in x:
            KL[(x["ds"], x["i"])][x["arm"]] = x
    for k, a in KL.items():
        if len(a) == 2:
            K[k] = dict(pt=a["text"]["prompt_tokens"], dt=a["text"]["completion_tokens"], st=a["text"]["score"] * 100,
                        pv=a["img"]["prompt_tokens"], dv=a["img"]["completion_tokens"], sv=a["img"]["score"] * 100)
    Q = k3_question_means(data)
    for (ai, qi), v in Q.items():
        t, i = v["text_t08"], v["img_base_t08"]
        K[("quality", ai * 1000 + qi)] = dict(pt=t[0], dt=t[1], st=t[2] * 100, pv=i[0], dv=i[1], sv=i[2] * 100)
    return K


def subset_route(K, keys, signal, quality, n_random=0, rng=None, tol=1.0, w=5, p0=4000):
    """Route inputs with P_t > p0 to images when the signal's quantile is <= q (q swept 0..1 by 0.01);
    lowest bill with dacc >= -tol. With n_random > 0, also the mean curve of n_random random signals."""
    g = lambda f: np.array([K[q][f] for q in keys], float)
    pt, dt, st, pv, dv, sv = g("pt"), g("dt"), g("st"), g("pv"), g("dv"), g("sv")
    ds = np.array([q[0] for q in keys]); DS = sorted(set(ds)); BT = (pt + w * dt).sum(); gate = pt > p0
    acc = (lambda s: s.mean()) if quality else (lambda s: np.mean([s[ds == d].mean() for d in DS]))
    ev = lambda m: (np.where(m, pv + w * dv, pt + w * dt).sum() / BT, acc(np.where(m, sv, st)) - acc(st), m.mean())
    curve = lambda u: {round(q, 2): ev(gate & (u <= q + 1e-9)) for q in np.linspace(0, 1, 101)}
    best = lambda res: min(((v, q) for q, v in res.items() if v[1] >= -tol), key=lambda t: t[0][0])
    out = {}
    if signal is not None:
        (b, d, f), q = best(curve(qrank(signal))); out.update(rho=qspearman(signal, dt), bill=float(b), dacc=float(d))
    if n_random:
        cs = [curve(qrank(rng.random(len(keys)))) for _ in range(n_random)]
        rr = {q: tuple(np.mean([c[q][j] for c in cs]) for j in range(3)) for q in cs[0]}
        out["random"] = float(best(rr)[0][0])
    return out


def auc(y, s):
    y = np.asarray(y, bool); s = np.asarray(s, float)
    if y.all() or (~y).all():
        return float("nan")
    r = rank(s) + 1
    return float((r[y].sum() - y.sum() * (y.sum() + 1) / 2) / (y.sum() * (~y).sum()))


def finetuned_router(data, task):
    """Fine-tuned 0.6B router (Sec. 5): out-of-fold AUC on LongBench, AUC within subsets, subset-prior baseline, AUC on QuALITY ('all' model)."""
    oof = {}
    for k in range(5):
        for x in loaders.read_jsonl(loaders.path(data, "routing", f"finetuned_router_{task}_fold{k}.jsonl")):
            oof[(x["ds"], x["i"])] = (x["p"], x["y"], k)
    keys = sorted(oof); p = np.array([oof[k][0] for k in keys]); y = np.array([oof[k][1] for k in keys]); fold = np.array([oof[k][2] for k in keys])
    ds = np.array([k[0] for k in keys])
    within = [auc(y[ds == d], p[ds == d]) for d in sorted(set(ds))]
    prior = np.zeros(len(keys))
    for k in range(5):
        tr, te = fold != k, fold == k
        for d in set(ds[te]):
            m = tr & (ds == d); prior[te & (ds == d)] = y[m].mean() if m.any() else y[tr].mean()
    Qa = [x for x in loaders.read_jsonl(loaders.path(data, "routing", f"finetuned_router_{task}_all.jsonl")) if x["ds"] == "quality"]
    return dict(auc=auc(y, p), within_mean=float(np.nanmean(within)), prior_auc=auc(y, prior), n=len(keys),
                quality_auc=auc([x["y"] for x in Qa], [x["p"] for x in Qa]))

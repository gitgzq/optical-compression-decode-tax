"""Functional form of decode inflation (Sec. 3.3, tab:form, fig:quintile) and per-question break-even (tab:breakeven).

Question level: x = mean text-mode decode over one set of samples, y = mean
image-mode decode over a disjoint set (avoids correlated sampling noise).
Four forms, all fitted by least squares on log y over 4/5 of the articles and
evaluated on the held-out fifth (folds = article index mod 5):
  add   y = x + a          (grid over a)
  mul   y = r * x
  aff   y = b * (x + s)     (grid over s; intercept reported as b*s)
  power log y = log k + beta * log x
"""
import collections

import numpy as np

from . import loaders

CFG = {  # name: (file, text arm, image arm, text samples A, image samples B, scorer)
    "k3": ("k3.jsonl", "text_t08", "img_base_t08", [1, 2], [3, 4, 5]),
    "qwen19": ("qwen.jsonl", "text", "img_fs19_fw1750", [0, 1], [2]),
    "qwen14": ("qwen.jsonl", "text", "img_base", [0, 1], [2]),
    "glm18": ("glm.jsonl", "text", "img_fs18", [0, 1], [2]),
    "glm16": ("glm.jsonl", "text", "img_fs16", [0, 1], [2]),
}


def load(fn, arms):
    R = collections.defaultdict(lambda: collections.defaultdict(dict))
    for x in loaders.read_jsonl(fn):
        if x["arm"] in arms:
            R[(x["art"], x["qi"])][x["arm"]][x.get("rep", x.get("tier"))] = (x["completion_tokens"], x["finish"] == "length")
    return R


def xy(data, name):
    fn, ta, ia, A, B = CFG[name]
    R = load(loaders.path(data, "quality", fn), [ta, ia])
    qs = [q for q in R if all(r in R[q][ta] for r in A + B) and all(r in R[q][ia] for r in A + B)]
    x = np.array([np.mean([R[q][ta][r][0] for r in A]) for q in qs], float)
    y = np.array([np.mean([R[q][ia][r][0] for r in B]) for q in qs], float)
    return R, qs, np.maximum(x, 1), np.maximum(y, 1), ta, ia, A, B


def _grid(mn):
    return np.concatenate([[0.0], -mn + np.exp(np.linspace(np.log(1e-2), np.log(1e5), 3000))])


def _fit_add(x, ly):
    S = _grid(x.min()); L = [np.sum((np.log(x + a) - ly) ** 2) for a in S]; return S[int(np.argmin(L))]


def _fit_aff(x, ly):
    S = _grid(x.min()); best = None
    for s in S:
        lb = np.mean(ly - np.log(x + s)); l = np.sum((lb + np.log(x + s) - ly) ** 2)
        if best is None or l < best[0]:
            best = (l, s, lb)
    return best[1], best[2]


def forms(data, name):
    R, qs, x, y, ta, ia, A, B = xy(data, name)
    lx, ly = np.log(x), np.log(y); folds = np.array([q[0] % 5 for q in qs])
    P = collections.defaultdict(lambda: np.zeros(len(qs))); aff = []
    for k in range(5):
        tr, te = folds != k, folds == k
        a = _fit_add(x[tr], ly[tr]); P["add"][te] = x[te] + a
        P["mul"][te] = x[te] * np.exp(np.mean(ly[tr] - lx[tr]))
        s, lb = _fit_aff(x[tr], ly[tr]); P["aff"][te] = np.exp(lb) * (x[te] + s); aff.append((np.exp(lb) * s, np.exp(lb)))
        bb, aa = np.polyfit(lx[tr], ly[tr], 1); P["power"][te] = np.exp(aa + bb * lx[te])
    out = {}
    for m in ("add", "mul", "aff", "power"):
        p = np.maximum(P[m], 1); e = np.abs(np.log(p) - ly)
        out[m] = float(np.median(e)); out[m + "_r2"] = float(1 - np.sum((np.log(p) - ly) ** 2) / np.sum((ly - ly.mean()) ** 2))
    out["aff_a"] = float(np.mean([a for a, _ in aff])); out["aff_b"] = float(np.mean([b for _, b in aff]))
    beta, rel = beta_rel(R, qs, lx, ly, ta, A)
    out["beta"], out["rel"], out["beta_corr"] = beta, rel, beta / rel
    return out


def beta_rel(R, qs, lx, ly, ta, A):
    beta = float(np.polyfit(lx, ly, 1)[0])
    r1 = np.corrcoef(np.log(np.maximum([R[q][ta][A[0]][0] for q in qs], 1)), np.log(np.maximum([R[q][ta][A[1]][0] for q in qs], 1)))[0, 1]
    rel = len(A) * r1 / (1 + (len(A) - 1) * r1)
    return beta, float(rel)


def beta_ci(data, name, B=1000, seed=0):
    """Article-resampling 95% interval of beta and of the noise-corrected beta."""
    R, qs, x, y, ta, ia, A, _ = xy(data, name)
    lx, ly = np.log(x), np.log(y); art = np.array([q[0] for q in qs]); ua = np.unique(art)
    idx = {a: np.where(art == a)[0] for a in ua}
    t1 = np.log(np.maximum([R[q][ta][A[0]][0] for q in qs], 1)); t2 = np.log(np.maximum([R[q][ta][A[1]][0] for q in qs], 1))
    rng = np.random.default_rng(seed); bs, bc = [], []
    for _ in range(B):
        ix = np.concatenate([idx[a] for a in rng.choice(ua, len(ua))])
        b = np.polyfit(lx[ix], ly[ix], 1)[0]; r1 = np.corrcoef(t1[ix], t2[ix])[0, 1]; rel = 2 * r1 / (1 + r1)
        bs.append(b); bc.append(b / rel)
    return tuple(np.percentile(bs, [2.5, 97.5])), tuple(np.percentile(bc, [2.5, 97.5]))


def lb_forms(d):
    """LongBench (greedy Kimi-K3, non-truncated pairs): leave-one-subset-out median |log error|, all forms fitted in log space."""
    dt, dv = np.maximum(d["dt"], 1), np.maximum(d["dv"], 1); keep = ~(d["trt"] | d["tri"]); ds = d["grp"]
    lx, ly = np.log(dt), np.log(dv); e = collections.defaultdict(list)
    for g in sorted(set(ds)):
        tr, te = keep & (ds != g), keep & (ds == g); x, y = dt[tr], ly[tr]
        S = _grid(x.min()); a = S[int(np.argmin([np.sum((np.log(x + s) - y) ** 2) for s in S]))]; e["add"] += list(np.abs(np.log(dt[te] + a) - ly[te]))
        e["mul"] += list(np.abs(lx[te] + np.mean(y - lx[tr]) - ly[te]))
        best = min(((np.sum((np.mean(y - np.log(x + s)) + np.log(x + s) - y) ** 2), s, np.mean(y - np.log(x + s))) for s in S))
        e["aff"] += list(np.abs(best[2] + np.log(dt[te] + best[1]) - ly[te]))
        b1, a1 = np.polyfit(lx[tr], y, 1); e["power"] += list(np.abs(a1 + b1 * lx[te] - ly[te]))
    beta = float(np.polyfit(lx[keep], ly[keep], 1)[0])
    return {k: float(np.median(v)) for k, v in e.items()} | {"beta": beta, "n": int(keep.sum())}


def quintiles_disjoint(data, fn, ta, ia, okf=None, ra=None, rb=None):
    """fig:quintile / tab:breakeven: bin questions by the mean text-mode decode over samples ra,
    measure decode ratio, bill (w=5) and accuracy change on the disjoint samples rb (default: first half / second half)."""
    R = collections.defaultdict(lambda: collections.defaultdict(dict))
    for x in loaders.read_jsonl(loaders.path(data, "quality", fn)):
        if x["arm"] in (ta, ia):
            ok = float((okf or (lambda z: z["correct"]))(x))
            R[(x["art"], x["qi"])][x.get("rep", x.get("tier"))][x["arm"]] = (x["prompt_tokens"], x["completion_tokens"], ok)
    byq = {q: {r: v for r, v in reps.items() if len(v) == 2} for q, reps in R.items()}
    reps = sorted({r for q in byq for r in byq[q]}); h = len(reps) // 2
    ra = list(ra) if ra is not None else reps[:h]; rb = list(rb) if rb is not None else reps[h:]
    qs = [q for q in byq if set(byq[q]) == set(reps)]
    diff = np.array([np.mean([byq[q][r][ta][1] for r in ra]) for q in qs])
    b = np.digitize(diff, np.percentile(diff, [20, 40, 60, 80]))
    M = {a: np.array([[byq[q][r][a] for r in rb] for q in qs], float) for a in (ta, ia)}
    rows = []
    for j in range(5):
        m = b == j; dt, di = M[ta][m, :, 1].mean(), M[ia][m, :, 1].mean()
        bt, bi = (M[ta][m, :, 0] + 5 * M[ta][m, :, 1]).sum(), (M[ia][m, :, 0] + 5 * M[ia][m, :, 1]).sum()
        rows.append(dict(dt=float(dt), ratio=float(di / dt), bill=float(bi / bt), dacc=float((M[ia][m, :, 2].mean() - M[ta][m, :, 2].mean()) * 100),
                         dt_median=float(np.median(M[ta][m, :, 1]))))
    return rows

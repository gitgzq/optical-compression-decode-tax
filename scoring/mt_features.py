"""Information-loss features of the Measure Transport router (Tang et al., arXiv 2605.06708).

C = lambda1 * W + lambda2 * L * (1 - TRR), averaged per dataset (as in the
published implementation). This script computes the per-dataset means of L and
TRR from the benchmark texts and writes derived/mt_features.json, which the
offline evaluation (analysis/routing.py) consumes. The texts are not needed
afterwards.

  W   answer-format tier: 0.10 for coarse classification (trec), 0.65 otherwise
  L   normalised entropy of BM25 scores (k1=1.5, b=0.75) between the question
      (with options for QuALITY) and 64-word segments of the context; 1 if no
      segment matches
  TRR 1 - |gzip(x)| / |x| in bytes

The dataset-level mean is taken over the evaluated rows (every sample of every
question), so it can differ slightly between models when the row sets differ
(e.g. DeepSeek misses 19 narrativeqa examples).

Usage:
  python scoring/mt_features.py --quality quality_validation.jsonl \
      [--longbench-dir LongBench/data] --data DATA_DIR --out derived/mt_features.json

Without --longbench-dir the LongBench entries are copied from
LONGBENCH_FALLBACK below (values computed with the same code on the LongBench
release used in the paper, rounded to 3 decimals).
"""
import argparse, collections, gzip, json, math, os, re, sys

import numpy as np

STOP = set("the a an of to in and or is are was were be been for on at by with from that this which what who whom whose when where why how does did do as it its".split())


def tok(s):
    return [w for w in re.findall(r"[a-z0-9]+", s.lower()) if w not in STOP]


def L_feat(ctx, q, seg=64, k1=1.5, b=0.75):
    w = tok(ctx); S = [w[i:i + seg] for i in range(0, max(len(w), 1), seg)]; n = len(S); qt = set(tok(q))
    if n < 2 or not qt:
        return 1.0
    df = collections.Counter(t for s in S for t in set(s)); avg = np.mean([len(s) for s in S]); sc = np.zeros(n)
    for j, s in enumerate(S):
        tf = collections.Counter(s)
        for t in qt:
            if tf[t]:
                idf = math.log(1 + (n - df[t] + 0.5) / (df[t] + 0.5))
                sc[j] += idf * tf[t] * (k1 + 1) / (tf[t] + k1 * (1 - b + b * len(s) / avg))
    if sc.sum() <= 0:
        return 1.0
    p = sc / sc.sum(); p = p[p > 0]
    return float(-(p * np.log(p)).sum() / math.log(n))


def TRR(ctx):
    raw = ctx.encode("utf-8"); return 1 - len(gzip.compress(raw)) / max(len(raw), 1)


W_OF = collections.defaultdict(lambda: 0.65, {"trec": 0.10})

# (model, dataset) -> (L, TRR); from the paper's run on the LongBench data of the Glyph repository
LONGBENCH_FALLBACK = {
    "k3": {"2wikimqa": (0.832, 0.585), "gov_report": (1.000, 0.697), "hotpotqa": (0.861, 0.618), "multi_news": (1.000, 0.607),
           "multifieldqa_en": (0.737, 0.635), "musique": (0.823, 0.619), "narrativeqa": (0.764, 0.618), "passage_count": (1.000, 0.794),
           "passage_retrieval_en": (0.813, 0.581), "qasper": (0.690, 0.649), "qmsum": (0.741, 0.714), "samsum": (0.967, 0.593),
           "trec": (0.745, 0.687), "triviaqa": (0.952, 0.574)},
}
LONGBENCH_FALLBACK["ds"] = dict(LONGBENCH_FALLBACK["k3"], narrativeqa=(0.762, 0.613))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quality", required=True)
    ap.add_argument("--longbench-dir", default=None)
    ap.add_argument("--data", default=None, help="unpacked data release (needed with --longbench-dir, for the evaluated row sets)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    rows = [json.loads(l) for l in open(a.quality)]; by = {}
    for r in rows:
        by.setdefault(r["article"], []).append(r)
    arts = sorted(by)
    Lq, Tq = [], []
    for ai, art in enumerate(arts):
        t = TRR(art)
        for r in by[art]:
            Lq.append(L_feat(art, r["question"] + " " + " ".join(r["options"]))); Tq.append(t)
    out = {"_doc": "per-dataset mean W, L, TRR of the Measure Transport rule; see scoring/mt_features.py",
           "quality": {"W": 0.65, "L": float(np.mean(Lq)), "TRR": float(np.mean(Tq))}, "longbench": {}}
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
    from analysis import loaders
    for m in ("k3", "ds"):
        out["longbench"][m] = {}
        if a.longbench_dir:
            d = loaders.longbench_test(a.data, m)
            C = {}
            feats = collections.defaultdict(list)
            for (ds, i) in d["key"]:
                if ds not in C:
                    C[ds] = [json.loads(l) for l in open(os.path.join(a.longbench_dir, f"{ds}.jsonl"))]
                it = C[ds][i]; feats[ds].append((L_feat(it["context"], it.get("input") or ""), TRR(it["context"])))
            for ds, v in feats.items():
                v = np.array(v); out["longbench"][m][ds] = {"W": W_OF[ds], "L": float(v[:, 0].mean()), "TRR": float(v[:, 1].mean())}
        else:
            for ds, (L, T) in LONGBENCH_FALLBACK[m].items():
                out["longbench"][m][ds] = {"W": W_OF[ds], "L": L, "TRR": T}
    json.dump(out, open(a.out, "w"), indent=1)
    print(json.dumps(out["quality"]))


if __name__ == "__main__":
    main()

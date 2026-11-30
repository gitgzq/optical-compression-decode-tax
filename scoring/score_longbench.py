#!/usr/bin/env python3
"""Score LongBench-style outputs with the official LongBench metrics (and RULER's substring match).

  python scoring/score_longbench.py --metrics-dir LongBench/scripts --data-dir LongBench/data \
      --ext-data-dir ext/data --inp out.jsonl --out scored.jsonl

Per example: the final answer (after removing any <think> block and special
tokens) is scored against every reference with the subset's official metric
(dataset2metric of the LongBench evaluation code, as packaged in the Glyph
repository) and the maximum is kept; trec / triviaqa / samsum use the first
line only, as in the official scorer. Full-size sets use the metric of the
LongBench subset of the same name; RULER qa uses string_match_part (a
reference occurring as a lower-cased substring scores 1).
Requires the LongBench metric dependencies (rouge, fuzzywuzzy, jieba).
"""
import argparse, json, os, re, sys


def ruler_part(p, a, **k):
    return float(a.lower() in " ".join(p.replace("\n", " ").split()).lower())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--metrics-dir", required=True, help="directory containing eval_longbench.py (dataset2metric)")
    ap.add_argument("--data-dir", required=True, help="LongBench data/<subset>.jsonl")
    ap.add_argument("--ext-data-dir", default=None, help="data/<set>.jsonl written by scoring/datasets.py ext")
    ap.add_argument("--inp", required=True); ap.add_argument("--out", required=True)
    a = ap.parse_args()
    sys.path.insert(0, a.metrics_dir)
    from eval_longbench import dataset2metric
    for k in ("qasper", "gov_report", "qmsum"):
        dataset2metric[f"{k}_full"] = dataset2metric[k]
    for k in ("8k", "32k", "64k", "128k"):
        dataset2metric[f"ruler_qa_{k}"] = ruler_part
    G = {}

    def gold(ds, i):
        if ds not in G:
            d = a.ext_data_dir if (ds.endswith("_full") or ds.startswith("ruler_")) else a.data_dir
            G[ds] = [json.loads(l) for l in open(os.path.join(d, f"{ds}.jsonl"))]
        return G[ds][i]
    n = 0
    with open(a.out, "w") as f:
        for l in open(a.inp):
            d = json.loads(l)
            if "error" in d:
                continue
            p = re.sub(r"(?s)<think>.*?</think>", "", d["pred"]); p = re.sub(r"<\|[^|]+\|>", "", p).strip("\n ")
            if d["ds"] in ("trec", "triviaqa", "samsum", "lsht"):
                p = p.lstrip("\n").split("\n")[0]
            g = gold(d["ds"], d["i"])
            d["score"] = max(dataset2metric[d["ds"]](p, x, all_classes=g["all_classes"]) for x in g["answers"])
            f.write(json.dumps(d, ensure_ascii=False) + "\n"); n += 1
    print(f"scored {n} -> {a.out}")


if __name__ == "__main__":
    main()

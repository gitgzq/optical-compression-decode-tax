"""End-to-end latency at concurrency 1 (Sec. 5.2, tab:latency).

TTFT = client-side preparation (layout/rendering) + time to the first streamed chunk.
TPOT = (total - TTFT) / (D - 1), per request; the table reports the median.
Fallback latency is assembled from the measured streams: the image request up to
its T-th token (T = (P_t - P_v)/w), then the full
text request; it excludes cancellation and dispatch overhead.
The gate is that of the final method (P_t > 4000, P_t > P_v and c_i >= 1.60); gate_t=None drops the c_i gate.
"""
import collections

import numpy as np

from . import loaders

LB = {"2wikimqa", "gov_report", "hotpotqa", "multi_news", "multifieldqa_en", "musique", "narrativeqa", "passage_count",
      "passage_retrieval_en", "qasper", "qmsum", "samsum", "trec", "triviaqa"}
RUNS = {"k3": ("k3_server.jsonl", 5), "ds": ("ds_server.jsonl", 4), "ds_png": ("ds_png.jsonl", 4)}


def group(ds):
    return "LongBench" if ds in LB else ("ext-full" if ds.endswith("_full") else ds)


def table(data, run, gate_t=1.60):
    fn, w = RUNS[run]; R = collections.defaultdict(dict)
    for x in loaders.read_jsonl(loaders.path(data, "latency", fn)):
        if "error" not in x and x.get("completion_tokens"):
            R[(x["ds"], x["i"])][x["arm"]] = x
    q = [k for k in R if len(R[k]) == 2]
    S = collections.defaultdict(lambda: collections.defaultdict(list)); sets = collections.defaultdict(lambda: collections.defaultdict(list))
    for k in q:
        t, v = R[k]["text"], R[k]["img"]; pre = v["prep_s"]
        Pt, Pv, Dt, Dv = t["prompt_tokens"], v["prompt_tokens"], t["completion_tokens"], v["completion_tokens"]
        rec = {"text": (t["ttft_s"], t["total_s"], Dt), "image": (pre + v["ttft_s"], pre + v["total_s"], Dv)}
        tp = {"text": (t["total_s"] - t["ttft_s"]) / max(Dt - 1, 1), "image": (v["total_s"] - v["ttft_s"]) / max(Dv - 1, 1)}
        if Pt > 4000 and Pt > Pv and (gate_t is None or Pt / Pv >= gate_t):
            T = (Pt - Pv) / w
            if Dv <= T:
                rec["fallback"] = rec["image"]; fb = 0
            else:
                ct = v["chunk_t"]; tT = ct[min(int(T * len(ct) / Dv), len(ct) - 1)]
                rec["fallback"] = (pre + v["ttft_s"], pre + tT + t["total_s"], int(T) + Dt); fb = 1
        else:
            rec["fallback"] = rec["text"]; fb = 0
        for g in ("ALL", group(k[0])):
            for p in ("text", "image", "fallback"):
                F, L, D = rec[p]; S[g][p + "F"].append(F); S[g][p + "L"].append(L); S[g][p + "D"].append(D)
            for p in ("text", "image"):
                if rec[p][2] >= 2:
                    S[g][p + "TP"].append(tp[p] * 1000)
            S[g]["fb"].append(fb)
        sets[k[0]]["text"].append(rec["text"][1]); sets[k[0]]["image"].append(rec["image"][1])
    A = S["ALL"]; Lt = np.mean(A["textL"]); out = {"pairs": len(q)}
    for p in ("text", "image", "fallback"):
        out[p] = dict(ttft_mean=float(np.mean(A[p + "F"])), ttft_med=float(np.median(A[p + "F"])), D=float(np.mean(A[p + "D"])),
                      lat_mean=float(np.mean(A[p + "L"])), lat_p90=float(np.percentile(A[p + "L"], 90)), x_text=float(np.mean(A[p + "L"]) / Lt))
        if p + "TP" in A:
            out[p]["tpot_med"] = float(np.median(A[p + "TP"]))
    out["img_ttft_faster_share"] = float(np.mean(np.array(A["imageF"]) < np.array(A["textF"])))
    out["groups"] = {g: dict(ttft_text=float(np.mean(S[g]["textF"])), ttft_img=float(np.mean(S[g]["imageF"]))) for g in S if g != "ALL"}
    out["sets_slower"] = int(sum(np.mean(v["image"]) > np.mean(v["text"]) for v in sets.values())); out["n_sets"] = len(sets)
    return out

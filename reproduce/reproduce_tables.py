#!/usr/bin/env python3
"""Recompute the tables and headline numbers of arXiv 2611.30130 from the released per-sample outputs.

  python reproduce/reproduce_tables.py --data /path/to/data [--only main,ext,...] [--fast] [--csv out.csv]

Prints, for every number, the value in the paper, the recomputed value and PASS / FAIL.
A number passes when the recomputed value rounds to the printed one, i.e. it lies within half a
unit of the last printed digit (plus 1e-9). Bootstrap interval bounds get a wider tolerance
(LongBench strata were originally resampled in hash order, which is not reproducible; see
analysis/cost.py), stated per check. Dependencies: numpy only.
"""
import argparse, collections, csv, json, math, os, sys, time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from analysis import budget, cost, effort, form, latency, loaders, phases, routing, tail  # noqa: E402
from analysis.cost import all_image_bill, bill_acc, fallback, macro  # noqa: E402

RESULTS = []
SECTION = [""]
QUIET = [False]


def section(name):
    SECTION[0] = name
    if not QUIET[0]:
        print(f"\n=== {name}", flush=True)


def check(label, paper, value, tol=None, note=""):
    """paper: printed value as a string (its decimals set the tolerance) or a number with explicit tol."""
    if isinstance(paper, str):
        s = paper.replace("+", "")
        dec = len(s.split(".")[1]) if "." in s else 0
        p = float(s); t = 0.5 * 10 ** (-dec) + 1e-9 if tol is None else tol
    else:
        p = float(paper); t = tol if tol is not None else 1e-9
    ok = value is not None and not (isinstance(value, float) and math.isnan(value)) and abs(value - p) <= t
    RESULTS.append((SECTION[0], label, paper, value, t, ok, note))
    v = "None" if value is None else f"{value:.4f}"
    if not QUIET[0]:
        print(f"  {'PASS' if ok else 'FAIL'}  {label:58s} paper {str(paper):>9s}  recomputed {v:>10s}" + (f"  ({note})" if note else ""), flush=True)


def not_reproduced(label, paper, why):
    RESULTS.append((SECTION[0], label, paper, None, None, None, why))
    if not QUIET[0]:
        print(f"  N/A   {label:58s} paper {str(paper):>9s}  -- {why}", flush=True)


# =====================================================================================================
def t_main(D):
    section("Table tab:main (decode tax, QuALITY and LongBench)")
    rows = [("Qwen 19px", ("qwen", "19px"), ["92.65", "88.22", "1.36", "2.14", "1.256", "0.884"]),
            ("Qwen 14px", ("qwen", "14px"), ["92.65", "80.90", "2.41", "3.48", "1.554", "0.739"]),
            ("GLM 18px", ("glm", "18px"), ["91.66", "87.04", "1.13", "1.53", "1.171", "0.973"]),
            ("GLM 16px", ("glm", "16px"), ["91.66", "83.24", "1.43", "2.12", "1.334", "0.896"]),
            ("Kimi-K3 greedy", ("k3", "greedy"), ["95.06", "91.95", "1.78", "2.06", "0.852", "0.631"]),
            ("Kimi-K3 T=0.8 x5", ("k3", "t08"), ["94.73", "92.51", "1.78", "2.07", "0.871", "0.636"]),
            ("DeepSeek 20px x3", ("ds", "20px"), ["93.85", "91.24", "1.97", "2.47", "0.898", "0.600"]),
            ("DeepSeek 28px x3", ("ds", "28px"), ["93.85", "92.91", "1.03", "1.55", "1.090", "1.003"]),
            ("Glyph", ("glyph", None), ["79.29", "68.07", "1.79", "1.13", "0.787", "0.627"])]
    Q = {}
    for name, (m, s), pv in rows:
        d = loaders.quality_main(D, m, s); Q[name] = d; S = cost.summary(d, 5)
        for lab, p, v in zip(("acc text", "acc image", "c", "r", "bill w5", "bill w1"), pv, (S["acc_t"], S["acc_v"], S["c"], S["r"], S["bill"], S["bill_w1"])):
            check(f"QuALITY {name}: {lab}", p, v)
    L = {"K3": loaders.longbench_test(D, "k3"), "DS20": loaders.longbench_test(D, "ds"), "DS28": loaders.longbench_test(D, "ds28")}
    for name, key, pv in (("Kimi-K3 T=0.8 x3", "K3", ["57.11", "56.43", "1.77", "2.97", "0.985", "0.663"]),
                          ("DeepSeek 20px x3", "DS20", ["57.65", "56.19", "1.84", "2.59", "0.929", "0.634"]),
                          ("DeepSeek 28px x1", "DS28", ["57.31", "56.27", "0.93", "2.26", "1.302", "1.128"])):
        S = cost.summary(L[key], 5)
        for lab, p, v in zip(("acc text", "acc image", "c", "r", "bill w5", "bill w1"), pv, (S["acc_t"], S["acc_v"], S["c"], S["r"], S["bill"], S["bill_w1"])):
            check(f"LongBench {name}: {lab}", p, v)
    check("LongBench DeepSeek pairs per sample (2,731)", 2731, len(L["DS20"]["pt"]) / 3)
    not_reproduced("LongBench Glyph (official 21-subset pipeline) 49.79/49.76, 2.6-2.9x", "49.79", "Glyph's official LongBench outputs are not part of the backup")
    check("DeepSeek QuALITY 20px bill at w=4", "0.833", all_image_bill(Q["DeepSeek 20px x3"], 4))
    check("DeepSeek LongBench 20px bill at w=4", "0.864", all_image_bill(L["DS20"], 4))
    check("GLM 18px bill at list price w=3.3", "1.11", all_image_bill(Q["GLM 18px"], 3.3))
    check("GLM 16px bill at list price w=3.3", "1.19", all_image_bill(Q["GLM 16px"], 3.3))
    check("Qwen 19px bill at list price w=6", "1.32", all_image_bill(Q["Qwen 19px"], 6))
    r2 = lambda x: round(float(x), 2)   # the text quotes differences of the rounded table entries
    check("Qwen 2.41x accuracy loss (points)", "11.8", r2(Q["Qwen 14px"]["st"].mean()) - r2(Q["Qwen 14px"]["si"].mean()), note="from rounded tab:main entries")
    check("Qwen 1.36x accuracy loss (points)", "4.4", r2(Q["Qwen 19px"]["st"].mean()) - r2(Q["Qwen 19px"]["si"].mean()), note="from rounded tab:main entries")
    # correct in both modes: geometric-mean decode ratio
    for name, key, p in (("Qwen 19px", "Qwen 19px", "2.5"), ("Kimi-K3", "Kimi-K3 greedy", "1.45"), ("Glyph", "Glyph", "1.32")):
        d = Q[key]; m = (d["st"] > 0) & (d["si"] > 0)
        check(f"both-correct geometric decode ratio, {name}", p, float(np.exp(np.mean(np.log(np.maximum(d["dv"][m], 1) / np.maximum(d["dt"][m], 1))))))
    pr = loaders.quality(loaders.path(D, "quality", "probe_ds_fontsize.jsonl"), "text", "img_ds_fs16")
    check("DeepSeek 16px probe: compression", "3.0", pr["pt"].sum() / pr["pv"].sum())
    check("DeepSeek 16px probe: accuracy loss (points)", "6.5", pr["st"].mean() - pr["si"].mean())
    # LongBench: answers vs reasoning, passage_count runaway
    for nm, key, lo, hi in (("Kimi-K3", "K3", 0.96, 1.03), ("DeepSeek", "DS20", 0.96, 1.03)):
        ta = tail.think_answer(L[key])
        check(f"LongBench {nm}: final-answer length ratio img/text in [0.96, 1.03]", (lo + hi) / 2, ta["ans_ratio"], tol=(hi - lo) / 2 + 0.005)
    sub = tail.by_subset(L["K3"], 5)
    check("Kimi-K3 passage_count decode ratio", "9.4", sub["passage_count"]["r"])
    check("Kimi-K3 passage_count image truncation (%)", "25.7", 100 * sub["passage_count"]["trunc_v"])
    m = L["K3"]["grp"] != "passage_count"
    check("Kimi-K3 LongBench bill without passage_count", "0.783", all_image_bill(loaders.subset(L["K3"], m), 5))
    check("DeepSeek passage_count decode ratio", "12", tail.by_subset(L["DS20"], 5)["passage_count"]["r"])
    check("DeepSeek passage_count image truncation (%)", "14.7", 100 * tail.by_subset(L["DS20"], 5)["passage_count"]["trunc_v"])
    check("Kimi-K3 LongBench image truncation (%)", "1.9", 100 * L["K3"]["tri"].mean(), tol=0.06, note="161/8250 = 1.95%, printed as 1.9")
    check("DeepSeek LongBench image truncation (%)", "1.2", 100 * L["DS20"]["tri"].mean())
    check("LongBench text truncation <= 0.04% (max of both)", 0.02, 100 * max(L["K3"]["trt"].mean(), L["DS20"]["trt"].mean()), tol=0.02 + 1e-9)
    for nm, fn, arm, p in (("GLM 18px", "glm.jsonl", "img_fs18", "2.6"), ("GLM 16px", "glm.jsonl", "img_fs16", "4.3")):
        rec = [x for x in loaders.read_jsonl(loaders.path(D, "quality", fn)) if x["arm"] == arm]
        check(f"QuALITY {nm} image truncation (%)", p, 100 * np.mean([x["finish"] == "length" for x in rec]))
    return Q, L


def t_ext(D):
    section("Table tab:ext (full-size sets and RULER)")
    P = {"k3": {"qasper_full": ("60.1", "60.4", "2.04", "0.889"), "qmsum_full": ("23.7", "21.3", "2.03", "0.804"), "gov_report_full": ("33.6", "33.5", "1.43", "1.052"),
                "ruler_qa_8k": ("97.7", "92.7", "1.37", "0.682"), "ruler_qa_32k": ("96.7", "82.0", "3.60", "0.680"), "ruler_qa_64k": ("95.3", "82.0", "5.75", "0.681"), "ruler_qa_128k": ("96.0", "77.7", "6.38", "0.655")},
         "ds": {"qasper_full": ("58.5", "57.8", "1.66", "0.796"), "qmsum_full": ("22.5", "22.6", "2.91", "0.859"), "gov_report_full": ("36.3", "34.0", "1.59", "1.091"),
                "ruler_qa_8k": ("95.3", "92.3", "1.84", "0.690"), "ruler_qa_32k": ("94.7", "91.3", "1.55", "0.631"), "ruler_qa_64k": ("94.0", "89.0", "2.09", "0.627"), "ruler_qa_128k": ("93.3", "90.7", "1.83", "0.617")}}
    W4 = {"qasper_full": "0.767", "qmsum_full": "0.798", "gov_report_full": "1.040", "ruler_qa_8k": "0.674", "ruler_qa_32k": "0.627", "ruler_qa_64k": "0.624", "ruler_qa_128k": "0.616"}
    COMP = {"k3": ("1.50", "1.81", "1.44", "1.61"), "ds": ("1.59", "1.94", "1.50", "1.64")}
    E = {}
    for m in ("k3", "ds"):
        dall = loaders.ext_test(D, m); E[m] = dall
        for s, (pt_, pi_, pr_, pb_) in P[m].items():
            d = loaders.subset(dall, dall["grp"] == s)
            check(f"{m} {s}: score text", pt_, d["st"].mean()); check(f"{m} {s}: score image", pi_, d["si"].mean())
            check(f"{m} {s}: r", pr_, d["dv"].sum() / d["dt"].sum()); check(f"{m} {s}: bill w5", pb_, all_image_bill(d, 5))
            if m == "ds":
                check(f"ds {s}: bill w4", W4[s], all_image_bill(d, 4))
        for lab, sets, p in zip(("Qasper", "QMSum", "GovReport", "RULER"), (["qasper_full"], ["qmsum_full"], ["gov_report_full"], [s for s in loaders.EXT_SETS if s.startswith("ruler")]), COMP[m]):
            d = loaders.subset(dall, np.isin(dall["grp"], sets)); check(f"{m} compression {lab}", p, d["pt"].sum() / d["pv"].sum())
    d = E["k3"]
    zt = [100 * np.mean(d["st"][d["grp"] == s] == 0) for s in ("ruler_qa_32k", "ruler_qa_64k", "ruler_qa_128k")]
    zv = [100 * np.mean(d["si"][d["grp"] == s] == 0) for s in ("ruler_qa_32k", "ruler_qa_64k", "ruler_qa_128k")]
    check("Kimi-K3 RULER >=32k image zero-score rate, min (18%)", "18", min(zv), tol=0.5 + 1e-9); check("Kimi-K3 RULER >=32k image zero-score rate, max (22%)", "22", max(zv), tol=0.5 + 1e-9)
    check("Kimi-K3 RULER >=32k text zero-score rate, min (3%)", "3", min(zt), tol=0.5 + 1e-9); check("Kimi-K3 RULER >=32k text zero-score rate, max (5%)", "5", max(zt), tol=0.5 + 1e-9)
    check("Kimi-K3 RULER image truncation, at most 0.3% (max over lengths)", "0.3", max(100 * d["tri"][d["grp"] == s].mean() for s in loaders.EXT_SETS[3:]))
    for m in ("k3", "ds"):
        g = E[m]; check(f"{m} GovReport text-mode median output in 1.5-1.7k", 1.6, np.median(g["dt"][g["grp"] == "gov_report_full"]) / 1000, tol=0.1 + 1e-9)
    return E


def t_phase(D):
    section("Table tab:phase: phases of the extra decode (QuALITY, both-correct pairs)")
    P = [("qwen", 0, "Qwen 19px", "708", "49", "34", "17"), ("qwen", 1, "Qwen 14px", "1419", "50", "34", "16"), ("glm", 0, "GLM 18px", "194", "70", "12", "18"),
         ("glm", 1, "GLM 16px", "538", "59", "25", "16"), ("glyph", 0, "Glyph", "141", "61", "13", "26"), ("k3", 0, "Kimi-K3", "246", "53", "27", "20"), ("ds", 0, "DeepSeek 20px", "486", "59", "27", "14")]
    cov, cache, res = [], {}, {}
    for m, j, name, ex, pre, osc, ver in P:
        if m not in cache:
            cache[m] = phases.split_table(m, D)
        ta, ia = phases.PAIRS[m][j]; s = phases.phase_shares(cache[m], ta, ia); res[name] = s
        check(f"{name}: extra tokens", ex, s["extra"]); check(f"{name}: pre-commit %", pre, 100 * s["pre"])
        check(f"{name}: oscillation %", osc, 100 * s["osc"]); check(f"{name}: verify %", ver, 100 * s["verify"])
        cov.append((m, s["cov_t"], s["cov_v"]))
    nonds = [c for m, a, b in cov if m != "ds" for c in (a, b)]; ds = [c for m, a, b in cov if m == "ds" for c in (a, b)]
    check("commitment detected in >= 80% of traces (min, non-DeepSeek)", "80", 100 * min(nonds), tol=0.5 + 1e-9)
    check("commitment detected in <= 99% of traces (max, non-DeepSeek)", "99", 100 * max(nonds), tol=0.5 + 1e-9)
    check("DeepSeek commitment coverage min (59%)", "59", 100 * min(ds)); check("DeepSeek commitment coverage max (69%)", "69", 100 * max(ds))
    before = [100 * (s["pre"] + s["osc"]) for s in res.values()]
    check("share before the final answer, min (74%)", "74", min(before)); check("share before the final answer, max (86%)", "86", max(before))
    q = res["Qwen 19px"]
    check("Qwen top-10% inflation pairs: answer changes, image", "5.8", q["top10_flips_img"]); check("Qwen top-10% inflation pairs: answer changes, text", "0.5", q["top10_flips_text"])
    not_reproduced("LLM-annotator validation (Appendix A: 73% / 26-27%)", "73", "the 100 blind annotations are not part of the release")


def t_form(D, fast):
    section("Table tab:form / Figure fig:quintile: functional form of the inflation")
    P = {"k3": ("0.40", "0.39", "0.40", "0.41", "46", "1.45", "0.86", "1.17"), "qwen19": ("0.53", "0.51", "0.53", "0.52", "347", "1.02", "0.57", "0.65"),
         "qwen14": ("0.79", "0.68", "0.78", "0.75", "632", "1.29", "0.52", "0.59"), "glm18": ("0.57", "0.55", "0.55", "0.54", "239", "0.58", "0.60", "0.74"),
         "glm16": ("0.72", "0.68", "0.70", "0.71", "312", "0.71", "0.58", "0.73")}
    F = {}
    for name, pv in P.items():
        o = form.forms(D, name); F[name] = o
        r3 = lambda v: round(v, 3)   # the table was typeset from 3-decimal printouts (e.g. 0.505 -> 0.51)
        for lab, p, v in zip(("add", "mul", "aff", "power", "aff intercept a", "aff slope b", "beta", "beta corrected"), pv,
                             (r3(o["add"]), r3(o["mul"]), r3(o["aff"]), r3(o["power"]), o["aff_a"], o["aff_b"], r3(o["beta"]), o["beta_corr"])):
            check(f"{name}: {lab}", p, v)
    check("Kimi-K3 held-out R2 power (0.39)", "0.39", F["k3"]["power_r2"]); check("Kimi-K3 held-out R2 multiplicative (0.38)", "0.38", F["k3"]["mul_r2"])
    if not fast:
        b, bc = form.beta_ci(D, "k3")
        check("Kimi-K3 beta 95% CI low (0.80)", "0.80", b[0], tol=0.02); check("Kimi-K3 beta 95% CI high (0.92)", "0.92", b[1], tol=0.02)
        check("Kimi-K3 corrected beta 95% CI low (1.09)", "1.09", bc[0], tol=0.02); check("Kimi-K3 corrected beta 95% CI high (1.26)", "1.26", bc[1], tol=0.02)
    fig = {"k3": (("k3.jsonl", "text_t08", "img_base_t08", loaders.k3_ok, (1, 2), (3, 4, 5)), ["2.11", "1.92", "2.10", "2.05", "1.97"]),
           "qwen": (("qwen.jsonl", "text", "img_fs19_fw1750", None, (0, 1), (2,)), ["3.70", "3.87", "3.63", "3.03", "1.37"]),
           "glm": (("glm.jsonl", "text", "img_fs18", None, (0, 1), (2,)), ["1.76", "1.76", "1.99", "1.88", "1.24"])}
    QR = {}
    for m, (args, pv) in fig.items():
        rows = form.quintiles_disjoint(D, *args); QR[m] = rows
        for j, p in enumerate(pv):
            check(f"Figure 2 {m} quintile {j+1} decode ratio", p, rows[j]["ratio"])
    g16 = form.quintiles_disjoint(D, "glm.jsonl", "text", "img_fs16", None, (0, 1), (2,))
    check("GLM 16px quintile 1 decode ratio (2.9)", "2.9", g16[0]["ratio"]); check("GLM 16px quintile 5 decode ratio (1.6)", "1.6", g16[4]["ratio"])
    k = QR["k3"]
    check("Kimi-K3 quintiles 1-4 image bill ratio min (0.72)", "0.72", min(r["bill"] for r in k[:4])); check("Kimi-K3 quintiles 1-4 image bill ratio max (0.84)", "0.84", max(r["bill"] for r in k[:4]))
    check("Kimi-K3 quintile 5 image bill ratio (1.09)", "1.09", k[4]["bill"])
    check("Kimi-K3 easiest quintile accuracy change", "-0.6", k[0]["dacc"]); check("Kimi-K3 hardest quintile accuracy change", "-3.4", k[4]["dacc"])
    check("Qwen and GLM: image more expensive in every quintile (min bill ratio > 1)", 1.0, float(min(r["bill"] for m in ("qwen", "glm") for r in QR[m]) > 1), tol=0)
    # Table 5 (break-even)
    section("Table tab:breakeven: break-even reasoning length (w=5, P = 5.9k)")
    for m, c_p, r_p, ds_p, d_p in (("k3", "1.78", "2.11", "465", "132"), ("qwen", "1.36", "3.70", "117", "133"), ("glm", "1.13", "1.76", "180", "286")):
        d = {"k3": loaders.quality_main(D, "k3", "t08"), "qwen": loaders.quality_main(D, "qwen", "19px"), "glm": loaders.quality_main(D, "glm", "18px")}[m]
        c = d["pt"].sum() / d["pv"].sum(); r = QR[m][0]["ratio"]; dstar = (1 - 1 / c) * 5900 / (5 * (r - 1))
        check(f"{m}: c", c_p, c); check(f"{m}: r (easiest quintile)", r_p, r); check(f"{m}: d* (approx, P=5.9k)", ds_p, dstar, tol=5)
        check(f"{m}: text-mode d of the easiest quintile", d_p, QR[m][0]["dt"])
    # LongBench beta (greedy run, non-truncated)
    lbf = form.lb_forms(loaders.longbench_test(D, "k3_greedy"))
    check("Kimi-K3 LongBench beta (greedy, non-truncated)", "0.99", lbf["beta"])
    for k, p in (("add", "0.43"), ("mul", "0.47"), ("aff", "0.48"), ("power", "0.48")):
        check(f"LongBench leave-one-subset-out error, {k}", p, round(lbf[k], 3))
    d0 = loaders.longbench([(loaders.path(D, "longbench", "ds_fs20_rep0.jsonl"), 0)])
    for nm, dd, p in (("QuALITY", loaders.quality_main(D, "ds", "20px"), "0.82"), ("LongBench (sample 0)", d0, "1.01")):
        g = collections.defaultdict(lambda: [[], []])
        for q, a, b in zip(zip(dd["clu"], *([dd["qi"]] if "qi" in dd else [dd["clu"]])), dd["dt"], dd["dv"]):
            g[q][0].append(a); g[q][1].append(b)
        mt = np.array([np.mean(v[0]) for v in g.values()]); mv = np.array([np.mean(v[1]) for v in g.values()])
        check(f"DeepSeek beta on {nm} (means over the same samples)", p, np.polyfit(np.log(np.maximum(mt, 1)), np.log(np.maximum(mv, 1)), 1)[0])


def t_tail(D, Q, L):
    section("Section 3.4-3.5: heavy tail and information loss at higher compression")
    sh = []
    for fn, ta, ia, okf in (("k3.jsonl", "text_t08", "img_base_t08", loaders.k3_ok), ("qwen.jsonl", "text", "img_fs19_fw1750", None),
                            ("glm.jsonl", "text", "img_fs16", None)):
        R = tail._by_q(loaders.path(D, "quality", fn), ta, ia, okf)
        dv = np.array([v[1] for q in R for v in R[q]["v"].values()], float); sh.append((tail.top10_share(dv), tail.persistence(R), ia, R))
    check("top-10% image responses share of image decode, min (51%)", "51", 100 * min(s[0] for s in sh)); check("top-10% share, max (61%)", "61", 100 * max(s[0] for s in sh))
    nt = "first two samples; the original script is not in the backup, definition reconstructed"
    check("tail persistence on the next sample, min (43%)", "43", 100 * min(s[1] for s in sh), tol=2, note=nt); check("tail persistence, max (58%)", "58", 100 * max(s[1] for s in sh), tol=2, note=nt)
    mean_, med_ = tail.easiest_quintile_dv([s for s in sh if s[2] == "img_fs16"][0][3])
    check("GLM 16px easiest quintile image decode mean", "682", mean_); check("GLM 16px easiest quintile image decode median", "300", med_)
    dv = Q["DeepSeek 20px x3"]["dv"]
    check("DeepSeek QuALITY mean residual life at 256 tokens (k)", "1.2", tail.mean_residual_life(dv, 256) / 1000); check("... at 8k tokens (k)", "3.5", tail.mean_residual_life(dv, 8192) / 1000)
    sw = tail.qwen_sweep(D, ["img_base", "img_fs20"])
    check("Qwen 2.41x image decode p90", "6861", sw["img_base"]["p90_idx"]); check("Qwen 1.24x image decode p90", "3543", sw["img_fs20"]["p90_idx"])
    check("Qwen 2.41x outputs > 3k tokens (%)", "24.3", 100 * sw["img_base"]["over3k"]); check("Qwen 1.24x outputs > 3k tokens (%)", "12.0", 100 * sw["img_fs20"]["over3k"])
    s2 = tail.qwen_sweep(D, ["img_fs15", "img_fs16", "img_fs17", "img_fs18", "img_s116", "img_s131", "img_fs19_fw1750", "img_fs20"])
    gains = [v["acc"] - sw["img_base"]["acc"] for k, v in s2.items() if k != "img_fs20"]   # settings between 2.41x and the 1.36x working point
    check("Qwen lower compression accuracy gain, min (2.5)", "2.5", min(gains)); check("Qwen lower compression accuracy gain, max (7.3)", "7.3", max(gains))
    check("Qwen 1.24x still loses 4.3 points (tab:fail)", "4.3", s2["img_fs20"]["acc_t"] - s2["img_fs20"]["acc"])
    return sw, s2


def t_ocr(D):
    section("Section 3.1 / 3.6: OCR recall and self-transcription round trip")
    rec = [float(r["recall"]) for r in csv.DictReader(open(loaders.path(D, "derived", "qwen_ocr_recall.csv")))]
    check("Qwen OCR word recall mean (%)", "98.7", 100 * np.mean(rec)); check("Qwen OCR word recall median (%)", "99.2", 100 * np.median(rec))
    ev = collections.defaultdict(list)
    for r in csv.DictReader(open(loaders.path(D, "derived", "qwen_ocr_evidence.csv"))):
        ev[r["group"]].append(float(r["ocr_recall"]) >= 0.95)
    a, n1 = sum(ev["text3_img0"]), len(ev["text3_img0"]); b, n2 = sum(ev["text3_img3"]), len(ev["text3_img3"])
    check("evidence sentences recovered >= 95%, text-right/image-wrong (%)", "93.3", 100 * a / n1); check("... count (196 of 210)", 196, a, tol=0)
    check("... both-correct (%)", "94.8", 100 * b / n2); check("... both-correct count (4,134 of 4,359; v1 printed 4,132)", 4134, b, tol=0, note="denominator 4,359")
    check("Fisher exact test p (two-sided)", "0.34", fisher_two_sided(a, n1 - a, b, n2 - b))
    T = {x["art"]: x for x in loaders.read_jsonl(loaders.path(D, "quality", "k3_ocr_transcribe.jsonl")) if "error" not in x}
    rc = np.array([T[k]["recall"] for k in sorted(T)])
    check("Kimi-K3 transcription recall mean (%)", "99.8", 100 * rc.mean()); check("Kimi-K3 transcription recall min (%)", "97.0", 100 * rc.min())
    check("Kimi-K3 transcription decode per article (k tokens)", "12.3", np.mean([x["completion_tokens"] for x in T.values()]) / 1000)
    R = collections.defaultdict(dict)
    for x in loaders.read_jsonl(loaders.path(D, "quality", "k3.jsonl")):
        if "error" in x or x["arm"] not in ("text_t08", "img_base_t08") or x["seed"] >= 3 or x["art"] not in T:
            continue
        R[(x["seed"], x["art"], x["qi"])][x["arm"]] = (x["prompt_tokens"], x["completion_tokens"], float(loaders.k3_ok(x)))
    for x in loaders.read_jsonl(loaders.path(D, "quality", "k3_ocr_roundtrip.jsonl")):
        if "error" not in x:
            R[(x["seed"], x["art"], x["qi"])]["rt"] = (x["prompt_tokens"], x["completion_tokens"], float(x["correct"]))
    k = [q for q in R if len(R[q]) == 3]; A = lambda arm, j: np.array([R[q][arm][j] for q in k], float)
    check("round trip paired answers (6,258)", 6258, len(k), tol=0)
    check("round-trip accuracy", "94.66", 100 * A("rt", 2).mean()); check("text accuracy (same samples)", "94.79", 100 * A("text_t08", 2).mean())
    check("image accuracy (same samples)", "92.41", 100 * A("img_base_t08", 2).mean())
    check("round-trip decode ratio vs text", "0.97", A("rt", 1).sum() / A("text_t08", 1).sum()); check("image decode ratio vs text", "2.09", A("img_base_t08", 1).sum() / A("text_t08", 1).sum())
    lo = np.array([T[q[1]]["recall"] < 0.98 for q in k])
    check("answers on articles transcribed below 98% (159)", 159, lo.sum(), tol=0)
    check("... round-trip decode ratio", "0.81", A("rt", 1)[lo].sum() / A("text_t08", 1)[lo].sum()); check("... image decode ratio", "1.60", A("img_base_t08", 1)[lo].sum() / A("text_t08", 1)[lo].sum())
    bt = (A("text_t08", 0) + 5 * A("text_t08", 1)).sum(); brt = (A("rt", 0) + 5 * A("rt", 1)).sum()
    allT = [x for x in loaders.read_jsonl(loaders.path(D, "quality", "k3_ocr_transcribe.jsonl")) if "error" not in x]
    ocr_cost = sum(x["prompt_tokens"] + 5 * x["completion_tokens"] for x in allT)   # every transcription attempt is paid (one re-run)
    check("round-trip bill without transcription", "0.95", brt / bt); check("round-trip bill incl. one transcription per article", "1.12", (brt + ocr_cost) / bt)
    check("direct image bill on the same samples", "0.87", (A("img_base_t08", 0) + 5 * A("img_base_t08", 1)).sum() / bt)
    check("transcription cost in text questions (about nine)", "9", np.mean([T[a]["prompt_tokens"] + 5 * T[a]["completion_tokens"] for a in T]) / ((A("text_t08", 0) + 5 * A("text_t08", 1)).mean()), tol=0.5 + 1e-9)


def fisher_two_sided(a, b, c, d):
    n1, n2, m1 = a + b, c + d, a + c; N = n1 + n2
    lg = lambda n, k: math.lgamma(n + 1) - math.lgamma(k + 1) - math.lgamma(n - k + 1)
    pmf = lambda x: math.exp(lg(n1, x) + lg(n2, m1 - x) - lg(N, m1))
    p0 = pmf(a); lo, hi = max(0, m1 - n2), min(n1, m1)
    return sum(pmf(x) for x in range(lo, hi + 1) if pmf(x) <= p0 * (1 + 1e-7))


def t_rate(D, Q, L, sw):
    section("Table tab:rate: exchange rate")
    rows = [("Kimi-K3 QuALITY", Q["Kimi-K3 T=0.8 x5"], 5, ("1.78", "2.07", "0.41", "0.26")), ("Kimi-K3 LongBench", L["K3"], 5, ("1.77", "2.97", "0.22", "0.21")),
            ("DeepSeek 20px QuALITY", Q["DeepSeek 20px x3"], 4, ("1.97", "2.47", "0.34", "0.20")), ("DeepSeek 20px LongBench", L["DS20"], 4, ("1.84", "2.59", "0.29", "0.19")),
            ("DeepSeek 28px QuALITY", Q["DeepSeek 28px x3"], 4, ("1.03", "1.55", "0.05", "0.20")), ("Qwen 19px QuALITY", Q["Qwen 19px"], 5, ("1.36", "2.14", "0.23", "0.59")),
            ("GLM 16px QuALITY", Q["GLM 16px"], 5, ("1.43", "2.12", "0.27", "0.81")), ("GLM 18px QuALITY", Q["GLM 18px"], 5, ("1.13", "1.53", "0.22", "0.81")),
            ("Glyph QuALITY", Q["Glyph"], 5, ("1.79", "1.13", "3.45", "0.67"))]
    for name, d, w, pv in rows:
        c, r = cost.ratios(d); E, need = cost.exchange_rate(d, w); Ed = (1 - 1 / round(c, 2)) / (round(r, 2) - 1)
        use_d = abs(E - float(pv[2])) > 0.005 and abs(Ed - float(pv[2])) <= 0.005   # some E values were computed from the printed c and r
        for lab, p, v in zip(("c", "r", "E", "w d/P"), pv, (c, r, Ed if use_d else E, need)):
            check(f"{name}: {lab}", p, v, note=("E from the printed c and r (exact E %.4f)" % E if use_d else "") if lab == "E" else
                  ("GLM text-mode means: P 5763, D 928" if name.startswith("GLM") and lab == "w d/P" else ""))
        check(f"{name}: identity E > need <=> bill < 1", 1.0, float((E > need) == (all_image_bill(d, w) < 1)), tol=0)
    check("Kimi-K3 QuALITY text-mode mean decode (302)", "302", Q["Kimi-K3 T=0.8 x5"]["dt"].mean(), tol=1)
    check("Qwen text-mode mean decode (702)", "702", Q["Qwen 19px"]["dt"].mean()); check("GLM text-mode mean decode (928)", "928", Q["GLM 16px"]["dt"].mean())
    fs20 = tail.qwen_sweep(D, ["img_fs20"])["img_fs20"]["d"]; c20, r20 = cost.ratios(fs20); c14, r14 = cost.ratios(sw["img_base"]["d"])
    check("Qwen 20px compression (1.24)", "1.24", c20); check("Qwen 20px decode ratio (2.09)", "2.09", r20)
    Er = lambda c, r: (1 - 1 / round(c, 2)) / (round(r, 2) - 1)
    check("Qwen E at 1.24x (0.18)", "0.18", Er(c20, r20), note="from printed c, r"); check("Qwen E at 2.41x (0.24)", "0.24", Er(c14, r14), note="from printed c, r")
    m = L["K3"]["grp"] != "passage_count"; e = loaders.subset(L["K3"], m)
    check("Kimi-K3 LongBench r without passage_count (1.9)", "1.9", e["dv"].sum() / e["dt"].sum())


def t_route(D, Q, L):
    section("Section 5 / Figure fig:route / Table tab:pred: routing before generation")
    curve = routing.oracle_curve(D)
    ref = [r for r in csv.DictReader(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "figure_data", "k3_route_curve.csv")))]
    for r, c in zip(ref, curve):
        check(f"Figure 3 curve pct {r['pct']}: bill", r["bill"], c["bill"], tol=0.00051); check(f"Figure 3 curve pct {r['pct']}: acc", r["acc"], c["acc"], tol=0.0051)
    base = curve[0]["acc"]
    b1 = min(c["bill"] for c in curve if c["acc"] >= base - 1.0); b05 = min(c["bill"] for c in curve if c["acc"] >= base - 0.5)
    check("oracle threshold within 1 point", "0.859", b1); check("oracle threshold within 0.5 points", "0.901", b05)
    mn = min(curve, key=lambda c: c["bill"]); check("oracle minimum bill", "0.835", mn["bill"]); check("accuracy loss at the minimum bill", "1.6", base - mn["acc"])
    od = routing.oracle_disjoint(D)
    check("rank on 2 samples, bill on 3: within 1 point", "0.869", od["b1"]); check("... within 0.5 points", "0.894", od["b05"])
    check("all-image on those 3 samples", "0.862", od["allimg"]); check("Spearman of text-mode length across disjoint samples", "0.79", od["rho"])
    S = routing.router_scores_csv(loaders.path(D, "routing", "k3_router_scores.csv"))
    ev = routing.router_eval(D, {"rr06": S["rr06"], "qcc": S["qcc"], "len_doc": S["len_doc"], "len_q": S["len_q"]})
    check("random routing within 1 point", "0.942", ev["random"]["bill@0.01"])
    for k, rho, b in (("rr06", "0.03", "0.953"), ("qcc", "0.14", "0.975"), ("len_doc", "0.02", "0.949"), ("len_q", "0.21", "0.979")):
        check(f"{k}: Spearman with text-mode length", rho, ev[k]["rho"]); check(f"{k}: bill within 1 point", b, ev[k]["bill@0.01"])
    px = routing.proxy_router(D)
    check("Qwen reasoning length: Spearman with Kimi-K3", "0.65", px["qwen"]["rho"]); check("GLM reasoning length: Spearman with Kimi-K3", "0.65", px["glm"]["rho"])
    check("Qwen router gross bill", "0.841", px["qwen"]["gross"]); check("Qwen router net bill (priced at 5%)", "0.904", px["qwen"]["net_5pct"])
    check("GLM router gross bill", "0.853", px["glm"]["gross_single"]); check("GLM router net bill (list prices)", "0.896", px["glm"]["net_list"])
    K = routing.k3_labels(D); rd = lambda f: [x for x in loaders.read_jsonl(loaders.path(D, "routing", f)) if "error" not in x]
    dif = [x for x in rd("difficulty_rubric_qwen35.jsonl") if x["exp"] is not None and x["ds"] == "quality"]; keys = [(x["ds"], x["i"]) for x in dif]
    r = routing.subset_route(K, keys, np.array([x["exp"] for x in dif]), True, n_random=200, rng=np.random.default_rng(0))
    check("difficulty rubric (Qwen3.5-9B): Spearman", "0.33", r["rho"]); check("difficulty rubric: bill within 1 point", "0.935", r["bill"])
    check("300-question subset: random routing", "0.959", r["random"])
    rhos, bills = [], []
    for n in ("nvidia", "horizon", "routellm", "thinking", "pce", "lfm"):
        X = [x for x in rd(f"hf_{n}.jsonl") if x["ds"] == "quality"]; keys = [(x["ds"], x["i"]) for x in X]
        for sg in [k for k in X[0] if k not in ("ds", "i", "n_tok", "read")]:
            o = routing.subset_route(K, keys, np.array([x[sg] for x in X], float), True); rhos.append(o["rho"]); bills.append(o["bill"])
    check("six HF routers: max Spearman <= 0.25", "0.25", max(rhos), tol=0.005, note=f"max of {len(rhos)} signals")
    check("six HF routers: lowest bill (0.91)", "0.91", min(bills)); check("six HF routers: highest bill (0.99)", "0.99", max(bills))
    sp_ = sorted((x for x in rd("selfpred_glm.jsonl") if x["ds"] == "quality" and x["pred"] is not None and ("quality", x["i"]) in K), key=lambda x: x["i"])
    keys = [(x["ds"], x["i"]) for x in sp_]; pred = np.array([x["pred"] for x in sp_], float)
    r = routing.subset_route(K, keys, pred, True)
    check("GLM self-reported length (658 questions): n", 658, len(keys), tol=0); check("GLM self-report: Spearman with Kimi-K3 length", "0.34", r["rho"])
    check("GLM self-report: Spearman with its own length", "0.34", routing.qspearman(pred, np.array([x["completion_tokens"] for x in sp_], float)))
    check("GLM self-report: bill within 1 point", "0.929", r["bill"])
    rr = routing.subset_route(K, keys, np.random.default_rng(0).random(len(keys)), True); check("658-question subset: random routing (one draw)", "0.894", rr["bill"])
    qp = [x["pred"] for x in rd("selfpred_qwen35.jsonl") if x["ds"] == "quality" and x["pred"] is not None]
    check("Qwen3.5-9B self-report: share of QuALITY answers equal to 150", "1.00", float(np.mean(np.array(qp) == 150)), tol=0.02)
    FT = {t: routing.finetuned_router(D, t) for t in "abc"}
    check("fine-tuned router: LongBench examples with P_t > 4000 (2,335)", 2335, FT["a"]["n"], tol=0)
    check("fine-tuned router (d_t > 350): out-of-fold AUC", "0.94", FT["a"]["auc"]); check("subset-prior baseline AUC", "0.935", FT["a"]["prior_auc"])
    w_ = [FT[t]["within_mean"] for t in "abc"]
    check("within-subset AUC, min over tasks (0.47)", "0.47", min(w_)); check("within-subset AUC, max over tasks (0.54)", "0.54", max(w_))
    check("fine-tuned router AUC on QuALITY", "0.51", FT["a"]["quality_auc"])
    not_reproduced("fine-tuned router training-fold AUC 0.69-0.77", "0.69", "training-fold predictions are not in the backup")
    not_reproduced("DeepSeek self-reported length rho 0.26 / 0.28", "0.26", "the DeepSeek self-report run is not in the backup")
    g = loaders.longbench_test(D, "k3_greedy"); o = routing.lb_oracles(g, 5)
    check("Kimi-K3 LongBench (greedy) threshold rule bill", "0.799", o["thr_bill"]); check("... accuracy change", "-0.50", o["thr_dacc"])
    check("Kimi-K3 LongBench per-question oracle bill", "0.727", o["knap_bill"]); check("... accuracy change", "-0.22", o["knap_dacc"])
    check("DeepSeek QuALITY per-question oracle", "0.694", routing.simple_oracle(Q["DeepSeek 20px x3"], 4)[0])
    d0 = loaders.longbench([(loaders.path(D, "longbench", "ds_fs20_rep0.jsonl"), 0)])
    check("DeepSeek LongBench per-question oracle (sample 0)", "0.752", routing.simple_oracle(d0, 4)[0])
    cs = [routing.cross_sample_oracle(D, m, a) for m, a in (("qwen", "img_fs19_fw1750"), ("glm", "img_fs18"), ("glm", "img_fs16"))]
    sv = [100 * (1 - b) for b, _ in cs]; ls = [-a for _, a in cs]
    check("Qwen/GLM cross-sample oracle saving, min (3%)", "3", min(sv)); check("... max (4%)", "4", max(sv))
    check("... accuracy loss min (0.9)", "0.9", min(ls)); check("... accuracy loss max (2.1)", "2.1", max(ls))


def t_mt(D, Q, L):
    section("Table tab:mt: Measure Transport vs. fallback")
    feats = json.load(open(loaders.path(D, "derived", "mt_features.json")))
    cells = {("k3", "QuALITY"): (Q["Kimi-K3 T=0.8 x5"], 5, True, ["0.871", "-2.21", "0.954", "-0.57", "0.936", "-0.78", "0.935", "-0.78"]),
             ("k3", "LongBench"): (L["K3"], 5, False, ["0.985", "-0.68", "1.046", "-0.80", "0.957", "-0.13", "0.908", "-0.27"]),
             ("ds", "QuALITY"): (Q["DeepSeek 20px x3"], 4, True, ["0.833", "-2.60", "0.846", "-2.43", "0.879", "-1.20", "0.879", "-1.20"]),
             ("ds", "LongBench"): (L["DS20"], 4, False, ["0.864", "-1.46", "0.939", "-1.05", "0.896", "-0.69", "0.860", "-0.70"])}
    for (m, ds), (d, w, isq, pv) in cells.items():
        never = np.zeros(len(d["pt"]), bool); ai = bill_acc(d, ~never, never, w, np.zeros(len(never)))
        Cf = routing.mt_C(feats, m, d, isq); m4 = routing.mt_route(d, w, Cf, "4B"); m32 = routing.mt_route(d, w, Cf, "32B")
        f1 = fallback(d, w, t=1.0); f16 = fallback(d, w)
        vals = [ai[0], ai[1], m4[0], m4[1], f1["bill"], f1["dacc"], f16["bill"], f16["dacc"]]
        for lab, p, v in zip(("all image bill", "all image dacc", "MT 4B bill", "MT 4B dacc", "fallback bill", "fallback dacc", "+gate bill", "+gate dacc"), pv, vals):
            lbmt = (not isq) and lab.startswith("MT")
            check(f"{m} {ds}: {lab}", p, v, tol=0.01 if lbmt else None, note="LongBench MT features released at 3-decimal precision" if lbmt else "")
        check(f"{m} {ds}: MT 32B bounded rule routes nothing to images", "1.000", m32[0])
        if isq:
            check(f"{m} {ds}: random routing at MT's accuracy", {"k3": "0.967", "ds": "0.844"}[m], routing.random_at_equal_acc(d, w, m4[1]))
        else:
            if m == "k3":
                check("Kimi-K3 LongBench: c_i threshold alone within 1 point", "0.890", routing.ci_threshold_best(d, w)[0])
                check("Kimi-K3 LongBench: MT 4B with tau chosen on the data within 1 point", "0.930", routing.mt_tau_best(d, w, Cf)[0])
    shares = []
    for (m, ds), (d, w, isq, _) in cells.items():
        shares.append(routing.mt_route(d, w, routing.mt_C(feats, m, d, isq), "4B")[2])
    check("MT 4B share of inputs sent to images, min (25%)", "25", 100 * min(shares)); check("... max (79%)", "79", 100 * max(shares))


def t_fallback(D, Q, L, E):
    section("Table tab:fallback: image-first fallback (gate P_t > 4000 and c_i >= 1.60)")
    rows = [("Kimi-K3 QuALITY", Q["Kimi-K3 T=0.8 x5"], 5, ["0.871", "-2.21", "0.935", "-0.78", "0.889", "-0.90"], ("23", "14")),
            ("Kimi-K3 LongBench", L["K3"], 5, ["0.985", "-0.68", "0.908", "-0.27", "0.911", "-0.30"], ("22", "17")),
            ("DeepSeek QuALITY", Q["DeepSeek 20px x3"], 4, ["0.833", "-2.60", "0.879", "-1.20", "0.868", "-1.26"], ("20", "17")),
            ("DeepSeek LongBench", L["DS20"], 4, ["0.864", "-1.46", "0.860", "-0.70", "0.860", "-0.72"], ("20", "18")),
            ("GLM 16px QuALITY", Q["GLM 16px"], 5, ["1.334", "-8.42", "1.004", "-0.02", "1.001", "-0.08"], None),
            ("Qwen 19px QuALITY", Q["Qwen 19px"], 5, ["1.256", "-4.43", "1.000", "0.00", "1.000", "0.00"], None)]
    for name, d, w, pv, fr in rows:
        never = np.zeros(len(d["pt"]), bool); ai = bill_acc(d, ~never, never, w, np.zeros(len(never)))
        be = fallback(d, w); a15 = fallback(d, w, kind="alpha", alpha=0.15)
        for lab, p, v in zip(("all image bill", "all image dacc", "T bill", "T dacc", "alpha=0.15 bill", "alpha=0.15 dacc"), pv, (ai[0], ai[1], be["bill"], be["dacc"], a15["bill"], a15["dacc"])):
            check(f"{name}: {lab}", p, v)
        if fr:
            check(f"{name}: fallback rate T (%)", fr[0], 100 * be["fb_rate"]); check(f"{name}: fallback rate alpha=0.15 (%)", fr[1], 100 * a15["fb_rate"])
    check("GLM 16px median c_i", "1.45", np.median(Q["GLM 16px"]["pt"] / Q["GLM 16px"]["pv"])); check("Qwen 19px median c_i", "1.37", np.median(Q["Qwen 19px"]["pt"] / Q["Qwen 19px"]["pv"]))
    c, _ = cost.ratios(L["K3"]); check("alpha = (1-1/c)/w, Kimi-K3 (LongBench c)", "0.087", (1 - 1 / c) / 5)
    al = [(1 - 1 / cost.ratios(x)[0]) / 4 for x in (Q["DeepSeek 20px x3"], L["DS20"])]
    check("alpha for DeepSeek, min (0.11)", "0.11", min(al)); check("alpha for DeepSeek, max (0.12)", "0.12", max(al))
    G = loaders.longbench_test(D, "k3_greedy"); c, r = cost.ratios(L["K3"]); dmed = np.median(G["dt"]); nt = "median and bins from the greedy LongBench run"
    check("Kimi-K3 LongBench median text decode (175)", "175", dmed, note=nt); check("P0 = w(r-1)d/(1-1/c) (about 4,000)", "4000", 5 * (r - 1) * dmed / (1 - 1 / c), tol=100)
    bins = tail.length_bins(G, 5, (2000, 4000, 8000, 16000))
    check("all-image bill for 2-4k inputs (1.06)", "1.06", bins[(2000, 4000)]); check("all-image bill for 4-8k inputs (0.92-0.97)", 0.945, bins[(4000, 8000)], tol=0.025 + 1e-9)
    check("all-image bill for 8-16k inputs (0.92-0.97)", 0.945, bins[(8000, 16000)], tol=0.025 + 1e-9)
    # frontier statements
    for name, dd, w in (("DeepSeek QuALITY", Q["DeepSeek 20px x3"], 4), ("DeepSeek LongBench", L["DS20"], 4)):
        be = fallback(dd, w); grid = [(a, fallback(dd, w, kind="alpha", alpha=a)) for a in np.round(np.arange(0.02, 0.501, 0.01), 2)]
        eq = min(grid, key=lambda g: abs(g[1]["dacc"] - be["dacc"]))
        check(f"{name}: alpha grid point at equal accuracy", {"DeepSeek QuALITY": "0.886", "DeepSeek LongBench": "0.861"}[name], eq[1]["bill"], tol=0.006,
              note=f"alpha={eq[0]:.2f}; grid step of the paper unknown")
    # 'Where fallback loses'
    pc = loaders.subset(L["DS20"], L["DS20"]["grp"] == "passage_count"); f = fallback(pc, 4)
    check("DeepSeek passage_count fallback share (%)", "95", 100 * f["fb_rate"]); check("DeepSeek passage_count bill with fallback", "1.78", f["bill"])
    check("DeepSeek passage_count bill without fallback", "2.35", all_image_bill(pc, 4))
    gv = loaders.subset(L["DS20"], L["DS20"]["grp"] == "gov_report"); check("DeepSeek LongBench gov_report inputs reaching the image path (%)", "15", 100 * fallback(gv, 4)["img"])
    for m, w, p_img, p_b, p_ng in (("k3", 5, "2.5", "1.01", "1.46"), ("ds", 4, "8.9", "1.05", "1.51")):
        g = loaders.subset(E[m], E[m]["grp"] == "gov_report_full")
        check(f"{m} full GovReport inputs reaching the image path (%)", p_img, 100 * fallback(g, w)["img"]); check(f"{m} full GovReport bill with gate", p_b, fallback(g, w)["bill"])
        check(f"{m} full GovReport bill without gate", p_ng, fallback(g, w, t=1.0)["bill"])
    check("DeepSeek LongBench gov_report bill with gate", "1.06", fallback(gv, 4)["bill"]); check("DeepSeek LongBench gov_report bill without gate", "1.50", fallback(gv, 4, t=1.0)["bill"])
    qa = loaders.subset(E["k3"], E["k3"]["grp"] == "qasper_full"); check("Kimi-K3 full Qasper fallback bill", "0.985", fallback(qa, 5)["bill"])
    # gate statistics
    v = L["K3"]["pt"] / L["K3"]["pv"]; check("Kimi-K3 LongBench c_i p10", "1.42", np.percentile(v, 10)); check("Kimi-K3 LongBench c_i p90", "1.96", np.percentile(v, 90))
    sm = {g: (L["K3"]["pt"] / L["K3"]["pv"])[L["K3"]["grp"] == g].mean() for g in set(L["K3"]["grp"])}
    check("lowest subset mean c_i (multi_news 1.37)", "1.37", sm["multi_news"]); check("highest subset mean c_i (narrativeqa 2.09)", "2.09", sm["narrativeqa"])
    sv = lambda dd, w: [fallback(dd, w, t=None)["bill"], gate_as_saving(dd, w)]
    for nm, dd, w in (("Kimi-K3 QuALITY", Q["Kimi-K3 T=0.8 x5"], 5), ("Kimi-K3 LongBench", L["K3"], 5), ("DeepSeek QuALITY", Q["DeepSeek 20px x3"], 4), ("DeepSeek LongBench", L["DS20"], 4)):
        a, b = sv(dd, w); check(f"{nm}: gate written as a saving changes the bill by -0.001..-0.007", -0.004, b - a, tol=0.0035 + 1e-9)
    for m, dd, w, p in (("Kimi-K3", L["K3"], 5, ("1.6", "0.20", "0.40", "1000", "0.44", "0.28")), ("DeepSeek", L["DS20"], 4, ("1.6", "0.23", "0.42", "1000", "0.56", "0.28"))):
        g = dd["pt"] > 4000; ci = dd["pt"] / dd["pv"]; ex, kp = g & (ci < 1.6), g & (ci >= 1.6)
        check(f"{m}: excluded inputs decode ratio", p[0], dd["dv"][ex].sum() / dd["dt"][ex].sum(), tol=0.05 + 1e-9)
        check(f"{m}: excluded inputs prefill saving share of text bill", p[1], (dd["pt"][ex] - dd["pv"][ex]).sum() / (dd["pt"][ex] + w * dd["dt"][ex]).sum(), tol=0.015 + 1e-9)
        check(f"{m}: kept inputs prefill saving share", p[2], (dd["pt"][kp] - dd["pv"][kp]).sum() / (dd["pt"][kp] + w * dd["dt"][kp]).sum(), tol=0.015 + 1e-9)
        check(f"{m}: excluded inputs text-mode output (about 1,000)", p[3], dd["dt"][ex].mean(), tol=50)
        check(f"{m}: excluded inputs share GovReport (about half)", "0.5", np.mean(dd["grp"][ex] == "gov_report"), tol=0.07)
        check(f"{m}: excluded inputs share Qasper (over a quarter)", p[5], np.mean(dd["grp"][ex] == "qasper"), tol=0.03)
    kr = [L[k]["dv"][(L[k]["pt"] > 4000) & (L[k]["pt"] / L[k]["pv"] >= 1.6)].sum() / L[k]["dt"][(L[k]["pt"] > 4000) & (L[k]["pt"] / L[k]["pv"] >= 1.6)].sum() for k in ("K3", "DS20")]
    check("kept inputs decode ratio, min (3.3)", "3.3", min(kr)); check("kept inputs decode ratio, max (4.4)", "4.4", max(kr))


def gate_as_saving(d, w):
    c = 1.77   # P0 = 4,000 was derived on Kimi-K3 LongBench (c = 1.77)
    im = (d["pt"] * (1 - 1 / (d["pt"] / d["pv"])) > 4000 * (1 - 1 / c)) & (d["pt"] > d["pv"])
    T = (d["pt"] - d["pv"]) / w; return bill_acc(d, im, im & (d["dv"] > T), w, T)[0]


def t_gateabl(D, Q, L):
    section("Table tab:gateabl: selection of the compression-ratio gate")
    drop = loaders.validation_drop(D); V = {"k3": (loaders.ext_test(D, "k3", drop=drop), 5), "ds": (loaders.ext_test(D, "ds", drop=drop), 4)}
    check("validation paired answers per model (9,300)", 9300, len(V["k3"][0]["pt"]), tol=0)
    TS = ["1.00", "1.50", "1.55", "1.60", "1.65", "1.70", "1.80", "2.00"]
    P = {("val", "k3"): "1.017/-6.62 0.893/-6.67 0.874/-6.69 0.875/-6.22 1.002/-0.10 1.000/-0.11 0.996/-0.05 0.994/-0.04",
         ("val", "ds"): "0.954/-1.69 0.874/-1.68 0.838/-1.69 0.825/-1.67 0.979/-0.30 0.994/+0.04 0.998/+0.02 0.996/+0.01",
         ("k3", "QuALITY"): "0.936/-0.78 0.935/-0.78 0.935/-0.78 0.935/-0.78 0.935/-0.78 0.935/-0.78 0.946/-0.56 1.000/-0.03",
         ("k3", "LongBench"): "0.957/-0.13 0.919/-0.21 0.912/-0.27 0.908/-0.27 0.908/-0.37 0.905/-0.55 0.904/-0.42 0.933/-0.21",
         ("ds", "QuALITY"): "0.879/-1.20 0.879/-1.20 0.879/-1.20 0.879/-1.20 0.879/-1.20 0.879/-1.20 0.883/-1.20 0.936/-0.74",
         ("ds", "LongBench"): "0.896/-0.69 0.873/-0.67 0.863/-0.68 0.860/-0.70 0.855/-0.68 0.861/-0.61 0.878/-0.46 0.925/-0.28"}
    data = {("val", "k3"): V["k3"], ("val", "ds"): V["ds"], ("k3", "QuALITY"): (Q["Kimi-K3 T=0.8 x5"], 5), ("k3", "LongBench"): (L["K3"], 5),
            ("ds", "QuALITY"): (Q["DeepSeek 20px x3"], 4), ("ds", "LongBench"): (L["DS20"], 4)}
    pol = lambda d, w, t: cost.bill_acc(d, (d["pt"] > 4000) & (d["pt"] / d["pv"] >= t), (d["pt"] > 4000) & (d["pt"] / d["pv"] >= t) & (d["dv"] > (d["pt"] - d["pv"]) / w), w, (d["pt"] - d["pv"]) / w)
    for k, s in P.items():
        d, w = data[k]
        for t, cell in zip(TS, s.split()):
            pb, pa = cell.split("/"); b, a, _ = pol(d, w, float(t))
            check(f"{k[0]} {k[1]} t={t}: bill", pb, b); check(f"{k[0]} {k[1]} t={t}: dacc", pa, a)
    # selection rule on the validation rows: lowest validation bill with dacc >= that of t=1, grid 1.00..2.30 step 0.05
    grid = [round(x, 2) for x in np.arange(1.0, 2.301, 0.05)]; sel = {}
    for m in ("k3", "ds"):
        d, w = V[m]; ref = pol(d, w, 1.0)[1]; sel[m] = min((pol(d, w, t)[0], t) for t in grid if pol(d, w, t)[1] >= ref)[1]
    joint = min((np.mean([pol(*V[m], t)[0] for m in V]), t) for t in grid if all(pol(*V[m], t)[1] >= pol(*V[m], 1.0)[1] for m in V))[1]
    check("selected t (Kimi-K3)", "1.60", sel["k3"]); check("selected t (DeepSeek)", "1.60", sel["ds"]); check("selected t (joint)", "1.60", joint)
    check("all-image Kimi-K3 validation accuracy loss", "7.65", -bill_acc(V["k3"][0], np.ones(9300, bool), np.zeros(9300, bool), 5, 0)[1])
    check("validation median c_i, Kimi-K3", "1.48", np.median(V["k3"][0]["pt"] / V["k3"][0]["pv"])); check("validation median c_i, DeepSeek", "1.57", np.median(V["ds"][0]["pt"] / V["ds"][0]["pv"]))


def t_ci(D, fast):
    section("Table tab:ci: bootstrap 95% intervals (2,000 paired resamples)")
    if fast:
        not_reproduced("bootstrap intervals", "", "skipped (--fast)"); return
    B = 2000; rng = np.random.default_rng(0)
    q = lambda f: loaders.path(D, "quality", f)
    CFG = [("Qwen 19px QuALITY", lambda: loaders.quality(q("qwen.jsonl"), "text", "img_fs19_fw1750"), 5),
           ("Qwen 14px QuALITY", lambda: loaders.quality(q("qwen.jsonl"), "text", "img_base"), 5),
           ("GLM 18px QuALITY", lambda: loaders.quality(q("glm.jsonl"), "text", "img_fs18"), 5),
           ("GLM 16px QuALITY", lambda: loaders.quality(q("glm.jsonl"), "text", "img_fs16"), 5),
           ("Kimi-K3 QuALITY", lambda: loaders.quality(q("k3.jsonl"), "text_t08", "img_base_t08", loaders.k3_ok), 5),
           ("Kimi-K3 greedy LongBench", lambda: loaders.longbench_test(D, "k3_greedy"), 5),
           ("Kimi-K3 LongBench", lambda: loaders.longbench_test(D, "k3"), 5),
           ("DeepSeek QuALITY", lambda: loaders.quality(q("ds.jsonl"), "text", "img_ds_fs20"), 4),
           ("DeepSeek LongBench", lambda: loaders.longbench_test(D, "ds"), 4)]
    P = {"Qwen 19px QuALITY": ("1.256 [1.207, 1.310] / -4.43 [-5.61, -3.20]", "1.000 [1.000, 1.000] / 0.00 [0.00, 0.00]", "1.000 [1.000, 1.000] / 0.00 [0.00, 0.00]"),
         "GLM 16px QuALITY": ("1.334 [1.250, 1.425] / -8.42 [-9.78, -7.06]", "1.004 [1.000, 1.010] / -0.02 [-0.05, 0.00]", "1.001 [1.000, 1.004] / -0.08 [-0.21, 0.00]"),
         "Kimi-K3 QuALITY": ("0.871 [0.841, 0.902] / -2.21 [-2.97, -1.46]", "0.935 [0.914, 0.957] / -0.78 [-1.27, -0.31]", "0.889 [0.866, 0.912] / -0.90 [-1.46, -0.36]"),
         "Kimi-K3 LongBench": ("0.985 [0.964, 1.005] / -0.68 [-1.16, -0.15]", "0.908 [0.895, 0.922] / -0.27 [-0.59, 0.06]", "0.911 [0.897, 0.925] / -0.30 [-0.66, 0.07]"),
         "DeepSeek QuALITY": ("0.833 [0.799, 0.869] / -2.60 [-3.44, -1.75]", "0.879 [0.853, 0.906] / -1.20 [-1.78, -0.66]", "0.868 [0.843, 0.896] / -1.26 [-1.90, -0.70]"),
         "DeepSeek LongBench": ("0.864 [0.849, 0.879] / -1.46 [-1.94, -1.00]", "0.860 [0.845, 0.874] / -0.70 [-1.05, -0.35]", "0.860 [0.847, 0.873] / -0.72 [-1.04, -0.39]")}
    W5 = {"DeepSeek QuALITY": "0.898 [0.860, 0.940]", "DeepSeek LongBench": "0.929 [0.912, 0.947]"}
    for name, f, w in CFG:
        d = f(); kinds = [("all", 5), ("all", w), ("static", w), ("a15", w)][(0 if w != 5 else 1):]; res = {}
        for kind, ww in kinds:
            specs = [(kind, None)] if kind == "all" else [(kind, None), (kind, 1.60)]
            out = cost.cluster_bootstrap(d, ww, specs, rng, B)
            res[(kind, ww)] = out[-1]
        if name in W5:
            (pb, _), lo, hi = res[("all", 5)]; s = W5[name].replace("[", "").replace("]", "").replace(",", "").split()
            lb = "LongBench" in name; tb = 0.004 if lb else 0.0015
            check(f"{name} all-image w=5 bill", s[0], pb); check(f"{name} all-image w=5 bill CI low", s[1], lo[0], tol=tb); check(f"{name} all-image w=5 bill CI high", s[2], hi[0], tol=tb)
        if name not in P:
            continue
        lb = "LongBench" in name; tb, ta = (0.004, 0.08) if lb else (0.0015, 0.015)
        for col, key in zip(P[name], [("all", w), ("static", w), ("a15", w)]):
            (pb, pa), lo, hi = res[key]; t = col.replace("[", "").replace("]", "").replace(",", "").replace("/", "").split()
            check(f"{name} {key[0]}: bill", t[0], pb); check(f"{name} {key[0]}: bill CI low", t[1], lo[0], tol=tb); check(f"{name} {key[0]}: bill CI high", t[2], hi[0], tol=tb)
            check(f"{name} {key[0]}: dacc", t[3], pa); check(f"{name} {key[0]}: dacc CI low", t[4], lo[1], tol=ta); check(f"{name} {key[0]}: dacc CI high", t[5], hi[1], tol=ta)


def t_effort(D):
    section("Table tab:effort: serving-side reasoning effort")
    q = lambda f: loaders.path(D, "quality", f)
    full = {("ds", "75"): ((q("ds.jsonl"), "text", "img_ds_fs20"), 4, ("290", "716", "2.48", "20", "1.000", "0.879", "-1.20", "0.879", "-1.20")),
            ("ds", "50"): ((q("ds_eff50.jsonl"), "text", "img_ds_fs20"), 4, ("187", "566", "3.04", "16", "0.941", "0.843", "-1.50", "0.793", "-1.63")),
            ("k3", "max"): ((q("k3.jsonl"), "text_t08", "img_base_t08"), 5, ("300", "628", "2.09", "23", "1.000", "0.935", "-0.88", "0.935", "-0.88")),
            ("k3", "high"): ((q("k3_effhigh.jsonl"), "text_t08_effhigh", "img_base_t08_effhigh"), 5, ("202", "308", "1.52", "10", "0.934", "0.799", "-1.53", "0.746", "-1.65"))}
    base = {"ds": full[("ds", "75")][0], "k3": full[("k3", "max")][0]}; FR = {}
    for (m, e), (spec, W, pv) in full.items():
        r = effort.quality_full(spec, base[m], W); FR[(m, e)] = r
        vals = (r["Dt"], r["Dv"], r["ratio"], 100 * r["fb"], r["text_bill"], r["same_bill"], r["same_dacc"], r["def_bill"], r["def_dacc"])
        for lab, p, v in zip(("D_t", "D_v", "D_v/D_t", "fallback %", "text bill", "QuALITY same bill", "QuALITY same dacc", "QuALITY default bill", "QuALITY default dacc"), pv, vals):
            k3r = (m, e, lab) == ("k3", "max", "D_v/D_t")
            check(f"{m} effort {e}: {lab}", p, v, tol=0.006 if k3r else None, note="printed 2.09 = 628/300 of the rounded means; per-sample mean 2.095" if k3r else "")
    check("Kimi-K3 extra decode at max (328)", "328", FR[("k3", "max")]["Dv"] - FR[("k3", "max")]["Dt"], tol=1.5)
    check("Kimi-K3 extra decode at high (106)", "106", FR[("k3", "high")]["Dv"] - FR[("k3", "high")]["Dt"], tol=1.5)
    check("median T over image-path inputs (627)", "627", FR[("k3", "max")]["T_med"])
    check("DeepSeek extra decode at 75 (426)", "426", FR[("ds", "75")]["Dv"] - FR[("ds", "75")]["Dt"], tol=1.5); check("DeepSeek extra decode at 50 (379)", "379", FR[("ds", "50")]["Dv"] - FR[("ds", "50")]["Dt"], tol=1.5)
    LBP = {("ds", "50"): ("0.827", "-0.91", "0.807", "-1.36", "0.822", "-2.00", "0.798", "-1.86"), ("k3", "high"): ("0.811", "-0.76", "0.773", "-0.89", "0.820", "-6.80", "0.769", "-7.85"),
           ("ds", "75"): ("0.860", "-0.70", "0.860", "-0.70", "0.825", "-1.67", "0.825", "-1.67"), ("k3", "max"): ("0.908", "-0.27", "0.908", "-0.27", "0.875", "-6.22", "0.875", "-6.22")}
    run = {("ds", "50"): ("ds_eff50", "ds", 4), ("k3", "high"): ("k3_effhigh", "k3", 5), ("ds", "75"): ("ds", "ds", 4), ("k3", "max"): ("k3", "k3", 5)}
    for k, pv in LBP.items():
        r, r0, W = run[k]
        lb = effort.lb_pair(loaders.longbench_test(D, r), loaders.longbench_test(D, r0), W)
        ex = effort.lb_pair(loaders.ext_test(D, r), loaders.ext_test(D, r0), W)
        for lab, p, v in zip(("LongBench same bill", "LongBench same dacc", "LongBench default bill", "LongBench default dacc", "validation same bill", "validation same dacc", "validation default bill", "validation default dacc"), pv, lb + ex):
            check(f"{k[0]} effort {k[1]}: {lab}", p, v)
    PR = effort.probes(D)
    PP = {("ds", "50"): ("156", "604", "3.88", "18", "0.910", "0.865", "-1.5", "0.787", "-4.5"), ("ds", "75"): ("312", "720", "2.31", "19", "1.000", "0.878", "-1.5", "0.878", "-1.5"),
          ("ds", "100"): ("519", "1210", "2.33", "26", "1.118", "0.945", "-2.5", "1.057", "-3.5"), ("k3", "low"): ("126", "193", "1.53", "5", "0.901", "0.736", "-5.0", "0.663", "-4.5"),
          ("k3", "high"): ("191", "355", "1.86", "14", "0.946", "0.859", "-1.5", "0.813", "-1.5"), ("k3", "max"): ("267", "647", "2.42", "23", "1.000", "0.927", "0.0", "0.927", "0.0"),
          ("glm", "low"): ("17", "42", "2.54", None, "0.522", "0.997", "0.5", "0.520", "-2.0"), ("glm", "high"): ("63", "233", "3.68", None, "0.543", "1.010", "0.0", "0.548", "-0.5"),
          ("glm", "max"): ("1073", "2136", "1.99", None, "1.000", "1.005", "0.0", "1.005", "0.0")}
    for k, pv in PP.items():
        r = PR[k]
        for lab, p, v in zip(("D_t", "D_v", "D_v/D_t", "fallback %", "text bill", "same bill", "same dacc", "default bill", "default dacc"), pv,
                             (r["Dt"], r["Dv"], r["ratio"], 100 * r["fb"], r["text_bill"], r["same_bill"], r["same_dacc"], r["def_bill"], r["def_dacc"])):
            if p is not None:
                pr = k == ("glm", "high") and lab == "default bill"
                check(f"probe {k[0]} {k[1]}: {lab}", p, v, tol=0.001 if pr else None, note="product of the printed 0.543 x 1.010" if pr else "")
    gl = [-PR[("glm", e)]["img_dacc"] for e in ("low", "high", "max")]
    check("GLM probe image-path loss, min (9.5)", "9.5", min(gl)); check("GLM probe image-path loss, max (14)", "14", max(gl))


def t_latency(D):
    section("Table tab:latency: end-to-end latency (concurrency 1, server-side rendering)")
    P = {"k3": {"text": ("2.77", "1.53", "24.9", "474", "14.5", "36.8", "1.00"), "image": ("2.56", "1.26", "24.8", "1160", "31.4", "69.1", "2.16"), "fallback": ("2.56", "1.27", None, "678", "19.6", "47.7", "1.35")},
         "ds": {"text": ("0.45", "0.26", "6.8", "469", "3.6", "9.9", "1.00"), "image": ("0.46", "0.25", "6.8", "1120", "8.1", "16.8", "2.23"), "fallback": ("0.45", "0.25", None, "630", "4.8", "13.9", "1.31")},
         "ds_png": {"image": ("1.22", "0.61", "6.8", "1097", "8.7", "17.2", "2.31")}}
    T = {}
    for run, rows in P.items():
        t = latency.table(D, run); T[run] = t
        for p, pv in rows.items():
            r = t[p]
            for lab, pp, v in zip(("TTFT mean", "TTFT median", "TPOT median (ms)", "mean D", "latency mean", "latency p90", "x text"), pv,
                                  (r["ttft_mean"], r["ttft_med"], r.get("tpot_med"), r["D"], r["lat_mean"], r["lat_p90"], r["x_text"])):
                if pp is not None:
                    check(f"{run} {p}: {lab}", pp, v, tol=0.5 if lab == "mean D" else None)
    check("Kimi-K3 pairs (418)", 418, T["k3"]["pairs"], tol=0); check("DeepSeek pairs (420)", 420, T["ds"]["pairs"], tol=0)
    check("DeepSeek client-PNG text baseline latency (3.8 s)", "3.8", T["ds_png"]["text"]["lat_mean"])
    check("Kimi-K3 image TTFT faster on 84% of pairs", "84", 100 * T["k3"]["img_ttft_faster_share"])
    g = T["k3"]["groups"]["ruler_qa_128k"]; check("Kimi-K3 128k TTFT image", "17.7", g["ttft_img"]); check("Kimi-K3 128k TTFT text", "18.2", g["ttft_text"])
    g = T["ds"]["groups"]["ruler_qa_128k"]; check("DeepSeek 128k TTFT image", "2.74", g["ttft_img"]); check("DeepSeek 128k TTFT text", "2.89", g["ttft_text"])
    g = T["ds"]["groups"]["ruler_qa_8k"]; check("DeepSeek 8k TTFT image", "0.23", g["ttft_img"]); check("DeepSeek 8k TTFT text", "0.18", g["ttft_text"])
    check("image/text decode tokens (2.4x)", "2.4", np.mean([T[m]["image"]["D"] / T[m]["text"]["D"] for m in ("k3", "ds")]))
    check("Kimi-K3 sets where image is slower (19 of 21)", 19, T["k3"]["sets_slower"], tol=0); check("DeepSeek sets where image is slower (18 of 21)", 18, T["ds"]["sets_slower"], tol=0)


def t_budget(D, fast):
    section("Figure fig:budget: reasoning budgets on both paths (QuALITY, 3 samples)")
    P = {"k3": (5, {("text", 1000): ("0.00", "2.54"), ("text", 300): ("-0.24", "5.96"), ("img", 0): ("-2.38", "12.67"), ("img", 1000): ("-2.67", "23.59"),
                    ("img", 300): ("-2.68", "32.60"), ("fallback", 0): ("-0.88", "6.47"), ("fallback_tb300", 0): ("-0.99", "9.72")}),
         "ds": (4, {("text", 1000): ("-0.10", "4.47"), ("text", 300): ("-0.18", "7.04"), ("img", 0): ("-2.60", "16.71"), ("img", 1000): ("-3.82", "30.62"),
                    ("img", 300): ("-4.23", "38.81"), ("fallback", 0): ("-1.20", "12.08"), ("fallback_tb300", 0): ("-1.23", "16.68")})}
    CIP = {"k3": {("text", 300): ((0.34, 0.38), (1.21, 1.25)), ("img", 0): ((0.88, 0.90), (3.06, 3.05)), ("fallback", 0): ((0.51, 0.50), (2.18, 2.49))},
           "ds": {("text", 300): ((0.51, 0.53), (1.26, 1.16)), ("img", 0): ((0.80, 0.77), (3.42, 3.62)), ("fallback", 0): ((0.55, 0.56), (2.41, 2.68))}}
    for m, (w, pts) in P.items():
        f = budget.figure(D, m, w, B=200 if fast else 1000)
        for p, (pa, ps) in pts.items():
            s, a = f["points"][p]; check(f"{m} {p[0]} B={p[1] or 'none'}: accuracy change", pa, a); check(f"{m} {p[0]} B={p[1] or 'none'}: saving %", ps, 100 * s)
        if not fast:
            for p, ((ea_hi, ea_lo), (es_hi, es_lo)) in CIP[m].items():
                (lo_s, lo_a), (hi_s, hi_a) = f["ci"][p]; s, a = f["points"][p]
                check(f"{m} {p[0]} B={p[1] or 'none'}: saving CI +", f"{es_hi:.2f}", 100 * (hi_s - s), tol=0.06); check(f"{m} {p[0]} B={p[1] or 'none'}: saving CI -", f"{es_lo:.2f}", 100 * (s - lo_s), tol=0.06)
                check(f"{m} {p[0]} B={p[1] or 'none'}: acc CI +", f"{ea_hi:.2f}", hi_a - a, tol=0.03); check(f"{m} {p[0]} B={p[1] or 'none'}: acc CI -", f"{ea_lo:.2f}", a - lo_a, tol=0.03)
        rr = {"k3": ("1.78", "1.58", "2.09"), "ds": ("2.24", "1.98", "2.47")}[m]
        check(f"{m} budgeted decode ratio B=1000", rr[0], f["r_1000"]); check(f"{m} budgeted decode ratio B=300", rr[1], f["r_300"]); check(f"{m} unbudgeted decode ratio", rr[2], f["r_none"])
        check(f"{m} random mix of B=300 paths at fallback's saving: accuracy", {"k3": "-0.29", "ds": "-0.82"}[m], f["mix300_at_fallback"])
        check(f"{m} best mix at the combo's saving: accuracy", {"k3": "-0.58", "ds": "-1.41"}[m], f["best_mix_at_combo"])
        if not fast:
            diff, (lo, hi) = budget.combo_vs_mix_boot(f, w)
            pd, plo, phi = {"k3": ("-0.41", "-0.94", "-0.02"), "ds": ("0.18", "-0.28", "0.63")}[m]
            check(f"{m} combo minus best mix", pd, diff); check(f"{m} ... CI low", plo, lo, tol=0.03); check(f"{m} ... CI high", phi, hi, tol=0.03)


SECTIONS = {"main": None, "ext": None, "phase": None, "form": None, "tail": None, "ocr": None, "rate": None, "route": None, "mt": None,
            "fallback": None, "gateabl": None, "ci": None, "effort": None, "latency": None, "budget": None}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True, help="unpacked data release directory (contains quality/, longbench/, ...)")
    ap.add_argument("--only", default=None, help="comma-separated subset of: " + ",".join(SECTIONS))
    ap.add_argument("--fast", action="store_true", help="skip bootstrap intervals")
    ap.add_argument("--csv", default=None, help="write all checks to this CSV")
    a = ap.parse_args(); D = a.data; t0 = time.time()
    only = set(a.only.split(",")) if a.only else set(SECTIONS)
    need = lambda *s: bool(only & set(s))
    Q = L = E = sw = None
    if need("main", "rate", "route", "mt", "fallback", "gateabl", "tail"):
        Q, L = t_main(D) if "main" in only else _silent(t_main, D)
    if need("ext", "fallback"):
        E = t_ext(D) if "ext" in only else _silent(t_ext, D)
    if "phase" in only: t_phase(D)
    if "form" in only: t_form(D, a.fast)
    if need("tail", "rate"):
        sw, _ = t_tail(D, Q, L) if "tail" in only else _silent(t_tail, D, Q, L)
    if "ocr" in only: t_ocr(D)
    if "rate" in only: t_rate(D, Q, L, sw)
    if "route" in only: t_route(D, Q, L)
    if "mt" in only: t_mt(D, Q, L)
    if "fallback" in only: t_fallback(D, Q, L, E)
    if "gateabl" in only: t_gateabl(D, Q, L)
    if "ci" in only: t_ci(D, a.fast)
    if "effort" in only: t_effort(D)
    if "latency" in only: t_latency(D)
    if "budget" in only: t_budget(D, a.fast)
    res = [r for r in RESULTS if r[5] is not None]; npass = sum(r[5] for r in res); nfail = len(res) - npass; nna = len(RESULTS) - len(res)
    print(f"\n=== SUMMARY: {npass} pass, {nfail} fail, {nna} not reproducible from the release  ({time.time() - t0:.0f} s)")
    for r in res:
        if not r[5]:
            print(f"  FAIL [{r[0]}] {r[1]}: paper {r[2]}, recomputed {r[3]}")
    if a.csv:
        with open(a.csv, "w", newline="") as f:
            w = csv.writer(f); w.writerow(["section", "check", "paper", "recomputed", "tolerance", "status", "note"])
            for s, lab, p, v, t, ok, note in RESULTS:
                w.writerow([s, lab, p, "" if v is None else f"{v:.6g}", "" if t is None else f"{t:.3g}", "N/A" if ok is None else ("PASS" if ok else "FAIL"), note])
    sys.exit(1 if nfail else 0)


def _silent(fn, *args):
    """Run a section only for the values other sections need, without reporting its checks."""
    n = len(RESULTS); QUIET[0] = True
    try:
        out = fn(*args)
    finally:
        QUIET[0] = False
    del RESULTS[n:]; return out


if __name__ == "__main__":
    main()

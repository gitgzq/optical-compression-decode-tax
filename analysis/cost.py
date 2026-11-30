"""Decode-aware cost model of the paper (Sec. 2.1, 4, 5.1).

Bill of a request with P prefill and D decode tokens: B = P + w * D, reported
relative to the all-text bill. Over a set of paired rows:

  c = sum(P_t) / sum(P_v)                compression ratio (ratio of totals)
  r = sum(D_v) / sum(D_t)                decode multiplier (ratio of totals)
  E = (1 - 1/c) / (r - 1)                exchange rate (Eq. 2)
  need = w * mean(D_t) / mean(P_t)       the workload's price-weighted output/input ratio
  all-image is cheaper than all-text  <=>  E > need   (for r > 1; an accounting identity)

Image-first fallback (Sec. 5.1): an input goes to the image path iff
P_t > P0 (= 4000) and c_i = P_t / P_v >= t (= 1.60); once image-mode decode
exceeds the saving budget T = (P_t - P_v) / w the request is aborted and re-run
as text. An aborted request is charged P_v + w*T + (P_t + w*D_t) and scored
with the text answer.

Accuracy changes are macro-averaged over subsets (one subset for QuALITY).
"""
import numpy as np

P0, T_GATE = 4000, 1.60


def macro(d, s):
    G = sorted(set(d["grp"]))
    return float(np.mean([s[d["grp"] == g].mean() for g in G]))


def ratios(d):
    c = d["pt"].sum() / d["pv"].sum(); r = d["dv"].sum() / d["dt"].sum()
    return float(c), float(r)


def all_image_bill(d, w):
    return float((d["pv"] + w * d["dv"]).sum() / (d["pt"] + w * d["dt"]).sum())


def exchange_rate(d, w):
    c, r = ratios(d)
    E = (1 - 1 / c) / (r - 1) if r != 1 else float("inf")
    need = w * d["dt"].mean() / d["pt"].mean()
    return float(E), float(need)


def summary(d, w=5):
    c, r = ratios(d); E, need = exchange_rate(d, w)
    return dict(n=len(d["pt"]), acc_t=macro(d, d["st"]), acc_v=macro(d, d["si"]), c=c, r=r,
                bill=all_image_bill(d, w), bill_w1=all_image_bill(d, 1), E=E, need=need)


def bill_acc(d, im, fb, w, T):
    """im: routed to the image path; fb: routed to image and fell back at decode T. Returns (bill, dacc, image share)."""
    ct = d["pt"] + w * d["dt"]
    c = np.where(~im, ct, np.where(fb, d["pv"] + w * T + ct, d["pv"] + w * d["dv"])).sum() / ct.sum()
    s = np.where(~im | fb, d["st"], d["si"])
    return float(c), macro(d, s) - macro(d, d["st"]), float(im.mean())


def gate(d, p0=P0, t=T_GATE):
    return (d["pt"] > p0) & (d["pt"] / d["pv"] >= t)


def fallback(d, w, p0=P0, t=T_GATE, kind="be", alpha=0.15):
    """Image-first fallback. kind 'be': saving budget T=(P_t-P_v)/w (also requires P_t > P_v); 'alpha': T = alpha * P_t.
    t=None or 1.0 disables the compression-ratio gate. Returns dict(bill, dacc, img, fb_rate (of image-path inputs))."""
    im = d["pt"] > p0
    if t is not None:
        im = im & (d["pt"] / d["pv"] >= t)
    if kind == "be":
        im = im & (d["pt"] > d["pv"]); T = (d["pt"] - d["pv"]) / w
    else:
        T = alpha * d["pt"]
    fb = im & (d["dv"] > T)
    b, a, f = bill_acc(d, im, fb, w, T)
    return dict(bill=b, dacc=a, img=f, fb_rate=float(fb.sum() / max(im.sum(), 1)), fb_all=float(fb.mean()))


def policy_rows(d, w, kind, t=None):
    """Per-row (text cost, policy cost, policy score) for bootstrap (kinds: all / static / a15), as in the CI table."""
    ct = d["pt"] + w * d["dt"]; ci = d["pt"] / d["pv"]
    if kind == "all":
        im = np.ones(len(ct), bool); T = np.full(len(ct), 1e12)
    elif kind == "static":
        im = (d["pt"] > d["pv"]) & (d["pt"] > P0); T = (d["pt"] - d["pv"]) / w
    else:
        im = d["pt"] > P0; T = 0.15 * d["pt"]
    if t is not None and kind != "all":
        im = im & (ci >= t)
    fb = im & (d["dv"] > T)
    c = np.where(~im, ct, np.where(fb, d["pv"] + w * T + ct, d["pv"] + w * d["dv"]))
    s = np.where(~im | fb, d["st"], d["si"])
    return ct, c, s


def weighted_stat(d, ct, c, s, wt):
    b = (wt * c).sum() / (wt * ct).sum(); G = sorted(set(d["grp"]))
    dl = np.mean([((wt * (s - d["st"]))[d["grp"] == g]).sum() / wt[d["grp"] == g].sum() for g in G])
    return float(b), float(dl)


def cluster_bootstrap(d, w, specs, rng, B=2000):
    """Paired cluster bootstrap (percentile 95%). Each resampled unit (d['clu']) carries all its samples;
    resampling is stratified by d['grp'] (QuALITY: one stratum = whole articles; LongBench: examples within subsets).
    specs: list of (kind, t). Returns list of (point, lo, hi) with point/lo/hi = (bill, dacc), one per spec, all on the same draws."""
    rows = [policy_rows(d, w, k, t) for k, t in specs]
    u, inv = np.unique(d["clu"], return_inverse=True)
    ug = np.array([d["grp"][inv == i][0] for i in range(len(u))])
    strata = [np.where(ug == g)[0] for g in sorted(set(ug))]
    res = [[] for _ in specs]
    for _ in range(B):
        cnt = np.zeros(len(u))
        for m in strata:
            cnt[m] += np.bincount(rng.integers(0, len(m), len(m)), minlength=len(m))
        wt = cnt[inv]
        for j, r in enumerate(rows):
            res[j].append(weighted_stat(d, *r, wt))
    one = np.ones(len(d["pt"])); out = []
    for j, r in enumerate(rows):
        a = np.array(res[j]); lo, hi = np.percentile(a, [2.5, 97.5], axis=0)
        out.append((weighted_stat(d, *r, one), tuple(lo), tuple(hi)))
    return out

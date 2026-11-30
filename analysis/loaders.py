"""Loaders for the released per-sample outputs.

Every loader returns a dict of aligned numpy arrays, one entry per paired
(question, sample) row:

  pt, pv  text / image prefill tokens (server-reported usage.prompt_tokens)
  dt, dv  text / image decode tokens (usage.completion_tokens, reasoning + answer)
  st, si  text / image score in percent (QuALITY: 0/100; LongBench: metric x 100)
  grp     subset name (LongBench) or "q" / "quality" (QuALITY)
  clu     bootstrap cluster (QuALITY: article; LongBench: subset/example)
  rep     sample index

Rows whose record carries an "error" field (failed requests) are skipped, and
for a duplicated key the last record wins (the clients append on resume).

Directory layout of the data release (see data/README.md):
  quality/<run>.jsonl   longbench/<run>.jsonl   ext/<run>.jsonl   latency/<run>.jsonl
"""
import collections, json, os, re

import numpy as np


_CACHE = {}
CACHE = os.environ.get("T2I_CACHE", "1") != "0"   # keep parsed files in memory (the largest file needs ~4 GB)


def read_jsonl(path):
    if path in _CACHE:
        return _CACHE[path]
    with open(path) as f:
        rows = [json.loads(line) for line in f if line.strip()]
    if CACHE:
        _CACHE[path] = rows
    return rows


def path(data, *p):
    return os.path.join(data, *p)


# ---------------------------------------------------------------- answer parsing (QuALITY)
def k3_ok(x):
    """Kimi-K3 lenient parsing: first letter after stripping whitespace and Markdown characters."""
    return re.sub(r"[\s*_`#>()\[\]]", "", x.get("answer") or "")[:1] == x["gold"]


def tol(a):
    m = re.match(r"[\s*_`#>]*\(?([A-D])\b", a or "")
    return m.group(1) if m else ""


def tol2(a):
    """Generic parsing rule of the paper (Appendix A): leading letter, else last 'answer is X', else last single-letter line."""
    if tol(a):
        return tol(a)
    m = re.findall(r"(?:final answer|answer)\s*(?:is|:|\uff1a)?\s*\**\(?([A-D])\b", a or "", re.I)
    if m:
        return m[-1]
    for ln in reversed((a or "").strip().splitlines()):
        m = re.fullmatch(r"[\s*_`#>(]*([A-D])[\s*_`.)]*", ln)
        if m:
            return m.group(1)
    return ""


def effort_tol(a):
    m = re.match(r"\(?([ABCD])\b", (a or "").strip().lstrip("*#_ `>").strip())
    return m.group(1) if m else None


# ---------------------------------------------------------------- QuALITY
QUALITY_FILES = {"qwen": "qwen.jsonl", "glm": "glm.jsonl", "k3": "k3.jsonl", "ds": "ds.jsonl", "glyph": "glyph.jsonl"}


def quality(fn, ta, ia, okf=None):
    """Paired QuALITY rows of two arms of one output file (key = article, question, sample)."""
    R = collections.defaultdict(dict)
    for x in read_jsonl(fn):
        if "error" in x or x["arm"] not in (ta, ia):
            continue
        ok = float((okf or (lambda y: y["correct"]))(x))
        R[(x["art"], x["qi"], x.get("rep", x.get("tier")))]["t" if x["arm"] == ta else "v"] = (x["prompt_tokens"], x["completion_tokens"], ok)
    k = sorted(q for q in R if len(R[q]) == 2)
    A = lambda a, j: np.array([R[q][a][j] for q in k], float)
    return dict(pt=A("t", 0), dt=A("t", 1), st=A("t", 2) * 100, pv=A("v", 0), dv=A("v", 1), si=A("v", 2) * 100,
                clu=np.array([f"{q[0]}" for q in k]), grp=np.array(["q"] * len(k)), rep=np.array([q[2] for q in k]),
                art=np.array([q[0] for q in k]), qi=np.array([q[1] for q in k]))


def quality_main(data, model, setting=None):
    """The QuALITY runs of tab:main (text arm vs. the image arm of a setting)."""
    q = lambda *p: path(data, "quality", *p)
    if model == "qwen":
        return quality(q("qwen.jsonl"), "text", {"19px": "img_fs19_fw1750", "14px": "img_base"}.get(setting, setting))
    if model == "glm":
        return quality(q("glm.jsonl"), "text", {"18px": "img_fs18", "16px": "img_fs16"}.get(setting, setting))
    if model == "k3":
        if setting == "greedy":
            return quality(q("k3.jsonl"), "text", "img_base", k3_ok)
        return quality(q("k3.jsonl"), "text_t08", "img_base_t08", k3_ok)
    if model == "ds":
        return quality(q("ds.jsonl"), "text", {"20px": "img_ds_fs20", "28px": "img_ds_fs28"}.get(setting or "20px", setting))
    if model == "glyph":
        return glyph_quality(q("glyph.jsonl"), "glyph_text", "glyph_img")
    raise KeyError(model)


def glyph_quality(fn, ta, ia):
    R = collections.defaultdict(dict)
    for x in read_jsonl(fn):
        if x["arm"] in (ta, ia):
            R[(x["art"], x["qi"], 0)]["t" if x["arm"] == ta else "v"] = (x["prompt_tok"], x["dec_tok"], float(bool(x["ok"])))
    k = sorted(q for q in R if len(R[q]) == 2)
    A = lambda a, j: np.array([R[q][a][j] for q in k], float)
    return dict(pt=A("t", 0), dt=A("t", 1), st=A("t", 2) * 100, pv=A("v", 0), dv=A("v", 1), si=A("v", 2) * 100,
                clu=np.array([f"{q[0]}" for q in k]), grp=np.array(["q"] * len(k)), rep=np.zeros(len(k), int),
                art=np.array([q[0] for q in k]), qi=np.array([q[1] for q in k]))


# ---------------------------------------------------------------- LongBench-style (LongBench, full-size sets, RULER)
LB_RUNS = {
    "k3_greedy": ["k3_greedy.jsonl"],
    "k3": [f"k3_t08_rep{r}.jsonl" for r in range(3)],
    "k3_effhigh": [f"k3_t08_effhigh_rep{r}.jsonl" for r in range(3)],
    "ds": [f"ds_fs20_rep{r}.jsonl" for r in range(3)],
    "ds_eff50": [f"ds_fs20_eff50_rep{r}.jsonl" for r in range(3)],
    "ds28": ["ds_fs28.jsonl"],
}
EXT_RUNS = {
    "k3": [f"k3_t08_rep{r}.jsonl" for r in range(3)],
    "k3_effhigh": [f"k3_t08_effhigh_rep{r}.jsonl" for r in range(3)],
    "ds": [f"ds_fs20_rep{r}.jsonl" for r in range(3)],
    "ds_eff50": [f"ds_fs20_eff50_rep{r}.jsonl" for r in range(3)],
}
EXT_SETS = ["qasper_full", "gov_report_full", "qmsum_full", "ruler_qa_8k", "ruler_qa_32k", "ruler_qa_64k", "ruler_qa_128k"]


def longbench(files, only=None, drop=None):
    """files: [(path, rep)]; each file holds both arms. Rows ordered file by file, then by (subset, index)."""
    rows = []
    for f, rp in files:
        R = collections.defaultdict(dict)
        for x in read_jsonl(f):
            if "error" in x or "score" not in x:
                continue
            if only is not None and x["ds"] not in only:
                continue
            if drop and (x["ds"], x["i"]) in drop:
                continue
            R[(x["ds"], x["i"])][x["arm"]] = x
        rows += [(q, rp, R[q]["text"], R[q]["img"]) for q in sorted(R) if len(R[q]) == 2]
    A = lambda a, j: np.array([r[2 if a == "t" else 3][j] for r in rows], float)
    fin = lambda a: np.array([r[2 if a == "t" else 3].get("finish") == "length" for r in rows])
    return dict(pt=A("t", "prompt_tokens"), dt=A("t", "completion_tokens"), st=A("t", "score") * 100,
                pv=A("v", "prompt_tokens"), dv=A("v", "completion_tokens"), si=A("v", "score") * 100,
                clu=np.array([f"{r[0][0]}/{r[0][1]}" for r in rows]), grp=np.array([r[0][0] for r in rows]),
                rep=np.array([r[1] for r in rows]), key=[r[0] for r in rows], trt=fin("t"), tri=fin("v"),
                rec_t=[r[2] for r in rows], rec_v=[r[3] for r in rows])


def longbench_test(data, run):
    return longbench([(path(data, "longbench", f), r) for r, f in enumerate(LB_RUNS[run])])


def ext_test(data, run, only=None, drop=None):
    return longbench([(path(data, "ext", f), r) for r, f in enumerate(EXT_RUNS[run])], only=only, drop=drop)


def validation_drop(data):
    """GovReport documents that overlap LongBench gov_report (removed from the validation sets, Appendix A)."""
    p = path(data, "derived", "validation_overlap.json")
    j = json.load(open(p))
    return {("gov_report_full", i) for i in j["gov_report_full_drop"]}


def subset(d, mask):
    return {k: (v[mask] if isinstance(v, np.ndarray) else [x for x, m in zip(v, mask) if m]) for k, v in d.items()}

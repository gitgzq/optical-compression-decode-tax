"""Word-level OCR recall of model transcriptions against the QuALITY source articles.

Produces the two *derived* tables shipped in the data release (the transcripts
themselves are NOT released, because they reproduce the benchmark articles):

  derived/qwen_ocr_recall.csv    one row per article: art, n_src_words, n_ocr_words, recall
  derived/qwen_ocr_evidence.csv  one row per evidence sentence: group, art, qi, ocr_recall, img_read

Recall = fraction of source words recovered by a difflib word alignment
(autojunk off), after lower-casing and normalising quotes/dashes.

Evidence sentences (Sec. 3.1 of the paper): quoted spans of >= 5 words in the
*text-mode* reasoning that occur verbatim in the article. For each span we record
how completely the OCR recovers it and whether the image-mode reasoning reads it
(>= 80% of its words appear, in order, in some image-mode trace).

Usage:
  python scoring/ocr_recall.py --quality quality_validation.jsonl \
      --ocr out_ocr.jsonl [--ocr-override rerun.jsonl] \
      --qwen-outputs data/quality/qwen_full.jsonl --out-dir derived/
"""
import argparse, collections, csv, difflib, json, os, re
from multiprocessing import Pool

TEXT_ARM, IMG_ARM = "text", "img_fs19_fw1750"
QUOTE = re.compile(r'["“]([^"”]{20,400})["”]')


def words(s):
    s = s.lower()
    for a, b in (("’", "'"), ("‘", "'"), ("“", '"'), ("”", '"'), ("—", " "), ("–", " "), ("-", " ")):
        s = s.replace(a, b)
    return re.findall(r"[a-z0-9']+", s)


_ARTS, _OCR = None, None


def _align(ai):
    a, o = words(_ARTS[ai]), words(_OCR[ai])
    ok = [False] * len(a)
    for blk in difflib.SequenceMatcher(None, a, o, autojunk=False).get_matching_blocks():
        for k in range(blk.size):
            ok[blk.a + k] = True
    return ai, a, ok, len(o)


def _init(arts, ocr):
    global _ARTS, _OCR
    _ARTS, _OCR = arts, ocr


def find(aw, qw):
    n = len(qw)
    for s in range(len(aw) - n + 1):
        if aw[s] == qw[0] and aw[s:s + n] == qw:
            return s
    return -1


def in_reason(ev, txt):
    rw = words(txt or "")
    m = sum(b.size for b in difflib.SequenceMatcher(None, ev, rw, autojunk=False).get_matching_blocks())
    return m / len(ev)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quality", required=True, help="QuALITY validation jsonl (article, question, options, answer, hard)")
    ap.add_argument("--ocr", required=True, help="transcription jsonl with fields art, pred")
    ap.add_argument("--ocr-override", default=None, help="optional re-run jsonl whose rows replace --ocr rows per article")
    ap.add_argument("--qwen-outputs", required=True, help="Qwen QuALITY outputs (arms text / img_fs19_fw1750, 3 samples)")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--workers", type=int, default=32)
    a = ap.parse_args()
    rows = [json.loads(l) for l in open(a.quality)]
    arts = sorted({r["article"] for r in rows})
    ocr = {r["art"]: r["pred"] for r in map(json.loads, open(a.ocr))}
    if a.ocr_override:
        ocr.update({r["art"]: r["pred"] for r in map(json.loads, open(a.ocr_override))})
    with Pool(a.workers, initializer=_init, initargs=(arts, ocr)) as p:
        AL = {ai: (aw, ok, no) for ai, aw, ok, no in p.map(_align, sorted(ocr))}
    os.makedirs(a.out_dir, exist_ok=True)
    with open(os.path.join(a.out_dir, "qwen_ocr_recall.csv"), "w", newline="") as f:
        w = csv.writer(f); w.writerow(["art", "n_src_words", "n_ocr_words", "recall"])
        for ai in sorted(AL):
            aw, ok, no = AL[ai]; w.writerow([ai, len(aw), no, f"{sum(ok) / len(aw):.6f}"])
    X = {}
    for l in open(a.qwen_outputs):
        r = json.loads(l)
        if "error" not in r and r["arm"] in (TEXT_ARM, IMG_ARM):
            X[(r["arm"], r["rep"], r["art"], r["qi"])] = r
    keys = sorted({(ar, q) for (_, _, ar, q) in X})
    ncor = lambda arm, k: sum(X[(arm, rp) + k]["correct"] for rp in range(3))
    groups = {"text3_img0": [k for k in keys if ncor(TEXT_ARM, k) == 3 and ncor(IMG_ARM, k) == 0],
              "text3_img12": [k for k in keys if ncor(TEXT_ARM, k) == 3 and 0 < ncor(IMG_ARM, k) < 3],
              "text3_img3": [k for k in keys if ncor(TEXT_ARM, k) == 3 and ncor(IMG_ARM, k) == 3]}
    with open(os.path.join(a.out_dir, "qwen_ocr_evidence.csv"), "w", newline="") as f:
        w = csv.writer(f); w.writerow(["group", "art", "qi", "span_start", "span_len", "ocr_recall", "img_read"])
        for g, ks in groups.items():
            for k in ks:
                aw, ok, _ = AL[k[0]]; spans = set()
                for rp in range(3):
                    for q in QUOTE.findall(X[(TEXT_ARM, rp) + k]["reasoning"] or ""):
                        qw = words(q)
                        if len(qw) >= 5:
                            s = find(aw, qw)
                            if s >= 0:
                                spans.add((s, s + len(qw)))
                for s0, s1 in sorted(spans):
                    rec = sum(ok[s0:s1]) / (s1 - s0)
                    rd = max(in_reason(aw[s0:s1], X[(IMG_ARM, rp) + k]["reasoning"]) for rp in range(3))
                    w.writerow([g, k[0], k[1], s0, s1 - s0, f"{rec:.6f}", f"{rd:.6f}"])
    print("wrote", a.out_dir)


if __name__ == "__main__":
    main()

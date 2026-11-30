#!/usr/bin/env python3
"""Build the per-sample data release (GitHub Release assets) from the experiment directories.

  python data/make_data_release.py --roots ROOTS_JSON --derived DERIVED_DIR --out DIST_DIR

ROOTS_JSON maps the source keys of MANIFEST (OP, BUDGET, HF, SELFPRED, PRED_A, PRED_B,
RENDER) to the directories of the original runs. DERIVED_DIR holds
the small tables computed by scoring/ocr_recall.py, scoring/mt_features.py and
scoring/validation_overlap.py.

What it does
  1. Copies every output file listed in MANIFEST into a staging tree
     DIST_DIR/staging/data/<group>/<name>, record by record, and
       - drops fields that identify the serving infrastructure ("node", "url"),
       - drops fields that reproduce benchmark text (OCR "transcript"/"pred",
         rendered text "lines"); prompts and passages are never stored by the clients,
       - replaces free-text "error" messages by a fixed string,
       - merges LongBench-style outputs (with reasoning) and their scored files
         (with per-example metric) into one file per run.
  2. Writes data/MANIFEST.tsv (file, records, bytes, sha256, description).
  3. Packs staging/data into t2i-decode-tax-data-v1.tar.gz and splits it into
     parts of at most --part-size bytes (default 1.9 GB) for GitHub Release assets,
     plus SHA256SUMS for the archive and its parts.

Reassemble with:  cat t2i-decode-tax-data-v1.tar.gz.part* > t2i-decode-tax-data-v1.tar.gz
                  sha256sum -c SHA256SUMS && tar xzf t2i-decode-tax-data-v1.tar.gz
"""
import argparse, glob, gzip, hashlib, io, json, os, re, shutil, subprocess, sys, tarfile

ARCHIVE = "t2i-decode-tax-data-v1.tar.gz"
DROP_ALWAYS = {"node", "url"}
ERR = "request failed (message removed in release)"

# (destination, kind, source(s), description). Sources are "ROOT/relative/path", ROOT one of the keys of --roots:
#   OP main experiment directory, BUDGET reasoning-budget runs, HF / SELFPRED router-signal runs,
#   PRED_A / PRED_B fine-tuned router predictions (folds were trained on two machines), RENDER rendering metadata.
MANIFEST = [
    # ---------------- QuALITY (2,086 validation questions; art = index into sorted unique article texts, qi = question index within article)
    ("quality/qwen.jsonl", "jsonl", "OP/out_qwen_full.jsonl", "Qwen3.8-27B, text + 20 image/prompt arms, 3 samples"),
    ("quality/glm.jsonl", "jsonl", "OP/out_glm_full.jsonl", "GLM-5.3-Flash, text + 6 image arms, 3 samples"),
    ("quality/k3.jsonl", "jsonl", "OP/out_k3_full_acc.jsonl", "Kimi-K3, greedy (tier 0) + 5 samples at T=0.8 (tiers 1-5)"),
    ("quality/ds.jsonl", "jsonl", "OP/out_ds_full.jsonl", "DeepSeek-V4.1-Flash, text / 20px / 28px, 3 samples"),
    ("quality/glyph.jsonl", "jsonl", "OP/glyph/out_glyph_quality.jsonl", "Glyph image / Glyph text / GLM-4-9B-Chat-1M text, greedy"),
    ("quality/k3_effhigh.jsonl", "jsonl", "OP/out_k3_full_eff_high.jsonl", "Kimi-K3 thinking_effort=high, 3 samples"),
    ("quality/ds_eff50.jsonl", "jsonl", "OP/out_ds_full_eff50.jsonl", "DeepSeek reasoning effort 50, 3 samples"),
    ("quality/k3_budget.jsonl", "jsonl", "BUDGET/out_budget_k3_quality.jsonl", "Kimi-K3 reasoning budgets B=300/1000, samples 0-2"),
    ("quality/ds_budget.jsonl", "jsonl", "BUDGET/out_budget_ds_quality.jsonl", "DeepSeek reasoning budgets B=300/1000, samples 0-2"),
    ("quality/probe_ds_fontsize.jsonl", "jsonl", "OP/out_ds_probe.jsonl", "DeepSeek 200-question font-size probe (16-28px)"),
    ("quality/probe_ds_eff50.jsonl", "jsonl", "OP/out_ds_eff_50.jsonl", "DeepSeek effort 50, 200-question probe"),
    ("quality/probe_ds_eff100.jsonl", "jsonl", "OP/out_ds_eff_100.jsonl", "DeepSeek effort 100, 200-question probe"),
    ("quality/probe_k3_effort.jsonl", "jsonl", "OP/out_k3_effort.jsonl", "Kimi-K3 effort low/high/max, 200-question probe"),
    ("quality/probe_glm_efflow.jsonl", "jsonl", "OP/out_glm_eff_low.jsonl", "GLM effort low, 200-question probe"),
    ("quality/probe_glm_effhigh.jsonl", "jsonl", "OP/out_glm_eff_high.jsonl", "GLM effort high, 200-question probe"),
    ("quality/k3_ocr_transcribe.jsonl", "jsonl", "OP/ext_full/out_k3_ocr.jsonl", "Kimi-K3 self-transcription of the 115 rendered articles (transcripts removed; word recall kept)"),
    ("quality/k3_ocr_roundtrip.jsonl", "jsonl", "OP/ext_full/out_k3_ocr_rt.jsonl", "Kimi-K3 answering from its own transcript, samples 0-2"),
    # ---------------- LongBench (14 English non-code subsets, 2,750 examples; i = line index in the LongBench subset file)
    ("longbench/k3_greedy.jsonl", "merge", ("OP/k3_longbench/out_k3_lb.jsonl", "OP/k3_longbench/scored_k3_lb.jsonl"), "Kimi-K3 greedy"),
    *[(f"longbench/k3_t08_rep{r}.jsonl", "merge", (f"OP/k3_longbench/out_k3_lb_t08_rep{r}.jsonl", f"OP/k3_longbench/scored_k3_lb_t08_rep{r}.jsonl"), f"Kimi-K3 T=0.8 sample {r}") for r in range(3)],
    *[(f"longbench/k3_t08_effhigh_rep{r}.jsonl", "merge", (f"OP/k3_longbench/out_k3_lb_t08_effhigh_rep{r}.jsonl", f"OP/k3_longbench/scored_k3_lb_t08_effhigh_rep{r}.jsonl"), f"Kimi-K3 effort high sample {r}") for r in range(3)],
    ("longbench/ds_fs20_rep0.jsonl", "merge", ("OP/k3_longbench/out_ds_lb_fs20.jsonl", "OP/k3_longbench/scored_ds_lb_fs20.jsonl"), "DeepSeek 20px sample 0"),
    *[(f"longbench/ds_fs20_rep{r}.jsonl", "merge", (f"OP/k3_longbench/out_ds_lb_fs20_rep{r}.jsonl", f"OP/k3_longbench/scored_ds_lb_fs20_rep{r}.jsonl"), f"DeepSeek 20px sample {r}") for r in (1, 2)],
    *[(f"longbench/ds_fs20_eff50_rep{r}.jsonl", "merge", (f"OP/k3_longbench/out_ds_lb_fs20_eff50_rep{r}.jsonl", f"OP/k3_longbench/scored_ds_lb_fs20_eff50_rep{r}.jsonl"), f"DeepSeek effort 50 sample {r}") for r in range(3)],
    ("longbench/ds_fs28.jsonl", "merge", ("OP/k3_longbench/out_ds_lb.jsonl", "OP/k3_longbench/scored_ds_lb.jsonl"), "DeepSeek 28px control, 1 sample"),
    # ---------------- full-size Qasper / GovReport / QMSum test sets + RULER qa_1 8k-128k (validation sets of the gate)
    *[(f"ext/k3_t08_rep{r}.jsonl", "merge", (f"OP/ext_full/out_k3_ext_t08_rep{r}.jsonl", f"OP/ext_full/scored_k3_ext_t08_rep{r}.jsonl"), f"Kimi-K3 T=0.8 sample {r}") for r in range(3)],
    *[(f"ext/k3_t08_effhigh_rep{r}.jsonl", "merge", (f"OP/ext_full/out_k3_ext_t08_effhigh_rep{r}.jsonl", f"OP/ext_full/scored_k3_ext_t08_effhigh_rep{r}.jsonl"), f"Kimi-K3 effort high sample {r}") for r in range(3)],
    *[(f"ext/ds_fs20_rep{r}.jsonl", "merge", (f"OP/ext_full/out_ds_ext_fs20_rep{r}.jsonl", f"OP/ext_full/scored_ds_ext_fs20_rep{r}.jsonl"), f"DeepSeek 20px sample {r}") for r in range(3)],
    *[(f"ext/ds_fs20_eff50_rep{r}.jsonl", "merge", (f"OP/ext_full/out_ds_ext_fs20_eff50_rep{r}.jsonl", f"OP/ext_full/scored_ds_ext_fs20_eff50_rep{r}.jsonl"), f"DeepSeek effort 50 sample {r}") for r in range(3)],
    # ---------------- latency (concurrency 1, streamed; chunk_t = arrival times of stream chunks)
    ("latency/k3_server.jsonl", "jsonl", "OP/ext_full/out_latfull_k3.jsonl", "Kimi-K3, server-side rendering"),
    ("latency/ds_server.jsonl", "jsonl", "OP/ext_full/out_latfull_ds_glyph.jsonl", "DeepSeek, server-side rendering"),
    ("latency/ds_png.jsonl", "jsonl", "OP/ext_full/out_latfull_ds.jsonl", "DeepSeek, client-side PNG pipeline"),
    # ---------------- routing signals (Kimi-K3 QuALITY / LongBench)
    ("routing/k3_router_scores.csv", "copy", "OP/decode_diag/router_scores.csv", "0.6B reasoning router (rr06 doc+q, rr06_q q only), ModernBERT complexity (qcc), lengths"),
    *[(f"routing/hf_{n}.jsonl", "jsonl", f"HF/{n}.jsonl", f"Hugging Face router '{n}' scores, 300+300 question subset") for n in ("horizon", "lfm", "nvidia", "pce", "routellm", "thinking")],
    ("routing/difficulty_rubric_qwen35.jsonl", "jsonl", "SELFPRED/difficulty.jsonl", "Qwen3.5-9B 10-level difficulty rubric"),
    ("routing/selfpred_glm.jsonl", "jsonl", "SELFPRED/out_glm.jsonl", "GLM self-reported output length"),
    ("routing/selfpred_qwen35.jsonl", "jsonl", "SELFPRED/out_qwen.jsonl", "Qwen3.5-9B self-reported output length"),
    *[(f"routing/finetuned_router_{t}_all.jsonl", "jsonl", f"PRED_A/pred_{t}_all.jsonl", f"fine-tuned 0.6B router, task ({t}), model trained on all LongBench rows (LongBench + QuALITY predictions)") for t in "abc"],
    *[(f"routing/finetuned_router_{t}_fold{k}.jsonl", "jsonl", f"{'PRED_A' if k in ({'a': (0, 1, 2), 'b': (0, 1), 'c': (0, 1)}[t]) else 'PRED_B'}/pred_{t}_{k}.jsonl",
       f"fine-tuned 0.6B router, task ({t}), held-out predictions of fold {k} (5-fold, grouped by document)") for t in "abc" for k in range(5)],
    ("routing/fox_ocr_k3_per_page.csv", "copy", "OP/kimi_ocr_fox/kimi_ocr_per_page.csv", "Fox benchmark OCR word precision per page and compression (Kimi-K3, Qwen, DeepSeek-OCR tokenizers)"),
    ("routing/fox_ocr_qwen_per_page.csv", "copy", "OP/qwen_ocr_fox/qwen_ocr_per_page.csv", "Fox benchmark OCR word precision per page (Qwen)"),
    # ---------------- rendering metadata (page sizes / visual tokens; no text)
    ("render_meta/k3_longbench.jsonl", "metadir", "RENDER/k3_lb", "Kimi-K3 LongBench pages (14px/1500px, 400 lines/page)"),
    ("render_meta/ds_longbench_fs20.jsonl", "metadir", "RENDER/ds_lb_fs20", "DeepSeek LongBench pages (20px/1512px)"),
    ("render_meta/ds_longbench_fs28.jsonl", "metadir", "RENDER/ds_lb_fs28", "DeepSeek LongBench pages (28px/1512px)"),
    ("render_meta/k3_ext.jsonl", "metadir", "RENDER/ext_k3", "Kimi-K3 full-size sets / RULER pages"),
    ("render_meta/ds_ext_fs20.jsonl", "metadir", "RENDER/ext_ds_fs20", "DeepSeek full-size sets / RULER pages"),
    *[(f"render_meta/ds_quality_fs{fs}.json", "metajson", f"RENDER/ds_fs{fs}/pages_info.json", f"DeepSeek QuALITY pages at {fs}px") for fs in (16, 20, 24, 28)],
    ("render_meta/qwen_quality_fontsize_sweep.json", "metajson", "RENDER/qwen_lowcomp_render_info.json", "Qwen QuALITY font-size / scale sweep (canvas sizes)"),
    ("render_meta/qwen_quality_fs19_width_sweep.json", "metajson", "RENDER/qwen_fs19_fw1000_qwen_fs19_fw1250_qwen_fs19_fw1500_qwen_fs19_fw1750_qwen_fs19_fw2000_render_info.json", "Qwen 19px canvas-width sweep"),
    ("render_meta/glm_quality_fs16_width_sweep.json", "metajson", "RENDER/qwen_fs16_fw1000_qwen_fs16_fw1250_qwen_fs16_fw1500_qwen_fs16_fw1750_qwen_fs16_fw2000_render_info.json", "GLM 16px canvas-width sweep"),
]
DERIVED = [
    ("derived/qwen_ocr_recall.csv", "Qwen 19px/1750 transcription: per-article word recall (scoring/ocr_recall.py)"),
    ("derived/qwen_ocr_evidence.csv", "evidence sentences quoted by text-mode reasoning: OCR recall and image-mode read rate"),
    ("derived/mt_features.json", "Measure Transport per-dataset W, L, TRR (scoring/mt_features.py)"),
    ("derived/validation_overlap.json", "GovReport test documents overlapping LongBench gov_report (scoring/validation_overlap.py)"),
]

IPV4 = re.compile(r"\b\d{1,3}(?:\.\d{1,3}){3}\b")


def roots(path):
    return json.load(open(path))


def resolve(R, p):
    k, rest = p.split("/", 1)
    return os.path.join(R[k], rest)


def clean(x, drop=()):
    y = {k: v for k, v in x.items() if k not in DROP_ALWAYS and k not in drop}
    if "error" in y:
        y["error"] = ERR
    return y


def write_jsonl(dst, rows):
    n = 0
    with open(dst, "w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n"); n += 1
    return n


def it_jsonl(p):
    with open(p) as f:
        for l in f:
            if l.strip():
                yield json.loads(l)


def k_jsonl(dst, src):
    drop = ()
    if "out_k3_ocr.jsonl" in src:
        drop = ("transcript",)
    return write_jsonl(dst, (clean(x, drop) for x in it_jsonl(src)))


def k_merge(dst, src):
    """Scored rows (one per non-error output row, in the same order) + reasoning of the output row; error rows appended."""
    out_rows = list(it_jsonl(src[0])); scored = list(it_jsonl(src[1]))
    ok_rows = [x for x in out_rows if "error" not in x]
    assert len(ok_rows) == len(scored), (src, len(ok_rows), len(scored))
    merged = []
    for o, s in zip(ok_rows, scored):
        assert (o["arm"], o["ds"], o["i"]) == (s["arm"], s["ds"], s["i"]), (src, o["ds"], o["i"])
        m = dict(s); m["reasoning"] = o.get("reasoning", "")
        merged.append(clean(m))
    merged += [clean(x) for x in out_rows if "error" in x]
    return write_jsonl(dst, merged)


def numeric_only(v):
    """Keep numbers, short identifiers and nested containers of those; drop text (e.g. rendered lines)."""
    if isinstance(v, dict):
        return {k: numeric_only(x) for k, x in v.items() if k not in ("lines", "text") and keep(x)}
    if isinstance(v, list):
        return [numeric_only(x) for x in v if keep(x)]
    return v


def keep(x):
    if isinstance(x, str):
        return len(x) <= 40
    if isinstance(x, list):
        return all(keep(y) for y in x)
    return True


def k_metadir(dst, src):
    rows = []
    for p in sorted(glob.glob(os.path.join(src, "*", "*.json"))):
        rows.append(numeric_only(json.load(open(p))))
    return write_jsonl(dst, rows)


def k_metajson(dst, src):
    json.dump(numeric_only(json.load(open(src))), open(dst, "w")); return 1


def k_copy(dst, src):
    shutil.copyfile(src, dst); return sum(1 for _ in open(dst)) - 1


def sha256(p, bs=1 << 22):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(bs), b""):
            h.update(b)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--roots", required=True, help="JSON file: {source key: directory}")
    ap.add_argument("--derived", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--part-size", type=int, default=1_900_000_000)
    ap.add_argument("--skip-pack", action="store_true")
    a = ap.parse_args()
    R = roots(a.roots); stage = os.path.join(a.out, "staging", "data")
    os.makedirs(stage, exist_ok=True); rows = []
    K = {"jsonl": k_jsonl, "merge": k_merge, "metadir": k_metadir, "metajson": k_metajson, "copy": k_copy}
    for dst, kind, src, desc in MANIFEST:
        s = tuple(resolve(R, x) for x in src) if isinstance(src, tuple) else resolve(R, src)
        d = os.path.join(stage, dst); os.makedirs(os.path.dirname(d), exist_ok=True)
        n = K[kind](d, s); rows.append((dst, n, desc)); print(f"{dst:48s} {n:7d}", flush=True)
    for dst, desc in DERIVED:
        d = os.path.join(stage, dst); os.makedirs(os.path.dirname(d), exist_ok=True)
        shutil.copyfile(os.path.join(a.derived, os.path.basename(dst)), d); rows.append((dst, None, desc))
    shutil.copyfile(os.path.join(os.path.dirname(os.path.abspath(__file__)), "README.md"), os.path.join(stage, "README.md"))
    with open(os.path.join(stage, "MANIFEST.tsv"), "w") as f:
        f.write("file\trecords\tbytes\tsha256\tdescription\n")
        for dst, n, desc in rows:
            p = os.path.join(stage, dst); f.write(f"{dst}\t{'' if n is None else n}\t{os.path.getsize(p)}\t{sha256(p)}\t{desc}\n")
    if a.skip_pack:
        return
    arc = os.path.join(a.out, ARCHIVE)
    with open(arc, "wb") as fo:   # deterministic: sorted members, fixed mtime/owner
        tar = subprocess.Popen(["tar", "--sort=name", "--mtime=2026-11-23 00:00:00", "--owner=0", "--group=0", "--numeric-owner",
                                "-C", os.path.join(a.out, "staging"), "-cf", "-", "data"], stdout=subprocess.PIPE)
        gz = subprocess.Popen(["gzip", "-n", "-6"], stdin=tar.stdout, stdout=fo); tar.stdout.close(); gz.wait(); tar.wait()
        assert tar.returncode == 0 and gz.returncode == 0
    for p in glob.glob(arc + ".part*"):
        os.remove(p)
    parts = []
    size = os.path.getsize(arc)
    if size > a.part_size:
        with open(arc, "rb") as f:
            k = 0
            while True:
                b = f.read(a.part_size)
                if not b:
                    break
                p = f"{arc}.part{k:02d}"; open(p, "wb").write(b); parts.append(p); k += 1
    with open(os.path.join(a.out, "SHA256SUMS"), "w") as f:
        for p in [arc] + parts:
            f.write(f"{sha256(p)}  {os.path.basename(p)}\n")
    if parts:   # upload the parts only; the whole archive is re-created by concatenation and checked against SHA256SUMS
        os.remove(arc)
    shutil.copyfile(os.path.join(stage, "MANIFEST.tsv"), os.path.join(a.out, "MANIFEST.tsv"))
    print(f"archive {arc} {size/1e9:.2f} GB, parts {len(parts)}")


if __name__ == "__main__":
    main()

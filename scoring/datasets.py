#!/usr/bin/env python3
"""Rebuild the benchmark inputs from their public sources (no benchmark text is distributed with this repository).

Subcommands
  quality   --parquet validation.parquet --out quality_validation.jsonl
            QuALITY validation split as packaged in the Hugging Face dataset `emozilla/quality`
            (fields article, question, options, answer, hard; 2,086 questions over 115 articles).
            Ids used in the data release: art = index into sorted(set(article)), qi = index of the
            question among that article's questions in file order.
  docs      --benchmark quality|longbench --src FILE_OR_DIR --out docs.jsonl [--subsets ...]
            one {"id", "text"} per document, the input of render/render_inputs.py
            (QuALITY id art<k>; LongBench-style id <subset>_<i>, i = line index in <subset>.jsonl).
  ext       --raw DIR --longbench-config DIR --tokenizer PATH --out DIR
            full Qasper v0.3 / GovReport / QMSum test sets and RULER qa_1 (generated with
            `ruler`) in LongBench format, plus their text / image prompt files.
  ruler     --ruler-repo DIR --tokenizer PATH --length 8192 --out DIR
            runs RULER's official qa.py (task qa_1, SQuAD, seed 42, 100 samples).
"""
import argparse, json, os, runpy, sys, types

LB_SUBSETS = ["2wikimqa", "gov_report", "hotpotqa", "multi_news", "multifieldqa_en", "musique", "narrativeqa", "passage_count",
              "passage_retrieval_en", "qasper", "qmsum", "samsum", "trec", "triviaqa"]
EXT_SUBSETS = ["qasper_full", "gov_report_full", "qmsum_full", "ruler_qa_8k", "ruler_qa_32k", "ruler_qa_64k", "ruler_qa_128k"]
QUALITY_PROMPT = "Question: {question}\n{options}\n\nAnswer with just the letter (A/B/C/D)."
IMAGE_PLACEHOLDER_QUALITY = "The text is shown in the images"


def quality_questions(path):
    rows = [json.loads(l) for l in open(path)]; by = {}
    for r in rows:
        by.setdefault(r["article"], []).append(r)
    arts = sorted(by)
    return arts, by


def quality_prompt(r):
    opt = "\n".join(f"{chr(65 + j)}. {o}" for j, o in enumerate(r["options"]))
    return QUALITY_PROMPT.format(question=r["question"], options=opt)


def cmd_quality(a):
    import pyarrow.parquet as pq   # optional dependency, only for this step
    t = pq.read_table(a.parquet).to_pylist(); n = 0
    with open(a.out, "w") as f:
        for r in t:
            f.write(json.dumps({"article": r["article"], "question": r["question"], "options": list(r["options"]), "answer": int(r["answer"]), "hard": bool(r["hard"])}, ensure_ascii=False) + "\n"); n += 1
    arts, _ = quality_questions(a.out)
    print(f"{n} questions, {len(arts)} articles -> {a.out}")


def cmd_docs(a):
    with open(a.out, "w") as f:
        if a.benchmark == "quality":
            arts, _ = quality_questions(a.src)
            for ai, art in enumerate(arts):
                f.write(json.dumps({"id": f"art{ai}", "text": art}, ensure_ascii=False) + "\n")
        else:
            for ds in (a.subsets.split(",") if a.subsets else LB_SUBSETS):
                for i, l in enumerate(open(os.path.join(a.src, f"{ds}.jsonl"))):
                    f.write(json.dumps({"id": f"{ds}_{i}", "text": json.loads(l)["context"]}, ensure_ascii=False) + "\n")
    print("wrote", a.out)


def cmd_ext(a):
    from transformers import AutoTokenizer   # optional dependency, only for this step
    tok = AutoTokenizer.from_pretrained(a.tokenizer, trust_remote_code=True); MAXT = 128000
    os.makedirs(os.path.join(a.out, "data"), exist_ok=True); os.makedirs(os.path.join(a.out, "config"), exist_ok=True)

    def trunc(c):   # LongBench-style middle truncation above 128k tokens (no example of these sets reaches it)
        ids = tok.encode(c, add_special_tokens=False)
        return (c, len(ids)) if len(ids) <= MAXT else (tok.decode(ids[:MAXT // 2]) + tok.decode(ids[-MAXT // 2:]), MAXT)

    def dump(ds, items, cut=True):
        with open(os.path.join(a.out, "data", f"{ds}.jsonl"), "w") as f:
            for k, (ctx, q, ans) in enumerate(items):
                c, n = trunc(ctx) if cut else (ctx, len(tok.encode(ctx, add_special_tokens=False)))
                f.write(json.dumps({"input": q, "context": c, "answers": ans, "length": n, "dataset": ds, "language": "en", "all_classes": None, "_id": f"{ds}_{k}"}, ensure_ascii=False) + "\n")
        print(ds, len(items), flush=True)
    Q = json.load(open(os.path.join(a.raw, "qasper", "qasper-test-v0.3.json"))); it = []
    for pid, p in Q.items():
        ctx = "\n\n".join(f"{s['section_name'] or ''}\n" + "\n".join(s["paragraphs"]) for s in p["full_text"])
        for qa in p["qas"]:
            ans = []
            for x in qa["answers"]:
                x = x["answer"]
                if x["unanswerable"]:
                    ans.append("unanswerable")
                elif x["yes_no"] is not None:
                    ans.append("yes" if x["yes_no"] else "no")
                elif x["extractive_spans"]:
                    ans.append(", ".join(x["extractive_spans"]))
                else:
                    ans.append(x["free_form_answer"])
            it.append((ctx, qa["question"], [y for y in ans if y.strip()] or ["unanswerable"]))
    dump("qasper_full", it)
    dump("gov_report_full", [(x["report"], "", [x["summary"]]) for x in map(json.loads, open(os.path.join(a.raw, "govreport", "test.jsonl")))])
    it = []
    for m in map(json.loads, open(os.path.join(a.raw, "qmsum", "test.jsonl"))):
        ctx = "\n".join(f"{t['speaker']}: {t['content']}" for t in m["meeting_transcripts"])
        for q in m["general_query_list"] + m["specific_query_list"]:
            it.append((ctx, q["query"], [q["answer"]]))
    dump("qmsum_full", it)
    H, T = "The following are given documents.\n\n", "\n\nAnswer the question based on the given documents. Only give me the answer and do not output any other words.\n\nQuestion: "
    for L, nm in ((8192, "8k"), (32768, "32k"), (65536, "64k"), (131072, "128k")):
        p = os.path.join(a.raw, "ruler_gen", f"qa_1_{L}", "validation.jsonl"); it = []
        for x in map(json.loads, open(p)):
            s = x["input"]; i0 = s.index(H) + len(H); i1 = s.rindex(T); it.append((s[i0:i1], s[i1 + len(T):], x["outputs"]))
        dump(f"ruler_qa_{nm}", it, cut=False)
    P = json.load(open(os.path.join(a.longbench_config, "dataset2prompt.json"))); V = json.load(open(os.path.join(a.longbench_config, "dataset2vlmprompt.json")))
    RP = "Answer the question based on the given documents. Only give me the answer and do not output any other words.\n\nThe following are given documents.\n\n{context}" + T + "{input} Answer:"
    RV = RP.replace("{context}", "The documents are shown in the images.")
    P2, V2 = {}, {}
    for k in ("qasper", "gov_report", "qmsum"):
        P2[f"{k}_full"], V2[f"{k}_full"] = P[k], V[k]
    for nm in ("8k", "32k", "64k", "128k"):
        P2[f"ruler_qa_{nm}"], V2[f"ruler_qa_{nm}"] = RP, RV
    json.dump(P2, open(os.path.join(a.out, "config", "dataset2prompt.json"), "w"), indent=1, ensure_ascii=False)
    json.dump(V2, open(os.path.join(a.out, "config", "dataset2vlmprompt.json"), "w"), indent=1, ensure_ascii=False)


def cmd_ruler(a):
    class _W:   # tenacity is only used for API tokenizers; stub it so that the Hugging Face tokenizer path runs without it
        def __init__(self, *x, **k): pass
        def __add__(self, o): return self
    t = types.ModuleType("tenacity"); t.retry = lambda *x, **k: (lambda f: f)
    for n in ("stop_after_attempt", "wait_fixed", "wait_random"):
        setattr(t, n, _W)
    sys.modules["tenacity"] = t
    S = os.path.join(a.ruler_repo, "scripts", "data", "synthetic"); sys.path.insert(0, S)
    from constants import TASKS
    sys.argv = [f"{S}/qa.py", "--save_dir", a.out, "--save_name", f"qa_1_{a.length}", "--tokenizer_path", a.tokenizer, "--tokenizer_type", "hf",
                "--max_seq_length", str(a.length), "--tokens_to_generate", str(TASKS["qa"]["tokens_to_generate"]), "--num_samples", "100",
                "--template", TASKS["qa"]["template"] + TASKS["qa"]["answer_prefix"], "--dataset", "squad"]
    runpy.run_path(f"{S}/qa.py", run_name="__main__")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter); sp = ap.add_subparsers(dest="cmd", required=True)
    p = sp.add_parser("quality"); p.add_argument("--parquet", required=True); p.add_argument("--out", required=True)
    p = sp.add_parser("docs"); p.add_argument("--benchmark", choices=["quality", "longbench"], required=True); p.add_argument("--src", required=True)
    p.add_argument("--out", required=True); p.add_argument("--subsets", default=None)
    p = sp.add_parser("ext"); p.add_argument("--raw", required=True); p.add_argument("--longbench-config", required=True); p.add_argument("--tokenizer", required=True); p.add_argument("--out", required=True)
    p = sp.add_parser("ruler"); p.add_argument("--ruler-repo", required=True); p.add_argument("--tokenizer", required=True); p.add_argument("--length", type=int, required=True); p.add_argument("--out", required=True)
    a = ap.parse_args(); {"quality": cmd_quality, "docs": cmd_docs, "ext": cmd_ext, "ruler": cmd_ruler}[a.cmd](a)


if __name__ == "__main__":
    main()

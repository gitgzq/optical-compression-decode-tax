#!/usr/bin/env python3
"""Render benchmark documents into the page images sent to a model.

  python render/render_inputs.py --docs docs.jsonl --model kimi-k3 --benchmark longbench --out images/k3_lb [--workers 32]

docs.jsonl: one {"id": ..., "text": ...} per line (scoring/datasets.py writes these).
For every document writes <out>/<id>_p<k>.png and <out>/<id>.json with page sizes
(and DeepSeek image tokens). Existing documents are skipped, so the script resumes.

  python render/render_inputs.py --smoke    renders a short synthetic text for every working point
"""
import argparse, json, os, sys, time
from multiprocessing import Pool

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import paginate  # noqa: E402


def job(a):
    doc_id, text, model, bench, out = a
    meta_p = os.path.join(out, f"{doc_id}.json")
    if os.path.exists(meta_p):
        return doc_id
    pages, infos = paginate.render_document(text, model, bench)
    for k, im in enumerate(pages):
        im.save(os.path.join(out, f"{doc_id}_p{k}.png"), compress_level=1)
    json.dump({"id": doc_id, "model": model, "pages": infos}, open(meta_p, "w"))
    return doc_id


def smoke(out):
    text = ("Optical context compression renders a long document as images so that a vision-language model reads it with fewer "
            "input tokens. This synthetic paragraph only checks that the renderer, the pagination rules and the font work. ") * 40
    os.makedirs(out, exist_ok=True)
    for model in paginate.WORKING_POINTS:
        for bench in ("quality", "longbench"):
            if bench == "longbench" and not (model.startswith("kimi") or model.startswith("deepseek")):
                continue
            t0 = time.time(); pages, infos = paginate.render_document(text, model, bench)
            for k, im in enumerate(pages):
                im.save(os.path.join(out, f"smoke_{model}_{bench}_p{k}.png"))
            print(f"{model:14s} {bench:9s} pages {len(pages)} sizes {[(i['width'], i['height']) for i in infos]} "
                  f"{'tokens ' + str([i.get('img_tokens') for i in infos]) if model.startswith('deepseek') else ''} {time.time() - t0:.2f}s")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--docs"); ap.add_argument("--model", choices=sorted(paginate.WORKING_POINTS)); ap.add_argument("--benchmark", choices=["quality", "longbench"])
    ap.add_argument("--out", default="images"); ap.add_argument("--workers", type=int, default=16); ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    if a.smoke:
        return smoke(a.out)
    os.makedirs(a.out, exist_ok=True)
    jobs = [(d["id"], d["text"], a.model, a.benchmark, a.out) for d in map(json.loads, open(a.docs))]
    t0 = time.time()
    with Pool(a.workers) as p:
        for n, _ in enumerate(p.imap_unordered(job, jobs, chunksize=4), 1):
            if n % 100 == 0 or n == len(jobs):
                el = time.time() - t0; print(f"[{n}/{len(jobs)}] {el:.0f}s ETA {el / n * (len(jobs) - n):.0f}s", flush=True)


if __name__ == "__main__":
    main()

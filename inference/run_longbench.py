#!/usr/bin/env python3
"""LongBench (and full-size sets / RULER) text vs. image runs.

  python inference/run_longbench.py --model deepseek --served-name DeepSeek-V4.1-Flash-1017 \
      --url http://HOST1:PORT --url http://HOST2:PORT --data-dir LongBench/data --config-dir LongBench/config \
      --images images/ds_lb_fs20 --rep 0 --out out_ds_lb_rep0.jsonl [--subsets ...] [--budget 300] [--effort 50]

Text arm: the subset's official prompt (config/dataset2prompt.json) with {context}
and {input} filled. Image arm: the page images followed by the image prompt
released with Glyph (config/dataset2vlmprompt.json), which replaces the context by
a reference to the images. For the full-size sets and RULER pass --data-dir /
--config-dir of the directory written by `scoring/datasets.py ext`.
Score the output with scoring/score_longbench.py.
"""
import argparse, glob, json, os, random, sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from client import MAX_TOKENS, MODELS, Runner, effort_kwargs, image_part, message_fields  # noqa: E402
from scoring.datasets import LB_SUBSETS  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", choices=sorted(MODELS), required=True); ap.add_argument("--served-name", required=True)
    ap.add_argument("--url", action="append", required=True); ap.add_argument("--api-key", default=os.environ.get("OPENAI_API_KEY"))
    ap.add_argument("--data-dir", required=True); ap.add_argument("--config-dir", required=True); ap.add_argument("--images", required=True)
    ap.add_argument("--subsets", default=",".join(LB_SUBSETS)); ap.add_argument("--rep", type=int, default=0); ap.add_argument("--greedy", action="store_true")
    ap.add_argument("--budget", type=int, default=0); ap.add_argument("--effort", default=None); ap.add_argument("--out", required=True)
    ap.add_argument("--concurrency", type=int, default=32)
    a = ap.parse_args()
    PT = json.load(open(os.path.join(a.config_dir, "dataset2prompt.json"))); PV = json.load(open(os.path.join(a.config_dir, "dataset2vlmprompt.json")))
    btxt = f"\n\nKeep your thinking within {a.budget} tokens." if a.budget else ""
    items, tasks = {}, []
    for ds in a.subsets.split(","):
        for i, l in enumerate(open(os.path.join(a.data_dir, f"{ds}.jsonl"))):
            items[(ds, i)] = json.loads(l)
            tasks += [dict(arm=arm, ds=ds, i=i, rep=a.rep) for arm in ("text", "img")]
    random.Random(0).shuffle(tasks)

    def pages(t):
        return sorted(glob.glob(os.path.join(a.images, f"{t['ds']}_{t['i']}_p*.png")), key=lambda p: int(p.rsplit("_p", 1)[1][:-4]))

    def build(t):
        it = items[(t["ds"], t["i"])]
        if t["arm"] == "text":
            msg = [{"role": "user", "content": PT[t["ds"]].replace("{context}", it["context"]).replace("{input}", it["input"]) + btxt}]
        else:
            ps = pages(t); assert ps, (t["ds"], t["i"])
            msg = [{"role": "user", "content": [image_part(p) for p in ps] + [{"type": "text", "text": PV[t["ds"]].replace("{input}", it["input"]) + btxt}]}]
        body = {"messages": msg, "max_tokens": MAX_TOKENS} | dict(MODELS[a.model]) | effort_kwargs(a.model, a.effort)
        if a.greedy:
            body["temperature"] = 0.0
        else:
            body["seed"] = 1000 * a.rep + 7
        return body

    def record(t, resp):
        m = message_fields(resp)
        return dict(arm=t["arm"], rep=t["rep"], ds=t["ds"], i=t["i"], prompt_tokens=m["prompt_tokens"], completion_tokens=m["completion_tokens"],
                    pred=m["content"], finish=m["finish"], reasoning=m["reasoning"], n_pages=len(pages(t)) if t["arm"] == "img" else 0)
    Runner(a.url, a.served_name, a.out, ("arm", "rep", "ds", "i"), a.concurrency, api_key=a.api_key).run(tasks, build, record)


if __name__ == "__main__":
    main()

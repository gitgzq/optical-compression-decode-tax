#!/usr/bin/env python3
"""QuALITY text vs. image runs (2,086 validation questions).

  python inference/run_quality.py --model kimi-k3 --served-name Kimi-K3 --url http://HOST:PORT \
      --quality quality_validation.jsonl --images images/k3_quality --samples 0,1,2,3,4 --out out_k3_quality.jsonl
      [--arms text,img] [--greedy] [--budget 300] [--effort high] [--subset 200]

Text arm: the article, a blank line, then the question block
("Question: ...", options "A." to "D.", "Answer with just the letter (A/B/C/D).").
Image arm: the article's page image(s) (render/render_inputs.py --benchmark quality)
followed by the same question block. A reasoning budget adds
"Keep your thinking within B tokens." before the question block on both arms.
Output rows use the fields of the data release (arm, rep, art, qi, gold, hard,
prompt_tokens, completion_tokens, answer_full, correct, finish, reasoning).
"""
import argparse, glob, json, os, random, sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from client import MAX_TOKENS, MODELS, Runner, effort_kwargs, image_part, message_fields  # noqa: E402
from analysis.loaders import tol, tol2  # noqa: E402
from scoring.datasets import quality_prompt, quality_questions  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", choices=sorted(MODELS), required=True); ap.add_argument("--served-name", required=True)
    ap.add_argument("--url", action="append", required=True, help="server base URL; repeat for several replicas")
    ap.add_argument("--api-key", default=os.environ.get("OPENAI_API_KEY"))
    ap.add_argument("--quality", required=True); ap.add_argument("--images", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--arms", default="text,img"); ap.add_argument("--samples", default="0,1,2"); ap.add_argument("--greedy", action="store_true")
    ap.add_argument("--budget", type=int, default=0); ap.add_argument("--effort", default=None); ap.add_argument("--subset", type=int, default=0)
    ap.add_argument("--concurrency", type=int, default=32)
    a = ap.parse_args()
    arts, by = quality_questions(a.quality)
    ins = f"Keep your thinking within {a.budget} tokens." if a.budget else ""
    suffix = (f"_budget{a.budget}" if a.budget else "") + (f"_eff{a.effort}" if a.effort else "")
    keys = [(ai, qi) for ai, art in enumerate(arts) for qi in range(len(by[art]))]
    if a.subset:
        keys = sorted(random.Random(20261008).sample(keys, a.subset))
    samples = [0] if a.greedy else [int(s) for s in a.samples.split(",")]
    tasks = [dict(arm=arm + suffix, mode=arm, rep=s, art=ai, qi=qi) for s in samples for ai, qi in keys for arm in a.arms.split(",")]
    random.Random(20260928).shuffle(tasks)

    def build(t):
        r = by[arts[t["art"]]][t["qi"]]; q = (ins + "\n\n" if ins else "") + quality_prompt(r)
        if t["mode"] == "text":
            msg = [{"role": "user", "content": f"{arts[t['art']]}\n\n{q}"}]
        else:
            pages = sorted(glob.glob(os.path.join(a.images, f"art{t['art']}_p*.png")), key=lambda p: int(p.rsplit("_p", 1)[1][:-4]))
            assert pages, t["art"]
            msg = [{"role": "user", "content": [image_part(p) for p in pages] + [{"type": "text", "text": q}]}]
        body = {"messages": msg, "max_tokens": MAX_TOKENS} | dict(MODELS[a.model]) | effort_kwargs(a.model, a.effort)
        if a.greedy:
            body["temperature"] = 0.0
        else:
            body["seed"] = 1000 * t["rep"] + 7
        return body

    def record(t, resp):
        m = message_fields(resp); r = by[arts[t["art"]]][t["qi"]]; gold = chr(65 + r["answer"]); ans = m["content"].strip()
        return dict(arm=t["arm"], rep=t["rep"], art=t["art"], qi=t["qi"], gold=gold, hard=r["hard"], prompt_tokens=m["prompt_tokens"],
                    completion_tokens=m["completion_tokens"], answer_full=ans, correct=tol2(ans) == gold, ans_starts_letter=bool(tol(ans)),
                    finish=m["finish"], reasoning=m["reasoning"])
    Runner(a.url, a.served_name, a.out, ("arm", "rep", "art", "qi"), a.concurrency, api_key=a.api_key).run(tasks, build, record)


if __name__ == "__main__":
    main()

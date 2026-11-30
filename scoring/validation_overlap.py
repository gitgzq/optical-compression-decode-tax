"""Find full-size GovReport test documents that also occur in LongBench gov_report (Appendix A).

For every LongBench gov_report context of at least 400 characters, three random
80-character substrings are drawn (random.Random(0), offsets in [100, len-200));
a full-set document that contains at least two of them is removed from the
validation sets. Exact-prefix matches were checked separately (none).

  python scoring/validation_overlap.py --longbench LongBench/data/gov_report.jsonl \
      --full gov_report_full.jsonl --out derived/validation_overlap.json
"""
import argparse, json, random, re


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--longbench", required=True)
    ap.add_argument("--full", required=True, help="full GovReport test set in the client's jsonl format (context field)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    n = lambda s: re.sub(r"\s+", " ", s)
    full = [n(json.loads(l)["context"]) for l in open(a.full)]
    rnd = random.Random(0); drop = set()
    for l in open(a.longbench):
        c = n(json.loads(l)["context"])
        subs = [c[i:i + 80] for i in (rnd.randrange(100, len(c) - 200) for _ in range(3))] if len(c) >= 400 else []
        for j, f in enumerate(full):
            if sum(s in f for s in subs) >= 2:
                drop.add(j)
    json.dump({"gov_report_full_drop": sorted(drop)}, open(a.out, "w"))
    print(sorted(drop))


if __name__ == "__main__":
    main()

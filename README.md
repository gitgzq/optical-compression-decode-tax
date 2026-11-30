# When Does Optical Context Compression Pay Off?

Code and per-sample outputs for

> Ziqing Ge. *When Does Optical Context Compression Pay Off? A Decode-Aware Cost Analysis of Reasoning VLMs.* arXiv:2611.30130, 2026.

Rendering a long document as images lets a vision-language model read it with
fewer input tokens. For reasoning models this saving is only half of the bill:
reading the rendered document makes the model **think longer** (decode grows
1.5-3.5x on the four general-purpose VLMs tested). The paper measures this
*decode tax* on five VLMs, explains when optical compression pays off with an
exchange rate `E = (1 - 1/c) / (r - 1)` that must exceed the workload's
price-weighted output/input ratio, and evaluates an image-first fallback policy
(gate `P_t > 4000` and `c_i >= 1.60`, fall back to text once image-mode decode
exceeds `T = (P_t - P_v) / w`).

This repository contains:

* the renderer and the per-model working points (`render/`),
* resumable clients for OpenAI-compatible servers and serving notes (`inference/`),
* dataset builders and scorers (`scoring/`),
* the offline analysis: cost model, exchange rate, fallback, gate selection,
  bootstrap intervals, phase split of reasoning traces, functional form,
  routing baselines, Measure Transport, reasoning effort and budgets, latency (`analysis/`),
* `reproduce/reproduce_tables.py`, which recomputes every table and the headline
  numbers of the paper from the released per-sample outputs and prints
  *paper vs. recomputed* with PASS/FAIL.

The per-sample outputs (0.6 GB compressed, about 2 GB uncompressed) are a GitHub Release asset; see
[`data/README.md`](data/README.md).

## Quickstart: reproduce the tables offline

Requirements: Python >= 3.9 and numpy (nothing else for the analysis).

```bash
pip install numpy
# download the release asset(s) and unpack, see data/README.md
cat t2i-decode-tax-data-v1.tar.gz.part* > t2i-decode-tax-data-v1.tar.gz
sha256sum -c SHA256SUMS --ignore-missing
tar xzf t2i-decode-tax-data-v1.tar.gz
python reproduce/reproduce_tables.py --data ./data --csv checks.csv
```

A full run takes about 4 minutes and needs about 4 GB of memory (`--fast` skips
the bootstrap intervals; `--only main,fallback` runs selected sections).
Each line reads

```
  PASS  Kimi-K3 LongBench: +gate bill        paper     0.908  recomputed     0.9081
```

A check passes when the recomputed value rounds to the printed one. Where the
paper prints a value derived from other rounded values, or where a bootstrap
interval cannot be replayed exactly, the check states its tolerance in a note.
Numbers that cannot be recomputed from the released data are listed as `N/A`
with the reason. `docs/reproduction_report.md` lists the current result.

## What is in the repository

```
render/       render_fast.py (renderer), render_reference.py (slow reference), paginate.py (working points,
              pagination), render_inputs.py (batch rendering, --smoke), check_parity.py
inference/    client.py (resumable OpenAI-compatible client), run_quality.py, run_longbench.py,
              mock_server.py (dry runs without a GPU), serving.md (server launch commands)
scoring/      datasets.py (rebuild benchmark inputs from public sources), score_longbench.py (official metrics),
              ocr_recall.py, mt_features.py, validation_overlap.py (derived tables of the data release)
analysis/     loaders.py, cost.py, phases.py, form.py, tail.py, routing.py, effort.py, budget.py, latency.py
reproduce/    reproduce_tables.py, figure_data/ (the CSV data of Figures 2 and 3 as typeset)
data/         README.md, make_data_release.py (the data itself is a release asset, not in git)
```

Not included: rendered images (re-create them with `render/`), benchmark texts
(rebuilt by `scoring/datasets.py`), model weights, OCR transcripts, and the
font file (below).

## Re-running inference

1. Build the inputs. QuALITY: `python scoring/datasets.py quality --parquet <emozilla/quality validation parquet> --out quality_validation.jsonl`.
   LongBench: the 14 English non-code subsets and the `config/` prompt files as
   packaged in the Glyph repository's `evaluation/longbench`. Full-size sets and
   RULER: `scoring/datasets.py ruler` and `scoring/datasets.py ext`.
2. Render: `python scoring/datasets.py docs --benchmark quality --src quality_validation.jsonl --out docs.jsonl`, then
   `python render/render_inputs.py --docs docs.jsonl --model kimi-k3 --benchmark quality --out images/k3_quality`.
   Working points (font px / canvas px): Qwen 19/1750, GLM 18/1500 or 16/1500,
   Kimi-K3 14/1500, DeepSeek 20/1512 (28/1512 as the no-compression control).
3. Serve the model (see `inference/serving.md`) and run
   `inference/run_quality.py` or `inference/run_longbench.py`; both append one JSON
   line per request and resume where they stopped. Score LongBench-style outputs
   with `scoring/score_longbench.py`.
4. Analyse with the modules in `analysis/` (the loaders read the same record format).

All token counts are the server-reported `usage` (image tokens are part of the
prompt; completion tokens include the reasoning). Sampling follows each model's
recommended thinking-mode settings (Appendix A of the paper; `inference/client.py`).

`inference/mock_server.py` answers requests without a model, for dry runs of the
whole pipeline.

## Font

The renderer uses Times New Roman, which is proprietary and therefore not
distributed. Point the renderer at your copy:

```bash
export T2I_FONT="/path/to/Times New Roman.ttf"
python render/check_parity.py      # prints the sha256 of the font in use
```

The paper's images were rendered with a `Times New Roman.ttf` of sha256
`f3b4ffff71c2a0c7227d37497683b2498fb2d0a4e8beae26f022e3ccfcaabfa3` (the macOS
system font), with Pillow's BASIC layout engine. A different font file or a
Raqm/HarfBuzz layout changes the line breaks, so images (and token counts) will
then differ slightly from the paper's. A metric-compatible free substitute such
as Liberation Serif runs, but does not give bit-identical images.

## Citation

```bibtex
@misc{ge2026opticalcompression,
  title         = {When Does Optical Context Compression Pay Off? A Decode-Aware Cost Analysis of Reasoning {VLMs}},
  author        = {Ge, Ziqing},
  year          = {2026},
  eprint        = {2611.30130},
  archivePrefix = {arXiv},
  primaryClass  = {cs.CL}
}
```

## License

Code: MIT (see `LICENSE`). The released model outputs were produced with
third-party models and benchmarks; their use is subject to the respective model
and dataset licenses.

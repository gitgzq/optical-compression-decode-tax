# Data release: per-sample outputs

The per-sample outputs behind every table of the paper are distributed as a
GitHub Release asset, not in the git repository. `make_data_release.py` builds
the asset from the experiment directories.

## Getting the data

Download every part of `t2i-decode-tax-data-v1.tar.gz` (plus `SHA256SUMS`)
from the release page, then:

```bash
cat t2i-decode-tax-data-v1.tar.gz.part* > t2i-decode-tax-data-v1.tar.gz   # skip if there is a single file
sha256sum -c SHA256SUMS --ignore-missing
tar xzf t2i-decode-tax-data-v1.tar.gz        # creates ./data/
python reproduce/reproduce_tables.py --data ./data
```

`data/MANIFEST.tsv` lists every file with its record count, size and sha256.

## What is included

| directory | content |
|---|---|
| `quality/` | QuALITY validation (2,086 questions, 115 articles), all arms of all models: text, image settings, prompt variants, effort settings, reasoning budgets, 200-question probes, Kimi-K3 self-transcription round trip |
| `longbench/` | LongBench, 14 English non-code subsets (2,750 examples), one file per sample index, text and image arms, per-example official metric |
| `ext/` | full Qasper / GovReport / QMSum test sets and RULER qa_1 at 8k-128k (the validation sets of the compression-ratio gate) |
| `latency/` | streamed requests at concurrency 1 (TTFT, total time, chunk arrival times) |
| `routing/` | difficulty signals evaluated as routers (router scores, self-reported lengths, fine-tuned router out-of-fold predictions, Fox OCR precision per page) |
| `render_meta/` | page counts, page sizes and visual-token counts of the rendered inputs |
| `derived/` | small tables computed from benchmark text that is not redistributed (OCR word recall, Measure Transport features, validation/test overlap) |

### Record fields

QuALITY rows (`quality/*.jsonl`):

| field | meaning |
|---|---|
| `arm` | input condition, e.g. `text`, `img_fs19_fw1750` (19 px font, 1750 px canvas), `img_base` (14 px / 1500 px), `img_ds_fs20`, `text_t08` / `img_base_t08` (Kimi-K3 at temperature 0.8), `*_budget300`, `*_effhigh` |
| `art`, `qi` | article index into the **sorted list of unique article texts** of the QuALITY validation split, and question index within that article in file order (see `scoring/datasets.py quality`) |
| `rep` / `seed` / `tier` | sample index (Kimi-K3: `tier` 0 = greedy, 1-5 = samples at T=0.8 with `seed` 0-4) |
| `gold`, `hard` | gold letter and QuALITY "hard" flag |
| `prompt_tokens`, `completion_tokens` | server-reported usage (image tokens included in the prompt; completion = reasoning + answer) |
| `reasoning` | the reasoning trace returned by the reasoning parser |
| `answer` / `answer_full` | final answer text (Kimi-K3: first 40 characters) |
| `correct` | the client's strict parse; the analysis re-parses Kimi-K3 answers leniently (Appendix A) |
| `finish` | `stop` or `length` (16k generation limit) |

Glyph rows (`quality/glyph.jsonl`) use `prompt_tok`, `dec_tok`, `ok`, `pred`, `out` (full output).

LongBench / ext rows: `arm` (`text`/`img`), `ds` (subset), `i` (line index in the
subset file), `rep`, `prompt_tokens`, `completion_tokens`, `pred` (final answer),
`reasoning`, `finish`, `n_pages`, `score` (official metric in [0, 1], maximum over
the references). Failed requests carry an `error` field and are ignored by the
analysis (19 DeepSeek `narrativeqa` examples exceed its 65,536-token server limit).

## What is not included, and why

* **Benchmark texts.** No article, passage, question, option or reference answer
  is distributed; records carry only ids. `scoring/datasets.py` rebuilds the inputs
  from the public sources (QuALITY via `emozilla/quality`, LongBench as packaged
  with the Glyph repository, Qasper v0.3, GovReport, QMSum, RULER).
* **Transcriptions.** The OCR transcripts reproduce the articles and are removed;
  their word recall is kept (`quality/k3_ocr_transcribe.jsonl: recall`,
  `derived/qwen_ocr_recall.csv`).
* **Rendered images.** Re-create them with `render/` (the font file is not
  distributed, see the top-level README).
* **Serving infrastructure details.** Host names and endpoints are removed and
  free-text error messages are replaced by a fixed string.

Model reasoning traces quote the documents they read; they are released as model
outputs, together with the ids needed to align them with the benchmarks.

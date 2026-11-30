# Reproduction report

Output of `python reproduce/reproduce_tables.py --data ./data` on data release v1 (numpy only; about 3.5 minutes, 4 GB peak memory).

**1114 PASS, 0 FAIL, 4 N/A** out of 1118 checks (paper values: arXiv v2).

| section | pass | fail | n/a |
|---|---|---|---|
| Table tab:main (decode tax, QuALITY and LongBench) | 97 | 0 | 1 |
| Table tab:ext (full-size sets and RULER) | 78 | 0 | 0 |
| Table tab:phase: phases of the extra decode (QuALITY, both-correct pairs) | 36 | 0 | 1 |
| Table tab:form / Figure fig:quintile: functional form of the inflation | 69 | 0 | 0 |
| Table tab:breakeven: break-even reasoning length (w=5, P = 5.9k) | 19 | 0 | 0 |
| Section 3.4-3.5: heavy tail and information loss at higher compression | 15 | 0 | 0 |
| Section 3.1 / 3.6: OCR recall and self-transcription round trip | 23 | 0 | 0 |
| Table tab:rate: exchange rate | 53 | 0 | 0 |
| Section 5 / Figure fig:route / Table tab:pred: routing before generation | 93 | 0 | 2 |
| Table tab:mt: Measure Transport vs. fallback | 42 | 0 | 0 |
| Table tab:fallback: image-first fallback (gate P_t > 4000 and c_i >= 1.60) | 91 | 0 | 0 |
| Table tab:gateabl: selection of the compression-ratio gate | 103 | 0 | 0 |
| Table tab:ci: bootstrap 95% intervals (2,000 paired resamples) | 114 | 0 | 0 |
| Table tab:effort: serving-side reasoning effort | 153 | 0 | 0 |
| Table tab:latency: end-to-end latency (concurrency 1, server-side rendering) | 60 | 0 | 0 |
| Figure fig:budget: reasoning budgets on both paths (QuALITY, 3 samples) | 68 | 0 | 0 |

## Corrections relative to arXiv v1

The checks above are against arXiv v2. Building this release surfaced the following errata in v1; none changes a conclusion.

| location (v1) | v1 | v2 | reason |
|---|---|---|---|
| Sec. 3.6, evidence sentences recovered in both-correct questions | 4,132 of 4,359 | 4,134 of 4,359 | the count had been derived from the rounded percentage (94.8%); the analysis gives 4,134. Percentage and Fisher p (0.34) unchanged |
| Table tab:rate, GLM 16px and 18px, w d/P_t | 0.82 | 0.81 | text-mode means P = 5,763, D = 928 give 0.805; E (0.27, 0.22) remains far below |
| Sec. 4, "raises the bar ... 2.3-3.2-fold" | 3.2 | 3.1 | follows from the GLM correction (0.805 / 0.257) |
| Sec. 2, prompts | image prompt contains "The text is shown in the images" | on QuALITY the rendered pages replace the document; the sentence is used only by Glyph (and on LongBench via the Glyph prompts) | description now matches the code |
| Sec. 5, cross-sample oracle | (unspecified) | knapsack on the other samples' mean saving and accuracy change within a 1-point budget, billed on the held-out sample | definition added; numbers (3-4%, 0.9-2.1 points) unchanged |

## Not reproducible from the release

| check | reason |
|---|---|
| LongBench Glyph (official 21-subset pipeline) 49.79/49.76, 2.6-2.9x | Glyph's official LongBench outputs are not part of this release |
| LLM-annotator validation (Appendix A: 73% / 26-27%) | the 100 blind annotations are not part of this release |
| fine-tuned router training-fold AUC 0.69-0.77 | training-fold predictions are not part of this release |
| DeepSeek self-reported length rho 0.26 / 0.28 | the DeepSeek self-report run is not part of this release |

## Checks passing only with a stated tolerance or convention

| check | paper | recomputed | note |
|---|---|---|---|
| Qwen 2.41x accuracy loss (points) | 11.8 | 11.7500 | from rounded tab:main entries |
| Qwen 1.36x accuracy loss (points) | 4.4 | 4.4300 | from rounded tab:main entries |
| Kimi-K3 LongBench image truncation (%) | 1.9 | 1.9515 | 161/8250 = 1.95%, printed as 1.9 |
| tail persistence on the next sample, min (43%) | 43 | 44.4976 | first two samples; the original script is not in the backup, definition reconstructed |
| tail persistence, max (58%) | 58 | 57.8947 | first two samples; the original script is not in the backup, definition reconstructed |
| DeepSeek 28px QuALITY: E | 0.05 | 0.0530 | E from the printed c and r (exact E 0.0449) |
| Qwen E at 1.24x (0.18) | 0.18 | 0.1776 | from printed c, r |
| Qwen E at 2.41x (0.24) | 0.24 | 0.2359 | from printed c, r |
| six HF routers: max Spearman <= 0.25 | 0.25 | 0.2479 | max of 9 signals |
| k3 LongBench: MT 4B bill | 1.046 | 1.0457 | LongBench MT features released at 3-decimal precision |
| k3 LongBench: MT 4B dacc | -0.80 | -0.7968 | LongBench MT features released at 3-decimal precision |
| ds LongBench: MT 4B bill | 0.939 | 0.9386 | LongBench MT features released at 3-decimal precision |
| ds LongBench: MT 4B dacc | -1.05 | -1.0439 | LongBench MT features released at 3-decimal precision |
| Kimi-K3 LongBench median text decode (175) | 175 | 175.0000 | median and bins from the greedy LongBench run |
| DeepSeek QuALITY: alpha grid point at equal accuracy | 0.886 | 0.8861 | alpha=0.11; grid step of the paper unknown |
| DeepSeek LongBench: alpha grid point at equal accuracy | 0.861 | 0.8612 | alpha=0.12; grid step of the paper unknown |
| k3 effort max: D_v/D_t | 2.09 | 2.0954 | printed 2.09 = 628/300 of the rounded means; per-sample mean 2.095 |
| probe glm high: default bill | 0.548 | 0.5486 | product of the printed 0.543 x 1.010 |

Bootstrap interval bounds of LongBench rows use a tolerance of 0.004 (bill) / 0.08 points (accuracy): the original runs resampled LongBench strata in Python set order, which depends on hash randomisation; QuALITY intervals replay exactly (one stratum).

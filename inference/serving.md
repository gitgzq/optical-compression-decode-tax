# Serving the models

All runs used OpenAI-compatible `/v1/chat/completions` endpoints with the
model's reasoning parser enabled, so that the reasoning trace is returned in
`reasoning_content` (or `reasoning`) and `usage.completion_tokens` counts reasoning
plus answer. Replace the placeholders (`<MODEL_DIR>`, `<PORT>`, `<MASTER_ADDR>`,
...) with your own values. The clients accept several `--url` arguments and
spread requests round-robin over replicas.

Generation limit: 16,000 tokens (`max_tokens`). Seeds: `1000 * k + 7` for sample `k`.

## Kimi-K3 (SGLang, tensor parallel over 16 GPUs on two nodes)

```bash
# on each node, NODE_RANK = 0 / 1
python -m sglang.launch_server --model-path <MODEL_DIR>/Kimi-K3 --trust-remote-code \
  --tp-size 16 --ep-size 16 --nnodes 2 --node-rank $NODE_RANK --dist-init-addr <MASTER_ADDR>:<DIST_PORT> \
  --moe-runner-backend marlin --attention-backend flashmla --mem-fraction-static 0.85 --chunked-prefill-size 8192 \
  --reasoning-parser kimi_k3 --host 0.0.0.0 --port <PORT>
```

Sampling: greedy run (temperature 0) plus samples at temperature 0.8. Reasoning
effort: `chat_template_kwargs = {"thinking_effort": "low" | "high" | "max"}` (default max).

## DeepSeek-V4.1-Flash-1017 (vLLM 0.32, one 8-GPU replica per node)

```bash
docker run --rm --gpus all --network host --ipc host --shm-size 32g -v <MODEL_DIR>/DeepSeek-V4.1-Flash-1017:/model:ro \
  vllm/vllm-openai:v0.32.0 --model /model --served-model-name DeepSeek-V4.1-Flash-1017 --tensor-parallel-size 8 \
  --tokenizer-mode deepseek_v41 --reasoning-parser deepseek_v41 --mm-encoder-tp-mode data \
  --host 0.0.0.0 --port <PORT> --max-model-len 65536 --gpu-memory-utilization 0.90
```

`--max-model-len 196608` for the full-size sets and RULER. Sampling: temperature 1.0,
top-p 1.0, `chat_template_kwargs = {"thinking": true}`; effort via
`"reasoning_effort": 1..100` (default 75). If NCCL NVLS initialisation fails on
your machines, set `NCCL_NVLS_ENABLE=0`.

## Qwen3.8-27B (SGLang, data parallel)

```bash
SGLANG_MM_FEATURE_CACHE_MB=8192 sglang serve --model-path <MODEL_DIR>/Qwen3.8-27B --tp-size 1 --dp-size 8 \
  --mem-fraction-static 0.85 --reasoning-parser qwen3 --cuda-graph-backend-prefill disabled --host 0.0.0.0 --port <PORT>
```

Sampling: temperature 1.0, top-p 0.95, top-k 20. With many concurrent image
requests, give the multimodal feature cache enough memory; an undersized cache
(the default pool) made the server fall back to a slower path that crashed, and
was observed to mix up images between concurrent requests at high concurrency;
check a few OCR outputs before a large run.

## GLM-5.3-Flash (vLLM, tensor parallel 8)

```bash
NCCL_NVLS_ENABLE=0 vllm serve <MODEL_DIR>/GLM-5.3-Flash --served-model-name GLM-5.3-Flash --tensor-parallel-size 8 \
  --reasoning-parser glm45 --max-model-len 65536 --gpu-memory-utilization 0.90 --host 0.0.0.0 --port <PORT>
```

Sampling: temperature 1.0, top-p 0.95; effort via `chat_template_kwargs = {"reasoning_effort": "low" | "high"}` (default max).

## Glyph and GLM-4-9B-Chat-1M

Follow the official Glyph repository (rendering configuration, LongBench
pipeline and decoding: temperature 1e-4, top-p 1, top-k 1, repetition penalty
1.1, 8,192 output tokens).

## Server-side rendering (latency measurements)

For the latency table the rendering was moved into the server: the client
sends each page's laid-out lines and the server rasterises them with the same
renderer before the model's own image preprocessing, producing vision-encoder
inputs bit-identical to the PNG pipeline. These patches are specific to the
SGLang / vLLM versions used and are not part of this release; the PNG path in
`render/` and `inference/` yields the same model inputs.

"""Minimal resumable client for OpenAI-compatible /v1/chat/completions servers (SGLang, vLLM).

Every finished request is appended as one JSON line; on restart, keys already
present (without an "error" field) are skipped. Several server URLs can be
given; requests are spread round-robin (one replica per node in the paper).
Token counts are taken from the server's `usage` (prompt tokens include image
tokens; completion tokens include the reasoning).
"""
import base64, itertools, json, os, threading, time
from concurrent.futures import ThreadPoolExecutor, as_completed

import requests

# Sampling settings of the paper (Appendix A). Seeds: 1000*k + 7 for sample k.
MODELS = {
    "qwen": dict(temperature=1.0, top_p=0.95, top_k=20),
    "glm": dict(temperature=1.0, top_p=0.95),
    "kimi-k3": dict(temperature=0.8),                                  # greedy run: temperature 0, no seed
    "deepseek": dict(temperature=1.0, top_p=1.0, chat_template_kwargs={"thinking": True}),
}
MAX_TOKENS = 16000


def effort_kwargs(model, effort):
    """Serving-side reasoning effort (tab:effort): Kimi-K3 thinking_effort low/high/max; GLM reasoning_effort low/high; DeepSeek reasoning_effort 1-100."""
    if not effort:
        return {}
    if model == "kimi-k3":
        return {"chat_template_kwargs": {"thinking_effort": effort}}
    if model == "glm":
        return {"chat_template_kwargs": {"reasoning_effort": effort}}
    if model == "deepseek":
        return {"chat_template_kwargs": {"thinking": True, "reasoning_effort": int(effort)}}
    raise ValueError(model)


def image_part(path):
    return {"type": "image_url", "image_url": {"url": "data:image/png;base64," + base64.b64encode(open(path, "rb").read()).decode()}}


class Runner:
    def __init__(self, urls, model_name, out_path, key_fields, concurrency=32, timeout=7200, api_key=None):
        self.urls = itertools.cycle(urls); self.model = model_name; self.out = out_path; self.key_fields = key_fields
        self.conc = concurrency; self.timeout = timeout; self.lock = threading.Lock()
        self.headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}

    def done(self):
        d = set()
        if os.path.exists(self.out):
            for l in open(self.out):
                x = json.loads(l)
                if "error" not in x:
                    d.add(tuple(x[k] for k in self.key_fields))
        return d

    def _post(self, body):
        with self.lock:
            u = next(self.urls)
        err = None
        for att in range(6):
            try:
                r = requests.post(u.rstrip("/") + "/v1/chat/completions", json={"model": self.model} | body, headers=self.headers, timeout=self.timeout).json()
                if "choices" in r:
                    return r, None
                err = json.dumps(r)[:300]
            except Exception as e:   # server restarting, timeout, ...
                err = repr(e)[:300]
            time.sleep(30 if att < 3 else 120)
        return None, err

    def run(self, tasks, build, record):
        """tasks: list of dicts; build(task) -> request body (messages + sampling); record(task, response) -> output row."""
        todo = [t for t in tasks if tuple(t[k] for k in self.key_fields) not in self.done()]
        print(f"{len(todo)} requests to run ({len(tasks) - len(todo)} already done) -> {self.out}", flush=True)
        t0 = time.time(); n = 0
        with open(self.out, "a") as f, ThreadPoolExecutor(self.conc) as ex:
            futs = {ex.submit(self._post, build(t)): t for t in todo}
            for fu in as_completed(futs):
                t = futs[fu]; r, err = fu.result()
                row = record(t, r) if r is not None else {k: t[k] for k in self.key_fields} | {"error": err}
                with self.lock:
                    f.write(json.dumps(row, ensure_ascii=False) + "\n"); f.flush()
                n += 1
                if n % 50 == 0 or n == len(todo) or "error" in row:
                    el = time.time() - t0
                    print(f"[{n}/{len(todo)} {el / 3600:.2f}h ETA {el / n * (len(todo) - n) / 3600:.2f}h] {row.get('error', '')}", flush=True)


def message_fields(r):
    m = r["choices"][0]["message"]; u = r["usage"]
    return dict(prompt_tokens=u["prompt_tokens"], completion_tokens=u["completion_tokens"], content=(m.get("content") or ""),
                reasoning=m.get("reasoning_content") or m.get("reasoning") or "", finish=r["choices"][0].get("finish_reason"))

#!/usr/bin/env python3
"""A tiny stand-in for an OpenAI-compatible server, to dry-run the clients without a GPU.

  python inference/mock_server.py --port 30999 &
  python inference/run_quality.py --url http://127.0.0.1:30999 ...

It answers every request with a fixed reasoning trace and the answer "B", and
reports usage as (characters / 4) prompt tokens (each image counts 1,000) and
the length of its reply.
"""
import argparse, json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer


class H(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def do_GET(self):
        self.send_response(200); self.end_headers(); self.wfile.write(b'{"data": [{"id": "mock"}]}')

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        n = 0
        for m in body["messages"]:
            c = m["content"]
            if isinstance(c, str):
                n += len(c) // 4
            else:
                n += sum(1000 if p["type"] == "image_url" else len(p["text"]) // 4 for p in c)
        reasoning = "The question asks about the passage. Option B fits the evidence, so the answer is B."
        out = {"choices": [{"message": {"content": "B", "reasoning_content": reasoning}, "finish_reason": "stop"}],
               "usage": {"prompt_tokens": n, "completion_tokens": len(reasoning) // 4 + 1}}
        b = json.dumps(out).encode(); self.send_response(200); self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(b))); self.end_headers(); self.wfile.write(b)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--port", type=int, default=30999); a = ap.parse_args()
    ThreadingHTTPServer(("127.0.0.1", a.port), H).serve_forever()

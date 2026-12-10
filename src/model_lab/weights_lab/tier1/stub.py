from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

from model_lab.weights_lab.tier1.sampling import NEUTRAL_SAMPLERS

SAMPLER_KEYS = ("temperature", "top_p", "top_k", "min_p", "presence_penalty", "seed")
STUB_MODEL = "stub"
STUB_MODEL_FILE = "/stub/wl-stub.gguf"
CHAIN = ["penalties", "dry", "top_n_sigma", "top_k", "typ_p", "top_p", "min_p", "xtc"]


class StubServer:
    def __init__(self, answer: str = "stub answer", alias: str = "wl-stub") -> None:
        self.answer = answer
        self.alias = alias
        self.task = 0
        self.slot: dict[str, Any] = {"id": 0, "is_processing": False}
        self.lock = threading.Lock()
        self.httpd: ThreadingHTTPServer | None = None

    def reply(self, body: dict[str, Any]) -> dict[str, Any]:
        with self.lock:
            self.task += 1
            params = {k: body.get(k) for k in SAMPLER_KEYS}
            params["n_predict"] = body.get("max_tokens")
            params.update(NEUTRAL_SAMPLERS)
            params["samplers"] = [*CHAIN, "temperature"]
            self.slot = {
                "id": 0,
                "is_processing": False,
                "id_task": self.task,
                "params": params,
                "prompt": f"Reasoning effort is set to {body.get('reasoning_effort')}.",
            }
        message = {
            "role": "assistant",
            "content": self.answer,
            "reasoning_content": "stub " * 500,
        }
        return {
            "id": f"stub-{self.task}",
            "object": "chat.completion",
            "created": 0,
            "model": body.get("model"),
            "choices": [{"index": 0, "finish_reason": "stop", "message": message}],
            "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
            "timings": {"predicted_n": 1},
        }

    def handler(self) -> type[BaseHTTPRequestHandler]:
        stub = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, format: str, *args: Any) -> None:
                return

            def _json(self, obj: Any) -> None:
                raw = json.dumps(obj).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

            def do_GET(self) -> None:
                if self.path.startswith("/slots"):
                    self._json([stub.slot])
                elif self.path.startswith("/health"):
                    self._json({"status": "ok"})
                elif self.path.startswith("/props"):
                    self._json({"model_path": STUB_MODEL_FILE})
                else:
                    self._json(
                        {
                            "object": "list",
                            "data": [{"id": stub.alias, "object": "model"}],
                        }
                    )

            def do_POST(self) -> None:
                body = json.loads(
                    self.rfile.read(int(self.headers.get("Content-Length") or 0))
                )
                if self.path == "/apply-template":
                    effort = body.get("reasoning_effort", "high")
                    text = json.dumps(body.get("messages"))
                    self._json(
                        {"prompt": f"Reasoning effort is set to {effort}. {text}"}
                    )
                elif self.path == "/tokenize":
                    self._json({"tokens": list(range(len(body["content"]) // 8))})
                else:
                    self._json(stub.reply(body))

        return Handler

    def start(self, port: int = 0) -> int:
        self.httpd = ThreadingHTTPServer(("127.0.0.1", port), self.handler())
        self.httpd.daemon_threads = True
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()
        return int(self.httpd.server_address[1])

    def stop(self) -> None:
        if self.httpd is not None:
            self.httpd.shutdown()
            self.httpd.server_close()

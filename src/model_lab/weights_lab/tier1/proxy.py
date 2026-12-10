from __future__ import annotations

import hashlib
import http.client
import json
import threading
import time
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from model_lab.weights_lab.tier1.sampling import (
    NEUTRAL_SAMPLERS,
    Check,
    Sampling,
    failures,
    prompt_effort,
    request_checks,
    server_checks,
)

TEMPLATE_SLACK = 128
SLOTS_PROMPT_HINT = (
    "the rendered prompt (start the server with LLAMA_SERVER_SLOTS_DEBUG=1)"
)
UPSTREAM_TIMEOUT = 6 * 3600.0


class UpstreamError(RuntimeError):
    pass


@dataclass
class Upstream:
    host: str
    port: int

    def call(
        self, method: str, path: str, body: Mapping[str, Any] | None = None
    ) -> tuple[int, bytes]:
        conn = http.client.HTTPConnection(
            self.host, self.port, timeout=UPSTREAM_TIMEOUT
        )
        try:
            data = None if body is None else json.dumps(body).encode()
            headers = {"Content-Type": "application/json"} if data is not None else {}
            conn.request(method, path, body=data, headers=headers)
            resp = conn.getresponse()
            return resp.status, resp.read()
        finally:
            conn.close()

    def json(
        self, method: str, path: str, body: Mapping[str, Any] | None = None
    ) -> Any:
        status, raw = self.call(method, path, body)
        if status != 200:
            raise UpstreamError(f"{method} {path} -> {status}: {raw[:300]!r}")
        return json.loads(raw)


def prompt_key(body: Mapping[str, Any]) -> str:
    keep = {k: body.get(k) for k in ("messages", "tools", "tool_choice") if k in body}
    return hashlib.sha256(json.dumps(keep, sort_keys=True).encode()).hexdigest()


def derive_seed(run_seed: int, key: str, occurrence: int) -> int:
    digest = hashlib.sha256(f"{run_seed}:{key}:{occurrence}".encode()).digest()
    return int.from_bytes(digest[:4], "big") & 0x7FFFFFFF


def template_body(body: Mapping[str, Any]) -> dict[str, Any]:
    keys = (
        "messages",
        "tools",
        "tool_choice",
        "reasoning_effort",
        "chat_template_kwargs",
    )
    return {k: body[k] for k in keys if k in body}


def reasoning_text(message: Mapping[str, Any]) -> str:
    value = message.get("reasoning_content") or message.get("reasoning") or ""
    return value if isinstance(value, str) else ""


@dataclass
class Policy:
    sampling: Sampling
    ctx_size: int
    answer_reserve: int
    run_seed: int

    def expected_for(self, prompt_tokens: int) -> Sampling:
        return self.sampling.capped(
            self.ctx_size, prompt_tokens + TEMPLATE_SLACK, self.answer_reserve
        )


@dataclass
class Recorder:
    path: Path
    lock: threading.Lock = field(default_factory=threading.Lock)
    mismatches: int = 0
    calls: int = 0

    def write(self, record: Mapping[str, Any]) -> None:
        line = json.dumps(record, sort_keys=True)
        with self.lock, open(self.path, "a") as f:
            f.write(line + "\n")
            f.flush()


def _checks_json(checks: Sequence[Check]) -> list[dict[str, Any]]:
    return [
        {"field": c.field, "expected": c.expected, "actual": c.actual, "ok": c.ok}
        for c in checks
    ]


class Proxy:
    def __init__(
        self, upstream: Upstream, policy: Policy, recorder: Recorder, tag: str
    ) -> None:
        self.upstream = upstream
        self.policy = policy
        self.recorder = recorder
        self.tag = tag
        self.occurrences: Counter[str] = Counter()
        self.serial = threading.Lock()
        self.last_task: int | None = None

    def complete(self, body: dict[str, Any]) -> tuple[int, bytes]:
        if body.get("stream"):
            return 501, b'{"error": "the tier-1 proxy does not stream"}'
        req = request_checks(self.policy.sampling, body)
        bad = failures(req)
        if bad:
            self.recorder.mismatches += 1
            self.recorder.write(
                {
                    "tag": self.tag,
                    "kind": "rejected",
                    "request_checks": _checks_json(req),
                }
            )
            msg = "; ".join(
                f"{c.field}: sent {c.actual!r}, want {c.expected!r}" for c in bad
            )
            return 400, json.dumps({"error": f"sampler mismatch: {msg}"}).encode()
        with self.serial:
            return self._forward(body, req)

    def _forward(self, body: dict[str, Any], req: list[Check]) -> tuple[int, bytes]:
        key = prompt_key(body)
        occurrence = self.occurrences[key]
        self.occurrences[key] += 1
        rendered = self.upstream.json("POST", "/apply-template", template_body(body))
        prompt = rendered.get("prompt", "")
        n_prompt = len(
            self.upstream.json("POST", "/tokenize", {"content": prompt})["tokens"]
        )
        expected = self.policy.expected_for(n_prompt)
        seed = derive_seed(self.policy.run_seed, key, occurrence)
        sent = {
            **body,
            "max_tokens": expected.max_tokens,
            "reasoning_budget_tokens": expected.reasoning_budget,
            "seed": seed,
        }
        sent.pop("n_predict", None)
        t0 = time.time()
        status, raw = self.upstream.call("POST", "/v1/chat/completions", sent)
        wall = time.time() - t0
        record: dict[str, Any] = {
            "tag": self.tag,
            "kind": "call",
            "t_start": t0,
            "wall_s": wall,
            "status": status,
            "prompt_sha256": key,
            "occurrence": occurrence,
            "seed": seed,
            "prompt_tokens_template": n_prompt,
            "prompt_effort": prompt_effort(prompt),
            "client": {k: body.get(k) for k in (*Sampling().body().keys(), "seed")},
            "sent": {k: sent.get(k) for k in (*Sampling().body().keys(), "seed")},
            "request_checks": _checks_json(req),
        }
        if status == 200:
            resp = json.loads(raw)
            slots = self.upstream.json("GET", "/slots")
            done = [s for s in slots if not s.get("is_processing") and "params" in s]
            slot = max(done, key=lambda s: int(s.get("id_task", -1)), default=None)
            checks: list[Check] = []
            if slot is None:
                checks.append(Check("slots", "a finished slot", None))
            else:
                if "prompt" not in slot:
                    checks.append(Check("slots.prompt", SLOTS_PROMPT_HINT, None))
                task = int(slot.get("id_task", -1))
                if self.last_task is not None and task <= self.last_task:
                    checks.append(Check("slots.id_task", f"> {self.last_task}", task))
                self.last_task = task
                checks += server_checks(
                    expected, slot["params"], slot.get("prompt"), seed
                )
                record["slot"] = {
                    "id_task": task,
                    "params": {
                        k: slot["params"].get(k)
                        for k in (
                            "temperature",
                            "top_p",
                            "top_k",
                            "min_p",
                            "presence_penalty",
                            "n_predict",
                            "seed",
                            "samplers",
                            "reasoning_format",
                            *NEUTRAL_SAMPLERS,
                        )
                    },
                    "prompt_effort": prompt_effort(slot.get("prompt") or ""),
                }
            if failures(checks):
                self.recorder.mismatches += 1
            choice = (resp.get("choices") or [{}])[0]
            message = choice.get("message") or {}
            record.update(
                server_checks=_checks_json(checks),
                finish_reason=choice.get("finish_reason"),
                usage=resp.get("usage"),
                timings=resp.get("timings"),
                reasoning_chars=len(reasoning_text(message)),
                content_chars=len(message.get("content") or ""),
                tool_calls=len(message.get("tool_calls") or []),
                response=resp,
            )
        else:
            record["error"] = raw[:2000].decode(errors="replace")
        self.recorder.calls += 1
        self.recorder.write(record)
        return status, raw


def make_handler(proxy: Proxy) -> type[BaseHTTPRequestHandler]:
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format: str, *args: Any) -> None:
            return

        def _send(self, status: int, raw: bytes) -> None:
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self) -> None:
            try:
                status, raw = proxy.upstream.call("GET", self.path)
            except OSError as e:
                status, raw = 502, json.dumps({"error": str(e)}).encode()
            self._send(status, raw)

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length") or 0)
            raw = self.rfile.read(length)
            path = self.path.split("?")[0].rstrip("/")
            try:
                if path.endswith("/chat/completions"):
                    status, out = proxy.complete(json.loads(raw))
                else:
                    status, out = (
                        404,
                        b'{"error": "only chat completions pass the proxy"}',
                    )
            except (OSError, UpstreamError, ValueError) as e:
                status, out = 502, json.dumps({"error": f"proxy: {e}"}).encode()
                proxy.recorder.write(
                    {"tag": proxy.tag, "kind": "error", "error": str(e)}
                )
            self._send(status, out)

    return Handler


def serve(proxy: Proxy, port: int) -> ThreadingHTTPServer:
    server = ThreadingHTTPServer(("127.0.0.1", port), make_handler(proxy))
    server.daemon_threads = True
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server

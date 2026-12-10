from __future__ import annotations

import json
import socket
import threading
import urllib.error
import urllib.request
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import pytest

from model_lab.weights_lab.tier1.proxy import (
    Policy,
    Proxy,
    Recorder,
    Upstream,
    derive_seed,
    prompt_key,
    serve,
)
from model_lab.weights_lab.tier1.sampling import (
    NEUTRAL_SAMPLERS,
    SERVER_FIELDS,
    Sampling,
    failures,
    server_checks,
)


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


class FakeServer:
    def __init__(self, drop: tuple[str, ...] = (), prompt_tokens: int = 1000) -> None:
        self.drop = drop
        self.prompt_tokens = prompt_tokens
        self.received: list[dict[str, Any]] = []
        self.task = 0
        self.slot: dict[str, Any] = {"id": 0, "is_processing": False}

    def handler(self) -> type[BaseHTTPRequestHandler]:
        fake = self

        class H(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: Any) -> None:
                return

            def _json(self, obj: Any) -> None:
                raw = json.dumps(obj).encode()
                self.send_response(200)
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

            def do_GET(self) -> None:
                if self.path == "/slots":
                    self._json([fake.slot])
                else:
                    self._json({"data": [{"id": "m"}]})

            def do_POST(self) -> None:
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                if self.path == "/apply-template":
                    effort = body.get("reasoning_effort", "high")
                    self._json({"prompt": f"Reasoning effort is set to {effort}. hi"})
                elif self.path == "/tokenize":
                    self._json({"tokens": list(range(fake.prompt_tokens))})
                else:
                    fake.received.append(body)
                    fake.task += 1
                    params = {
                        k: body.get(k)
                        for k in (
                            "temperature",
                            "top_p",
                            "top_k",
                            "min_p",
                            "presence_penalty",
                            "seed",
                        )
                        if k not in fake.drop
                    }
                    params["n_predict"] = body["max_tokens"]
                    params.update(
                        {
                            k: v
                            for k, v in NEUTRAL_SAMPLERS.items()
                            if k not in fake.drop
                        }
                    )
                    params["samplers"] = ["top_k", "top_p", "min_p", "temperature"]
                    fake.slot = {
                        "id": 0,
                        "is_processing": False,
                        "id_task": fake.task,
                        "params": params,
                        "prompt": "Reasoning effort is set to "
                        f"{body.get('reasoning_effort')}. hi",
                    }
                    self._json(
                        {
                            "choices": [
                                {
                                    "finish_reason": "stop",
                                    "message": {
                                        "content": "ANSWER: A",
                                        "reasoning_content": "x" * 2500,
                                    },
                                }
                            ],
                            "usage": {"completion_tokens": 700, "prompt_tokens": 1000},
                            "timings": {"predicted_n": 700},
                        }
                    )

        return H


@pytest.fixture
def stack(
    tmp_path: Path, request: pytest.FixtureRequest
) -> Iterator[tuple[FakeServer, int, Recorder]]:
    drop = getattr(request, "param", ())
    fake = FakeServer(drop=drop)
    up_port = free_port()
    upstream = ThreadingHTTPServer(("127.0.0.1", up_port), fake.handler())
    threading.Thread(target=upstream.serve_forever, daemon=True).start()
    policy = Policy(Sampling(), ctx_size=282_624, answer_reserve=16_384, run_seed=7)
    rec = Recorder(tmp_path / "calls.jsonl")
    port = free_port()
    proxy = serve(Proxy(Upstream("127.0.0.1", up_port), policy, rec, "t"), port)
    yield fake, port, rec
    proxy.shutdown()
    upstream.shutdown()


def post(port: int, body: dict[str, Any]) -> tuple[int, dict[str, Any]]:
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/v1/chat/completions",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(req, timeout=10) as r:
            return r.status, json.loads(r.read())
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read())


def card_body(**over: Any) -> dict[str, Any]:
    return {"messages": [{"role": "user", "content": "q"}], **Sampling().body(), **over}


def records(rec: Recorder) -> list[dict[str, Any]]:
    return [json.loads(line) for line in rec.path.read_text().splitlines()]


def test_proxy_caps_seeds_and_verifies(stack: tuple[FakeServer, int, Recorder]) -> None:
    fake, port, rec = stack
    status, resp = post(port, card_body())
    assert status == 200
    assert resp["choices"][0]["message"]["content"] == "ANSWER: A"
    sent = fake.received[0]
    room = 282_624 - 1000 - 128
    assert sent["max_tokens"] == room
    assert sent["reasoning_budget_tokens"] == min(262_144, room - 16_384)
    assert sent["seed"] == derive_seed(7, prompt_key(card_body()), 0)
    (call,) = records(rec)
    assert all(c["ok"] for c in call["server_checks"])
    assert call["reasoning_chars"] == 2500
    assert call["prompt_effort"] == "high"
    assert rec.mismatches == 0


def test_repeats_get_distinct_seeds(stack: tuple[FakeServer, int, Recorder]) -> None:
    fake, port, _ = stack
    post(port, card_body())
    post(port, card_body())
    assert fake.received[0]["seed"] != fake.received[1]["seed"]


def test_client_mismatch_is_rejected_before_the_server(
    stack: tuple[FakeServer, int, Recorder],
) -> None:
    fake, port, rec = stack
    status, resp = post(port, card_body(top_k=40))
    assert status == 400
    assert "top_k" in resp["error"]
    assert fake.received == []
    assert rec.mismatches == 1


def test_missing_client_field_is_rejected(
    stack: tuple[FakeServer, int, Recorder],
) -> None:
    _, port, _ = stack
    body = card_body()
    del body["min_p"]
    status, _ = post(port, body)
    assert status == 400


@pytest.mark.parametrize("stack", [("top_k",)], indirect=True)
def test_server_echo_mismatch_is_flagged(
    stack: tuple[FakeServer, int, Recorder],
) -> None:
    _, port, rec = stack
    status, _ = post(port, card_body())
    assert status == 200
    (call,) = records(rec)
    bad = [c["field"] for c in call["server_checks"] if not c["ok"]]
    assert bad == ["top_k"]
    assert rec.mismatches == 1


@pytest.mark.parametrize("stack", [("mirostat",)], indirect=True)
def test_unechoed_neutral_sampler_is_flagged(
    stack: tuple[FakeServer, int, Recorder],
) -> None:
    _, port, rec = stack
    post(port, card_body())
    (call,) = records(rec)
    assert [c["field"] for c in call["server_checks"] if not c["ok"]] == ["mirostat"]


def test_extra_active_sampler_is_flagged() -> None:
    params = {
        **{f: getattr(Sampling(), f) for f in SERVER_FIELDS},
        **NEUTRAL_SAMPLERS,
        "n_predict": Sampling().max_tokens,
        "samplers": [
            "penalties",
            "top_k",
            "top_p",
            "min_p",
            "adaptive_p",
            "temperature",
        ],
    }
    prompt = "Reasoning effort is set to high."
    bad = [c.field for c in failures(server_checks(Sampling(), params, prompt))]
    assert bad == ["samplers"]


def test_stream_is_refused(stack: tuple[FakeServer, int, Recorder]) -> None:
    _, port, _ = stack
    status, _ = post(port, card_body(stream=True))
    assert status == 501


def test_effort_mismatch_is_caught() -> None:
    policy = Policy(Sampling(reasoning_effort="xhigh"), 282_624, 16_384, 1)
    assert policy.expected_for(10).reasoning_effort == "xhigh"


def test_cap_refuses_prompt_past_reserve() -> None:
    with pytest.raises(ValueError):
        Sampling().capped(ctx_size=1000, prompt_tokens=900, answer_reserve=200)


def test_upstream_failure_is_recorded(tmp_path: Path) -> None:
    policy = Policy(Sampling(), ctx_size=282_624, answer_reserve=16_384, run_seed=7)
    rec = Recorder(tmp_path / "calls.jsonl")
    port = free_port()
    proxy = serve(Proxy(Upstream("127.0.0.1", free_port()), policy, rec, "t"), port)
    try:
        status, resp = post(port, card_body())
    finally:
        proxy.shutdown()
    assert status == 502
    (err,) = records(rec)
    assert err["kind"] == "error"
    assert err["error"] in resp["error"]

"""Builds the 26B chain-of-thought judge used by grade_answer for free-text (realism)
answers.

Wiring confirmed empirically 2026-06-01 (see
docs/design/specs/2026-06-01-realism-grading-judge-design.md):
the 26B's CoT lands in a separate reasoning_content channel, so `content` is the clean
'VERDICT: YES/NO'; enable_thinking is the same chat_template_kwargs knob mapreduce.py
use with False. max_tokens=2048 holds reasoning + verdict (probe used 254,
finish=stop)."""

import os
import time
from collections.abc import Mapping, Sequence
from typing import Protocol

import httpx
from openai import OpenAI
from openai.types.chat import ChatCompletionMessageParam

from model_lab.rlm.grading_judge import judge as _judge

JUDGE_MODEL = "google/gemma-4-26b-a4b"
_EXTRA_BODY = {"chat_template_kwargs": {"enable_thinking": True}}


def ensure_loaded(
    base_url: str, model: str = JUDGE_MODEL, timeout: float = 300.0
) -> None:
    """POST /models/load and poll a tiny chat until it returns 200 (cold load ~150s)."""
    root = base_url.rstrip("/")
    if root.endswith("/v1"):
        root = root[:-3]
    try:
        resp = httpx.post(f"{root}/models/load", json={"model": model}, timeout=60.0)
        if resp.status_code >= 400:
            # Non-2xx is not fatal: the model may already be loaded (redundant load on a
            # re-run), or the id may be wrong - the poll loop below is the real
            # readiness gate and will time out with a clear error if the model never
            # serves.
            print(
                f"[judge_client] /models/load returned {resp.status_code}: "
                f"{resp.text[:200]} (continuing to poll)"
            )
    except httpx.HTTPError as e:
        print(f"[judge_client] /models/load request failed: {e} (continuing to poll)")
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            r = httpx.post(
                f"{root}/v1/chat/completions",
                json={
                    "model": model,
                    "messages": [{"role": "user", "content": "hi"}],
                    "max_tokens": 4,
                },
                timeout=30.0,
            )
            if r.status_code == 200:
                return
        except httpx.HTTPError:
            pass
        time.sleep(4)
    raise TimeoutError(f"judge model {model} did not become ready within {timeout}s")


class _Message(Protocol):
    @property
    def content(self) -> str | None: ...


class _Choice(Protocol):
    @property
    def message(self) -> _Message: ...


class _Completion(Protocol):
    @property
    def choices(self) -> Sequence[_Choice]: ...


class _Completions(Protocol):
    def create(
        self,
        *,
        model: str,
        messages: list[ChatCompletionMessageParam],
        max_tokens: int,
        temperature: float,
        extra_body: Mapping[str, object],
    ) -> _Completion: ...


class _Chat(Protocol):
    @property
    def completions(self) -> _Completions: ...


class JudgeClient(Protocol):
    @property
    def chat(self) -> _Chat: ...


class JudgeFn(Protocol):
    def __call__(self, query: str, expected: str, answer: str) -> bool | None: ...


def make_judge_fn(
    base_url: str | None = None,
    model: str = JUDGE_MODEL,
    wait_for_load: bool = True,
    client: JudgeClient | None = None,
) -> JudgeFn:
    """Return judge_fn(query, expected, answer) -> bool|None backed by the 26B CoT
    judge. Pass `client` (an OpenAI-like object) to inject a fake in tests; pass
    wait_for_load=False to skip the model-load wait."""
    base_url = base_url or os.getenv("TEACHER_BASE_URL") or "http://localhost:8080/v1"
    if wait_for_load and client is None:
        ensure_loaded(base_url, model)
    if client is None:
        client = OpenAI(base_url=base_url, api_key=os.getenv("OPENAI_API_KEY", "x"))

    def complete(prompt: str) -> str:
        resp = client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": prompt}],
            max_tokens=2048,
            temperature=0,
            extra_body=_EXTRA_BODY,
        )
        return resp.choices[0].message.content or ""

    def judge_fn(query: str, expected: str, answer: str) -> bool | None:
        return _judge(query, expected, answer, complete)

    return judge_fn

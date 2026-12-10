from __future__ import annotations

import hashlib
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from typing import Any


@dataclass(frozen=True)
class RequestTimings:
    prompt_n: int
    prompt_ms: float
    predicted_n: int
    predicted_ms: float
    draft_n: int | None
    draft_n_accepted: int | None
    cache_n: int | None
    finish_reason: str | None
    content_hash: str | None

    @classmethod
    def from_response(cls, resp: Mapping[str, Any]) -> RequestTimings:
        if "timings" not in resp:
            raise ValueError(f"response has no timings: {sorted(resp)}")
        t = resp["timings"]
        choice = (resp.get("choices") or [{}])[0]
        message = choice.get("message") or {}
        body = (
            (message.get("reasoning_content") or "")
            + "|"
            + (message.get("content") or "")
        )
        return cls(
            prompt_n=int(t["prompt_n"]),
            prompt_ms=float(t["prompt_ms"]),
            predicted_n=int(t["predicted_n"]),
            predicted_ms=float(t["predicted_ms"]),
            draft_n=int(t["draft_n"]) if "draft_n" in t else None,
            draft_n_accepted=int(t["draft_n_accepted"])
            if "draft_n_accepted" in t
            else None,
            cache_n=int(t["cache_n"]) if "cache_n" in t else None,
            finish_reason=choice.get("finish_reason"),
            content_hash=hashlib.sha256(body.encode()).hexdigest()[:12]
            if message
            else None,
        )

    @property
    def spec_cycles(self) -> int:
        accepted = self.draft_n_accepted or 0
        return self.predicted_n - 1 - accepted

    @property
    def mean_len(self) -> float:
        if not self.draft_n or self.spec_cycles <= 0:
            return 1.0
        return (self.predicted_n - 1) / self.spec_cycles

    @property
    def ms_per_token(self) -> float:
        return self.predicted_ms / self.predicted_n

    def metrics(self) -> dict[str, float]:
        out = {
            "pp_tps": 1000.0 * self.prompt_n / self.prompt_ms,
            "tg_tps": 1000.0 * self.predicted_n / self.predicted_ms,
            "ms_per_token": self.ms_per_token,
            "ms_per_cycle": self.ms_per_token * self.mean_len,
            "mean_len": self.mean_len,
        }
        if self.draft_n:
            out["acceptance"] = (self.draft_n_accepted or 0) / self.draft_n
        return out

    def as_dict(self) -> dict[str, Any]:
        return {**asdict(self), "metrics": self.metrics()}

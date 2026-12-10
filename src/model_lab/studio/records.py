from __future__ import annotations

import json
from typing import Any

FIELD_CAP = 65536


def parse_line(raw: bytes) -> dict[str, Any] | None:
    try:
        rec = json.loads(raw)
    except (json.JSONDecodeError, UnicodeDecodeError):
        return None
    return rec if isinstance(rec, dict) else None


def detect_dialect(first: dict[str, Any] | None) -> str:
    if first is None:
        return "generic"
    if first.get("type") in ("metadata", "iteration"):
        return "raw_trajectory"
    if {"prompt", "completion", "label"} <= first.keys():
        return "kto"
    if "messages" in first:
        return "sft_messages"
    return "generic"


def _first_content(msgs: Any) -> str:
    if isinstance(msgs, list):
        for m in msgs:
            if isinstance(m, dict) and m.get("role") != "system":
                return str(m.get("content", ""))[:160]
    return ""


def summarize(index: int, raw: bytes, dialect: str) -> dict[str, Any]:
    out: dict[str, Any] = {"index": index, "bytes": len(raw)}
    rec = parse_line(raw)
    if rec is None:
        out["parse_error"] = True
        out["summary"] = raw[:160].decode("utf-8", "replace")
        return out
    if dialect == "raw_trajectory":
        if rec.get("type") == "metadata":
            out["summary"] = f"metadata: {rec.get('root_model', '?')}"
        else:
            out["iteration"] = rec.get("iteration")
            out["iteration_time"] = rec.get("iteration_time")
            prompt = rec.get("prompt")
            out["prompt_len"] = len(prompt) if isinstance(prompt, list) else None
            out["final"] = rec.get("final_answer") is not None
            out["summary"] = (
                f"iter {rec.get('iteration')}: {str(rec.get('response', ''))[:120]}"
            )
    elif dialect == "kto":
        out["label"] = bool(rec.get("label"))
        out["summary"] = _first_content(rec.get("prompt"))
    elif dialect == "sft_messages":
        out["summary"] = _first_content(rec.get("messages"))
    else:
        out["summary"] = raw[:160].decode("utf-8", "replace")
    return out


def _esc(key: str) -> str:
    return key.replace("~", "~0").replace("/", "~1")


def cap_fields(obj: Any, cap: int = FIELD_CAP, pointer: str = "") -> Any:
    if isinstance(obj, str) and len(obj) > cap:
        return {
            "__truncated__": True,
            "pointer": pointer,
            "total": len(obj),
            "preview": obj[:cap],
        }
    if isinstance(obj, dict):
        return {k: cap_fields(v, cap, f"{pointer}/{_esc(k)}") for k, v in obj.items()}
    if isinstance(obj, list):
        return [cap_fields(v, cap, f"{pointer}/{i}") for i, v in enumerate(obj)]
    return obj


def resolve_pointer(obj: Any, pointer: str) -> Any:
    if pointer == "":
        return obj
    if not pointer.startswith("/"):
        raise ValueError("bad pointer")
    for part in pointer[1:].split("/"):
        key = part.replace("~1", "/").replace("~0", "~")
        obj = obj[int(key)] if isinstance(obj, list) else obj[key]
    return obj

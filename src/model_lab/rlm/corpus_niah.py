"""Runtime + scoring for corpus-NIAH tasks (see make_corpus_niah_tasks.py).

Builds the prehend custom_tools (access-tracked docs, manifest, and a find()/grep)
for a task's offloaded corpus - mirroring the kb-librarian librarian's run_ask -
under three A/B arms, and scores each run on the 3-way outcome + grounding flag.

Arms:
  find_off       - docs + manifest only (no find). Reproduces the failure surface.
  baseline       - docs + manifest + find, generic instruction (find exists).
  steer_fewshot  - same tools + a briefing that instructs find()-per-code with a
                   worked example.

Outcome (per task, infra excluded by the caller):
  grounded_correct       - answer matches the source label AND the needle's part was
                           read
  honest_refusal         - model said it couldn't find it (safe floor)
  confabulated_or_wrong  - any other answered case (wrong, or
                           right-but-ungrounded)
"""

import re
from collections.abc import Mapping, Sequence
from typing import Any, Protocol, overload

from model_lab.rlm.grading import grade

ARMS = ("find_off", "baseline", "steer_fewshot")

# Refusal detector (compact form of scripts/kb_ask_eval._GIVE_UP; the librarian's
# ungrounded guard emits exactly the first phrase).
_REFUSAL = re.compile(
    r"no\s+information\s+was\s+found"
    r"|(?:context|documents?|library|corpus|code\s+set|table|materials?)\s+"
    r"(?:do(?:es)?\s+not|don'?t|doesn'?t)\s+"
    r"(?:contain|cover|include|mention|have|list|specify)"
    r"|cannot\s+be\s+determined\s+from"
    r"|could\s+not\s+(?:find|locate)\b"
    r"|no\s+(?:matching\s+)?(?:code|row|entry|record)\s+(?:was\s+)?found",
    re.I,
)


class TrackedDocs(dict[str, str]):
    """doc id -> text that records key access in order (the grounding ground truth).
    Records docs[id] and docs.get(id); items()/values()/iteration do not record."""

    def __init__(self, data: Mapping[str, str]) -> None:
        super().__init__(data)
        self.accessed: list[str] = []

    def _record(self, key: str) -> None:
        if key not in self.accessed:
            self.accessed.append(key)

    def __getitem__(self, key: str) -> str:
        v = super().__getitem__(key)
        self._record(key)
        return v

    @overload
    def get(self, key: str, default: None = None) -> str | None: ...
    @overload
    def get(self, key: str, default: str) -> str: ...
    @overload
    def get[T](self, key: str, default: T) -> str | T: ...

    def get[T](self, key: str, default: T | None = None) -> str | T | None:
        if key in self:
            self._record(key)
        return super().get(key, default)


_TABLE_SEPARATOR = re.compile(r"^\s*\|(\s*:?-{3,}:?\s*\|)+\s*$")


def _table_header(body: str) -> str | None:
    """First markdown table header line (the row above a |---|---| separator).
    Carried on every find() row so a model answering from a snippet can align
    columns - without it, Classification asks got the Grouping/Type cell
    (2026-07-08 guards A/B: 12/13 residual fails)."""
    lines = body.splitlines()
    for i, line in enumerate(lines[:-1]):
        if line.lstrip().startswith("|") and _TABLE_SEPARATOR.match(lines[i + 1]):
            return line.strip()
    return None


def _snippets(body: str, terms: list[str], limit: int) -> list[str]:
    out = []
    for n, line in enumerate(body.splitlines(), 1):
        low = line.lower()
        if any(t in low for t in terms):
            s = line.strip()
            out.append(f"{n}: {s[:200] + '...' if len(s) > 200 else s}")
            if len(out) >= limit:
                break
    return out


class FindFn(Protocol):
    def __call__(
        self, query: str, limit: int | None = None
    ) -> list[dict[str, Any]]: ...


def build_find(
    manifest: Sequence[Mapping[str, Any]],
    docs: TrackedDocs,
    *,
    default_limit: int = 8,
    snippet_lines: int = 3,
) -> FindFn:
    """Literal grep over doc bodies; records surfaced ids as read so a citation /
    the grounding flag reflect the retrieval."""
    titles = {r["id"]: r.get("title", "") for r in manifest}

    def find(query: str, limit: int | None = None) -> list[dict[str, Any]]:
        terms = [t for t in str(query).lower().split() if t]
        if not terms:
            return []
        scored = []
        for rid, body in dict.items(docs):  # non-recording iteration
            hay = body.lower()
            matched = [t for t in terms if t in hay]
            if not matched:
                continue
            hits = sum(hay.count(t) for t in matched)
            scored.append((hits, rid, body, matched))
        scored.sort(key=lambda s: (-s[0], s[1]))
        rows = []
        for hits, rid, body, matched in scored[: (limit or default_limit)]:
            docs[rid]  # record access
            rows.append(
                {
                    "id": rid,
                    "title": titles.get(rid, ""),
                    "hits": hits,
                    "terms": matched,
                    "header": _table_header(body),
                    "snippets": _snippets(body, terms, snippet_lines),
                }
            )
        return rows

    return find


def _catalog(manifest: Sequence[Mapping[str, Any]]) -> str:
    return "\n".join(
        f"[{r['id']}] {r.get('title', '')} ({r.get('char_count', '?')} chars): "
        f"{r.get('summary', '')}"
        for r in manifest
    )


_BASE = (
    "You are a research librarian over an OFFLOADED corpus in your REPL:\n"
    "- manifest: list of {{id, title, summary, char_count}} - the catalog.\n"
    "- docs: dict id -> full text. Read docs[id] for a promising id.\n"
    "{tools}\n"
    "A long document is split into dotted parts (300.1, 300.2, ...); they are one\n"
    "document. Part summaries describe only the FIRST entries, so they will NOT tell\n"
    "you which part holds a specific code.\n{strategy}\n"
    "Answer ONLY from the corpus. If the code is not in the corpus, say exactly:\n"
    '"No information was found in the provided documents."\n\n'
    "Catalog:\n{catalog}\n"
)

_TOOLS_FIND = (
    "- find(query, limit=8): literal grep over EVERY doc body -> [{id, title, hits, "
    "terms, header, snippets}]. `header` is that doc's table header row - align a "
    "snippet's cells against it to pick the right column.\n"
)
_TOOLS_NONE = ""

_STRAT_FINDOFF = "Pick the relevant document ids from the manifest and read docs[id]."
_STRAT_BASELINE = (
    "Use find() when the manifest summaries don't tell you where something is."
)
_STRAT_STEER = (
    "To answer a question about a SPECIFIC code, do NOT triage by summary and do NOT\n"
    "answer from memory. Call find('<the code>') to locate the exact row, then read\n"
    "that part with docs[id] and report the Classification column verbatim.\n"
    "Example: for code 123A4567B -> find('123A4567B') returns its row in part 300.5;\n"
    "read docs['300.5'], find the matching row, and report its Classification."
)


def render_briefing(manifest: Sequence[Mapping[str, Any]], arm: str) -> str:
    if arm not in ARMS:
        raise ValueError(f"unknown arm {arm!r}; expected one of {ARMS}")
    tools = _TOOLS_NONE if arm == "find_off" else _TOOLS_FIND
    strategy = {
        "find_off": _STRAT_FINDOFF,
        "baseline": _STRAT_BASELINE,
        "steer_fewshot": _STRAT_STEER,
    }[arm]
    return _BASE.format(tools=tools, strategy=strategy, catalog=_catalog(manifest))


def build_corpus_tools(
    corpus: Mapping[str, Any], arm: str
) -> tuple[dict[str, dict[str, Any]], list[str], str]:
    """Return (custom_tools, accessed_list, briefing) for the prehend Harness/SRLM.
    accessed_list is the live list TrackedDocs appends to - read it after the run
    for the grounding flag."""
    docs = TrackedDocs(corpus["docs"])
    manifest = corpus["manifest"]
    tools = {
        "docs": {"tool": docs, "description": "dict: doc id -> full text"},
        "manifest": {
            "tool": manifest,
            "description": "catalog: id, title, summary, char_count",
        },
    }
    if arm != "find_off":
        tools["find"] = {
            "tool": build_find(manifest, docs),
            "description": "find(query, limit=8) -> corpus rows matching literal terms "
            "[{id, title, hits, terms, header, snippets}]; for exact "
            "codes/strings. Align snippet cells against `header` to "
            "pick the right column.",
        }
    return tools, docs.accessed, render_briefing(manifest, arm)


def score_outcome(
    task: Mapping[str, Any], response: str | None, accessed: list[str]
) -> dict[str, Any]:
    """3-way outcome + grounding flag. Caller marks infra failures separately."""
    needle = task["needle"]
    grounded = needle["part_id"] in set(accessed)
    correct = bool(grade(task["expected_answer"], response))
    refused = bool(_REFUSAL.search(response or ""))
    if refused:
        outcome = "honest_refusal"
    elif correct and grounded:
        outcome = "grounded_correct"
    else:
        outcome = "confabulated_or_wrong"
    return {
        "outcome": outcome,
        "correct": correct,
        "grounded": grounded,
        "refused": refused,
    }

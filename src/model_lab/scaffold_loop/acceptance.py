"""Pure gate logic for the scaffold-optimization loop.

decide() is the AutoMem-style acceptance rule over two kb_ask_eval result
dicts (aggregate rates + rows): the primary metric must STRICTLY improve,
guarded by floors so a revision cannot buy ground-cite with refusals or
non-answers. Everything here is pure; the campaign driver owns all I/O.
"""

from dataclasses import dataclass
from typing import Any

PRIMARY = "ground_cite_pct"
# metric key in the aggregate -> row key its denominator is counted from
# (refusal_correct is None on covered rows, so its denominator is uncovered only;
# gold_recall is None on uncovered rows, so its denominator is covered only).
# The floor whose metric IS the primary is skipped at decide time.
_FLOORS = (
    ("completion_pct", "completed"),
    ("refusal_correct_pct", "refusal_correct"),
    ("gold_recall_pct", "gold_recall"),
)


@dataclass(frozen=True)
class Decision:
    accepted: bool
    reasons: tuple[str, ...]


def _floor_pct(rows: list[dict[str, Any]], row_key: str, floor_asks: int) -> float:
    """Allowed drop in percentage points = floor_asks worth of this metric's rows."""
    denom = sum(1 for r in rows if r.get(row_key) is not None)
    return 100.0 * floor_asks / denom if denom else 0.0


def decide(
    baseline: dict[str, Any],
    candidate: dict[str, Any],
    floor_asks: int = 1,
    primary: str = PRIMARY,
) -> Decision:
    reasons: list[str] = []
    b, c = baseline.get(primary), candidate.get(primary)
    if b is None or c is None or c <= b:
        reasons.append(f"{primary} did not strictly improve ({b} -> {c})")
    for agg_key, row_key in _FLOORS:
        if agg_key == primary:
            continue
        bb, cc = baseline.get(agg_key), candidate.get(agg_key)
        if bb is None or cc is None:
            continue  # metric absent on a side (e.g. no uncovered asks): floor n/a
        allowed = _floor_pct(candidate.get("rows", []), row_key, floor_asks)
        if cc < bb - allowed - 1e-9:
            reasons.append(
                f"{agg_key} fell past floor "
                f"({bb} -> {cc}, allowed drop {allowed:.1f}pp)"
            )
    return Decision(accepted=not reasons, reasons=tuple(reasons))


def eval_invalid(result: dict[str, Any], max_infra_pct: float = 20.0) -> str | None:
    """Backend-down detector. A mostly-infra-failed eval is invalid (driver
    re-runs it once); scattered timeouts are legit model failures and count
    against the revision via the completion floor instead."""
    pct = result.get("infra_fail_pct") or 0.0
    if pct >= max_infra_pct:
        return f"infra_fail_pct {pct} >= {max_infra_pct}"
    return None


def path_violations(
    paths: list[str], allowed_prefixes: tuple[str, ...] = ("librarian/",)
) -> list[str]:
    """Repo-relative changed paths that fall outside the revisable surface."""
    return [p for p in paths if not any(p.startswith(a) for a in allowed_prefixes)]


KNOWLEDGE_FILE = "librarian/knowledge/corpus_notes.md"


def knowledge_cap_violation(
    size_bytes: int | None, max_bytes: int = 4096
) -> str | None:
    """Spec 2026-07-05-knowledge-file: hard cap, at-cap is legal, absent passes."""
    if size_bytes is None or size_bytes <= max_bytes:
        return None
    return f"knowledge file exceeds cap ({size_bytes} > {max_bytes} bytes)"


def holdout_verdict(
    baseline: dict[str, Any],
    final: dict[str, Any],
    floor_asks: int = 1,
    primary: str = PRIMARY,
) -> tuple[str, tuple[str, ...]]:
    """Merge-decision gate: like decide() but the primary may tie (the holdout
    polices generalization, not improvement)."""
    reasons: list[str] = []
    b, f = baseline.get(primary), final.get(primary)
    if b is None or f is None or f < b - 1e-9:
        reasons.append(f"{primary} regressed on holdout ({b} -> {f})")
    for agg_key, row_key in _FLOORS:
        if agg_key == primary:
            continue
        bb, ff = baseline.get(agg_key), final.get(agg_key)
        if bb is None or ff is None:
            continue
        allowed = _floor_pct(final.get("rows", []), row_key, floor_asks)
        if ff < bb - allowed - 1e-9:
            reasons.append(
                f"{agg_key} fell past holdout floor ({bb} -> {ff}, "
                f"allowed drop {allowed:.1f}pp)"
            )
    return ("PASS" if not reasons else "FLAG", tuple(reasons))

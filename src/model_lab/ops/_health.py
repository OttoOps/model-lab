"""Preflight + contamination guard for every eval/benchmark run.

WHY THIS EXISTS. On 2026-07-13 a GPU config change put the box into WSL2 sysmem
spill. `gpu_spill_active` went to 1 - a `severity: page` alert, already firing,
already on the dashboard - and vLLM decode collapsed: a ~9s ask became a 300s
timeout. A 10-minute load test was run straight through it, produced `infra_fail`
rows, and the failure was hand-bisected for half an hour before anyone read the
alert.

No eval script in this repo consulted the monitoring rail. A run on a spilling GPU
produces numbers that look like model quality and are actually a sick machine, and
NOTHING in the artifact would ever have said so. That is the worst failure mode an
eval harness can have: it does not error, it lies quietly.

So: every run states the health of the box before it starts, and every artifact
carries whether the box stayed healthy while it ran.

TWO CHECKS, DELIBERATELY DIFFERENT:

  preflight()     - refuses to START on a `page` alert. Fail fast; do not burn 4
                    GPU-hours producing numbers you will have to throw away.
  contamination() - asked AFTER the run, over the run's own time window, via
                    max_over_time(). A before/after pair would miss a spill that
                    fired and self-cleared mid-run, which is exactly the shape of
                    the thing we are guarding against.

Stdlib only, and every failure is soft EXCEPT a firing page alert: a monitoring
outage must not block research, but a spilling GPU must.
"""

import json
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from typing import Any

ALERTMANAGER = "http://localhost:9093"
PROMETHEUS = "http://localhost:9090"

# Alerts that invalidate a run's numbers. `page` is the severity the rule file
# reserves for "the machine is lying to you" (today: GpuSpillFingerprint). `warn` is
# noise for our purposes - ScrapeTargetDown fires whenever an optional exporter is
# off and must not block a gate.
BLOCKING_SEVERITY = "page"


def _get(url: str, timeout: float = 5.0) -> Any:
    try:
        with urllib.request.urlopen(url, timeout=timeout) as r:
            return json.loads(r.read())
    except (urllib.error.URLError, TimeoutError, OSError, json.JSONDecodeError):
        return None


def firing_alerts() -> list[dict[str, Any]] | None:
    """Active alerts, or None if alertmanager is unreachable.

    A monitoring outage is not the same as an unhealthy box.
    """
    a = _get(f"{ALERTMANAGER}/api/v2/alerts?active=true")
    if a is None:
        return None
    return [
        {
            "name": x["labels"].get("alertname"),
            "severity": x["labels"].get("severity"),
            "summary": (x.get("annotations") or {}).get("summary", ""),
        }
        for x in a
        if x.get("status", {}).get("state") == "active"
    ]


def promql(expr: str) -> float | None:
    r = _get(f"{PROMETHEUS}/api/v1/query?query={urllib.parse.quote(expr)}")
    if not r or r.get("status") != "success":
        return None
    res = r["data"]["result"]
    return float(res[0]["value"][1]) if res else None


def preflight(ignore: bool = False) -> dict[str, Any]:
    """Call before a run.

    Raises SystemExit on a firing `page` alert unless ignore=True.
    """
    alerts = firing_alerts()
    if alerts is None:
        print(
            "[health] WARNING: alertmanager unreachable - "
            "running BLIND, no spill guard",
            flush=True,
            file=sys.stderr,
        )
        return {"alertmanager": "unreachable"}

    blocking = [a for a in alerts if a["severity"] == BLOCKING_SEVERITY]
    for a in alerts:
        print(
            f"[health] active alert [{a['severity']}] {a['name']}: {a['summary'][:70]}",
            flush=True,
            file=sys.stderr,
        )
    if blocking and not ignore:
        names = ", ".join(a["name"] for a in blocking)
        raise SystemExit(
            f"[health] ABORT: {names} is firing (severity={BLOCKING_SEVERITY}).\n"
            f"          The box is unhealthy; any numbers this run produces are not "
            f"about the\n"
            f"          model. Fix it, or re-run with --ignore-alerts to override "
            f"deliberately."
        )
    if blocking:
        print(
            f"[health] OVERRIDE: running despite {len(blocking)} page alert(s) - "
            f"results are marked contaminated",
            flush=True,
            file=sys.stderr,
        )
    print(
        f"[health] preflight OK ({len(alerts)} active, {len(blocking)} blocking)",
        flush=True,
        file=sys.stderr,
    )
    # `overridden` must survive into the artifact. contamination() only reads metrics,
    # and a human who forces past a page alert would otherwise get an artifact stamped
    # `clean` - the override would launder exactly the doubt it was supposed to record.
    return {
        "alerts_at_start": alerts,
        "spill_at_start": promql("gpu_spill_active"),
        "overridden": [a["name"] for a in blocking],
    }


def contamination(started_at: float) -> dict[str, Any]:
    """Call after a run. Did the box misbehave AT ANY POINT during it?

    max_over_time over the run's own window, not a before/after pair - a spill that
    fires and self-clears mid-run would be invisible to before/after, and that is
    precisely the event that silently poisons a 4-hour gate."""
    dur = max(int(time.time() - started_at), 60)
    spill = promql(f"max_over_time(gpu_spill_active[{dur}s])")
    preempt = promql(f"max_over_time(vllm:num_preemptions_total[{dur}s])") or 0.0
    reasons = []
    if spill == 1.0:
        reasons.append(
            "gpu_spill_active fired during the run (WSL2 sysmem spill): decode "
            "throughput is not trustworthy and latency numbers are meaningless"
        )
    if preempt > 0:
        reasons.append(
            f"vLLM preempted {int(preempt)} request(s): KV pool was exhausted"
        )
    out = {
        "window_s": dur,
        "spill_during_run": spill,
        "preemptions_during_run": preempt,
        "contaminated": bool(reasons),
        "reasons": reasons,
    }
    if reasons:
        print("[health] *** RESULTS CONTAMINATED ***", flush=True, file=sys.stderr)
        for r in reasons:
            print(f"[health]   - {r}", flush=True, file=sys.stderr)
    else:
        print(
            "[health] clean: no spill, no preemption for the whole run",
            flush=True,
            file=sys.stderr,
        )
    return out

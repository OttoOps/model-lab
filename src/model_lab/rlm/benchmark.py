"""
Benchmark a model as RLM orchestrator against the task set.

GPU monitoring is MANDATORY when running this. Benchmark drives
llama-server hard enough to spill or run away; wrap the launch:

    scripts/ops/gpu_telemetry.sh start logs/bench-<label>-gpu.csv
    python -m model_lab.rlm.benchmark --model <id> \\
        --url http://localhost:8080/v1 ...
    scripts/ops/gpu_telemetry.sh stop
    # afterwards: check llama-server /metrics for runaway slots from any
    # timed-out tasks.

Usage:
    python -m model_lab.rlm.benchmark --model mit-oasys/rlm-qwen3-8b-v0.1 \\
        --url http://localhost:8000/v1
    python -m model_lab.rlm.benchmark --model mit-oasys/rlm-qwen3-8b-v0.1 \\
        --url http://localhost:8000/v1 --tasks niah
"""

import contextlib
import json
import multiprocessing as mp
import os
import re
import sys
import threading
import time
from collections.abc import Callable, Iterable, Iterator, Mapping
from itertools import zip_longest
from multiprocessing.connection import Connection
from multiprocessing.context import ForkContext
from pathlib import Path
from typing import Any, cast

from prehend import Defaults, Harness, MemoryConfig
from prehend.logger import RLMLogger

# Optional memory-eval observability. prehend.metrics needs prometheus_client;
# absent it (or with no Pushgateway configured), every hook degrades to a no-op
# so a bare eval is byte-identical to the unobserved path. Imported at module
# scope so the parent registers the metric families ONCE; each forked task then
# inherits its own copy-on-write registry, observes its single solve, and pushes
# that group before exiting (the child's counters die with the process).
try:
    from prehend.metrics import memory_observer as _memory_observer
except Exception:  # pragma: no cover - prometheus_client not installed
    _memory_observer = None


def _push_eval_metrics(task_id: str) -> None:
    """Best-effort push of this child's prehend metrics to a Pushgateway.

    Each task runs in its OWN forked process (see _run_tasks_parallel), so the
    localai_prehend_memory_* series live only here. Push them keyed by
    {phase, task_id}: the gateway keeps one group per task, and the dashboard's
    sum-by-(le|outcome) queries aggregate across groups, so the summed counters
    rise as tasks complete (making rate() meaningful instead of a flat one-shot).

    No-op unless PREHEND_PUSHGATEWAY is set; every failure is swallowed so
    telemetry can never break a solve.
    """
    addr = os.environ.get("PREHEND_PUSHGATEWAY")
    if not addr:
        return
    try:
        from prometheus_client import REGISTRY, pushadd_to_gateway
    except Exception:
        return
    phase = os.environ.get("PREHEND_EVAL_PHASE", "unknown")
    try:  # noqa: SIM105  # suppress() splits a BaseExceptionGroup, see #15
        pushadd_to_gateway(
            addr,
            job="prehend-eval",
            registry=REGISTRY,
            grouping_key={"phase": phase, "task_id": task_id},
        )
    except Exception:
        pass


@contextlib.contextmanager
def _eval_metrics_pusher(task_id: str) -> Iterator[None]:
    """Push this task's metrics periodically while it runs, not just at the end.

    Each task runs in its own forked process that _run_tasks_parallel SIGKILLs
    on hard timeout - and SIGKILL skips the finally, so a one-shot end-of-task
    push silently loses every timed-out task (precisely the long tasks worth
    seeing). A daemon thread pushes every PREHEND_PUSH_INTERVAL seconds
    (default 15) while the body runs, so a killed task still leaves its most
    recent group on the gateway; a final push on clean/exception exit records
    the completed total (incl. the deferred collect from record_outcome).

    No-op (no thread) unless PREHEND_PUSHGATEWAY is set - _push_eval_metrics is
    a no-op then anyway, but skipping the thread avoids a pointless spin.
    """
    if not os.environ.get("PREHEND_PUSHGATEWAY"):
        yield
        return
    interval = float(os.environ.get("PREHEND_PUSH_INTERVAL") or 15)
    stop = threading.Event()

    def _loop() -> None:
        # Event.wait returns True the instant stop is set, else False on timeout
        # -> push. So a group lands every `interval`s until the task ends.
        while not stop.wait(interval):
            _push_eval_metrics(task_id)

    t = threading.Thread(target=_loop, name="prehend-metrics-push", daemon=True)
    t.start()
    try:
        yield
    finally:
        stop.set()
        t.join(timeout=2)
        _push_eval_metrics(task_id)  # final snapshot of the completed task


TASKS_DIR = Path("tasks")
RESULTS_DIR = Path("benchmarks")


def _run_one_task(params: dict[str, Any]) -> dict[str, Any]:
    """Run a single task in its OWN process and return the result record.

    Solves via prehend.Harness, which handles context-length routing (direct LLM
    call for short contexts) and multi-trajectory selection internally, and
    (when a memory bank is configured) wraps the solve in the experience-memory
    layer (ADR-0005). With no ``memory_bank`` in ``params`` the ``memory=None``
    path is byte-identical to a bare SRLM solve (no-memory baseline integrity).

    Process isolation (not threads) is mandatory: prehend.environments.local_repl
    swaps the process-global sys.stdout/sys.stderr around exec() to capture REPL
    output, so concurrent tasks in one process would cross-contaminate each
    other's observations. Each Harness also starts its own LMHandler on an
    EPHEMERAL port, so separate processes never collide.
    """
    task = params["task"]
    idx = params["idx"]
    task_id = task.get("id", f"task_{idx}")
    logger = RLMLogger(log_dir=params["log_dir"], file_name=task_id)
    # Experience-memory opt-in (ADR-0005). None -> bare solve, byte-identical.
    # Retrieval tightness (k_max/min_cosine) is optional; omit when unset so
    # prehend's defaults (k_max=3, min_cosine=0.65) apply.
    mem = None
    if params.get("memory_bank"):
        tight = {}
        if params.get("memory_k_max") is not None:
            tight["k_max"] = params["memory_k_max"]
        if params.get("memory_min_cosine") is not None:
            tight["min_cosine"] = params["memory_min_cosine"]
        mem = MemoryConfig(
            bank_dir=str(params["memory_bank"]),
            embed_model=params["embed_model"],
            reflect_model=params["reflect_model"],
            # Embedding model is typically served on its own port (e.g. bge-m3
            # on 8081) while the chat/reflect model swaps on the router.
            embed_url=params.get("embed_url"),
            # Distill on its own server when given (e.g. a small e4b on :8083),
            # so the inference server never swaps. None -> reflect on the inference url.
            reflect_url=params.get("reflect_url"),
            # Learn only from CORRECT solves: defer distillation, then this
            # worker calls harness.record_outcome(is_correct) after scoring.
            # Distilling from failed tasks poisoned the bank with give-up
            # lessons on the v13 plain-multihop eval (accuracy wash).
            defer_collect=True,
            # ADR-0011: when set, record_outcome(False) distills a NEGATIVE guard
            # rule from a wrong solve instead of dropping it (contrastive channel).
            learn_from_failure=params.get("learn_from_failure", False),
            # Document-signature retrieval gate (prehend): stamp each experience
            # with its document's ctx_sig and exclude conflicting-document matches,
            # so the bare-question embedding can't self-inject across distinct docs
            # (devils_advocate_coldwarm rec #3). Default off = embedding-only.
            context_signature=params.get("context_signature", False),
            # Write-only cold baseline: distill+write as usual but inject nothing,
            # so a cold task is a true first-exposure (the cold/warm driver sets
            # this for its cold phase). The bank still ends populated for warm.
            freeze_retrieval=params.get("freeze_retrieval", False),
            # Emit localai_prehend_memory_* into this process's registry; None
            # (no prometheus_client) -> MemoryHarness uses a no-op NullObserver.
            observer=(_memory_observer() if _memory_observer else None),
            **tight,
        )
    # Defaults preserve the benchmark's prior SRLM construction knobs that the
    # Harness top-level signature folds into Defaults: max_iterations/max_depth
    # come from the CLI (--max-iterations/--max-depth); max_errors=3 and
    # max_output_chars=500 match the prior hard-coded values; the
    # RLM_SUBCALL_THINKING env toggle maps to subcall_enable_thinking; and the
    # soft-budget wrap-up (prehend finding #4) maps to soft_timeout_pct (None =
    # off, matching the prior default).
    defaults = Defaults(
        max_output_chars=500,
        max_iterations=params["max_iterations"],
        max_depth=params["max_depth"],
        max_errors=3,
        subcall_enable_thinking=os.getenv("RLM_SUBCALL_THINKING") == "1",
        soft_timeout_pct=params.get("soft_timeout_pct"),
        # Fixed sampling seed on every inference connection (orchestrator +
        # map-reduce sub-calls) so a benchmark run is reproducible. Rides
        # default_extra_body in prehend; None omits it (server default RNG).
        seed=params.get("seed"),
        # ADR-0015/0016: sglang serves a paged RadixAttention KV pool, so the
        # llama.cpp --kv-unified per-slot division (per_call_subcall_budget,
        # ADR-0012) must be BYPASSED - otherwise subcall_context_limit is divided
        # by slots (24000/4 -> 6000-tok chunks), over-fragmenting the context into
        # ~4x more sub-calls (more APIConnectionError churn, slower, worse multihop
        # chaining). PREHEND_DYNAMIC_KV_POOL=1 budgets each sub-call against the
        # FULL pool (eff = subcall_context_limit), matching the gate2 validation.
        dynamic_kv_pool=(os.getenv("PREHEND_DYNAMIC_KV_POOL") == "1"),
        # Corpus-NIAH RCA guards (2026-07-08), EVAL-ONLY: teacher trajectory
        # generation (generate.py) builds its own Harness on VETTED defaults and
        # stays unguarded. A code/tool-syntax final answer (a sub-LLM's
        # `find("...")` echo shipped via answer['content']) is bounced for an
        # in-loop revision; delegating the task's own briefing via
        # llm_query(context=context) while docs/find custom tools hold the
        # corpus is rejected with a pivot-to-tools hint (fires only when
        # custom_tools are registered, so single-context tasks are untouched).
        # PREHEND_EVAL_GUARDS=0 disables both (the A/B control arm).
        reject_code_shaped_answers=(os.getenv("PREHEND_EVAL_GUARDS", "1") != "0"),
        reject_self_context_delegation=(os.getenv("PREHEND_EVAL_GUARDS", "1") != "0"),
    )
    # corpus-NIAH eval: build the offloaded-corpus tools (access-tracked docs,
    # manifest, find/grep) under the chosen A/B arm and orient the model with the
    # per-arm briefing instead of a single `context` string. corpus_accessed is the
    # live list TrackedDocs appends to - read after the solve for the grounding flag.
    is_corpus = task.get("type") == "corpus_niah"
    custom_tools: dict[str, dict[str, Any]] | None
    corpus_accessed: list[str] | None
    corpus_context: str | None
    custom_tools = corpus_accessed = corpus_context = None
    if is_corpus:
        from model_lab.rlm import corpus_niah

        custom_tools, corpus_accessed, corpus_context = corpus_niah.build_corpus_tools(
            task["corpus"], params.get("arm") or "baseline"
        )
    harness = Harness(
        model=params["model_name"],
        base_url=params["base_url"],
        timeout=params["timeout"],
        runtime="auto",
        defaults=defaults,
        memory=mem,
        logger=logger,
        # corpus-NIAH custom_tools (None for ordinary single-context tasks).
        custom_tools=custom_tools,
        # advanced knobs preserved (kept on the CLI / run_benchmark); forwarded
        # to SRLM by the Harness only when set:
        direct_threshold=params.get("direct_threshold", 0),
        n_candidates=params.get("n_candidates", 1),
        candidate_temperature=params.get("candidate_temperature"),
        candidate_parallel=params.get("candidate_parallel", 1),
        confidence_elicitation=params.get("confidence_elicitation", False),
        # Per-PROCESS scheduler: caps this task's in-flight requests (root +
        # llm_query_batched subcalls) and enables the contention retry at p1
        # when llama-server's unified KV pool exhausts. With
        # scheduler_coordination_dir set, p1 exclusivity additionally spans
        # the OTHER worker processes via shared flock files; without it, the
        # retry drains only this process's own traffic.
        scheduler_max_concurrent=params.get("scheduler_max_concurrent"),
        scheduler_coordination_dir=params.get("scheduler_coordination_dir"),
        # ADR-0009: real sub-LLM context window for the input-size guard.
        subcall_context_limit=params.get("subcall_context_limit"),
    )
    inference_client = harness
    start = time.time()
    # Periodically push this task's memory series while it solves (and a final
    # push on exit), so a hard-killed task still leaves recent state. Gated on a
    # configured bank so the no-memory "off" control emits nothing; the pusher
    # is itself a no-op without PREHEND_PUSHGATEWAY.
    pusher = (
        _eval_metrics_pusher(task_id)
        if params.get("memory_bank")
        else contextlib.nullcontext()
    )
    try:
        with pusher:
            response = inference_client.completion(
                corpus_context if is_corpus else task["context"], task["query"]
            )
            elapsed = time.time() - start
            expected = task.get("expected_answer", "")
            corpus_score = None
            if is_corpus:
                # 3-way outcome + grounding flag; "correct" == grounded_correct so
                # the existing accuracy denominator still reads, with the richer
                # outcome/grounded/refused recorded for the A/B comparison.
                corpus_score = corpus_niah.score_outcome(
                    task, response.response, cast(list[str], corpus_accessed)
                )
                is_correct = corpus_score["outcome"] == "grounded_correct"
            else:
                # Opt-in strict scorer (committed-answer + enumeration-reject); default
                # keeps the loose substring check_answer so other evals' numbers are
                # unchanged. See strict_check_answer / devils_advocate_coldwarm rec #3.
                scorer = (
                    strict_check_answer
                    if params.get("strict_scoring")
                    else check_answer
                )
                is_correct = scorer(response.response, expected) if expected else None
            # Memory (when deferring) learns only from correct solves. No-op when
            # memory is off. Must run before the with-exit so the final push
            # captures the deferred collect.
            inference_client.record_outcome(is_correct)
            mode = (
                (response.metadata or {}).get("mode", "rlm")
                if isinstance(response.metadata, dict)
                else "rlm"
            )
            rec = {
                "task_id": task_id,
                "type": task.get("type", "unknown"),
                "expected": expected,
                "response": response.response[:500],
                "correct": is_correct,
                "seconds": round(elapsed, 1),
                "mode": mode,
            }
            memory_stats = getattr(inference_client, "last_injection", None)
            if memory_stats is not None:
                rec["memory"] = memory_stats
            if corpus_score is not None:
                rec.update(
                    {
                        "arm": params.get("arm") or "baseline",
                        "outcome": corpus_score["outcome"],
                        "grounded": corpus_score["grounded"],
                        "refused": corpus_score["refused"],
                        "trace": list(cast(list[str], corpus_accessed)),
                    }
                )
            return rec
    except Exception as e:
        return {
            "task_id": task_id,
            "type": task.get("type", "unknown"),
            "correct": False,
            "error": str(e),
            "seconds": round(time.time() - start, 1),
            "mode": "error",
        }


def _worker_entry(
    conn: Connection,
    worker: Callable[[dict[str, Any]], dict[str, Any]],
    params: dict[str, Any],
) -> None:
    """Run `worker(params)` and send the result record over the pipe. _run_one_task
    catches its own exceptions, but guard the send-side too so a crash here can never
    leave the parent waiting."""
    # Cap THIS worker's address space (RLIMIT_AS) so a runaway allocation in
    # model-generated REPL code (the local_repl execs untrusted code in-process)
    # raises a catchable MemoryError in this ONE worker instead of exhausting host
    # RAM. On WSL2 a global OOM-kill tears down the entire VM - incident 2026-06-29:
    # a single worker grew to ~27.6GB and crashed the box mid-eval. The cap turns a
    # box-killing event into a clean per-task error record. 0 disables.
    # Sizing invariant: concurrency * cap + (vLLM host + parent + OS overhead) < RAM.
    _cap_gb = float(os.getenv("PREHEND_WORKER_MEM_CAP_GB", "6"))
    if _cap_gb > 0:
        import resource

        cap = int(_cap_gb * 1024**3)
        try:
            _, hard = resource.getrlimit(resource.RLIMIT_AS)
            new_hard = cap if hard == resource.RLIM_INFINITY else min(cap, hard)
            resource.setrlimit(resource.RLIMIT_AS, (cap, new_hard))
        except (ValueError, OSError):
            # best-effort; the host-RAM guard (scripts/ops/ram_guard.sh) is the backstop
            pass
    try:
        conn.send(worker(params))
    # the worker normally returns its own error record
    except Exception as e:  # pragma: no cover
        task = params.get("task", {})
        try:  # noqa: SIM105  # suppress() splits a BaseExceptionGroup, see #15
            conn.send(
                {
                    "task_id": task.get("id", f"task_{params.get('idx')}"),
                    "type": task.get("type", "unknown"),
                    "correct": False,
                    "error": f"worker crash: {e}",
                    "seconds": 0.0,
                }
            )
        except Exception:
            pass
    finally:
        conn.close()


def _run_tasks_parallel(
    pending: Iterable[tuple[int, dict[str, Any]]],
    common: Mapping[str, Any],
    concurrency: int,
    hard_timeout: float,
    worker: Callable[[dict[str, Any]], dict[str, Any]] = _run_one_task,
    ctx: ForkContext | None = None,
    poll: float = 0.5,
) -> Iterator[dict[str, Any]]:
    """Run each (idx, task) in `pending` in its OWN process, up to `concurrency` at a
    time, yielding each result record as it completes.

    A task still running past `hard_timeout` seconds is hard-KILLED (SIGKILL) and yields
    an {"error": "timeout"} record. A hard kill is the ONLY way to escape a GIL-holding
    C-level hang (e.g. a catastrophic-backtracking regex in model-generated REPL code):
    SIGALRM cannot fire while the C call holds the GIL, and ProcessPoolExecutor cannot
    cancel a running task (its shutdown then blocks forever joining the runaway). The
    `local` REPL execs in-process and child sub-RLMs / LMHandler are threads, so killing
    the worker process reclaims the whole task with no orphans. A worker that dies
    without sending a result (segfault / OOM-kill) yields an error record.
    """
    ctx = ctx or mp.get_context("fork")
    it = iter(pending)

    def spawn(item: tuple[int, dict[str, Any]]) -> dict[str, Any]:
        i, task = item
        parent_conn, child_conn = ctx.Pipe(duplex=False)
        params = {**common, "task": task, "idx": i}
        p = ctx.Process(target=_worker_entry, args=(child_conn, worker, params))
        p.start()
        # parent holds only the read end -> clean EOF when the child exits
        child_conn.close()
        return {
            "p": p,
            "conn": parent_conn,
            "tid": task.get("id", f"task_{i}"),
            "type": task.get("type", "unknown"),
            "start": time.time(),
        }

    active: list[dict[str, Any]] = []
    for _ in range(max(1, concurrency)):
        nxt = next(it, None)
        if nxt is None:
            break
        active.append(spawn(nxt))

    while active:
        progressed = False
        still = []
        for a in active:
            done = None
            if a["conn"].poll():
                try:
                    done = a["conn"].recv()
                except EOFError:
                    done = None
            elif time.time() - a["start"] > hard_timeout:
                _elapsed = time.time() - a["start"]
                a["p"].kill()
                # Diagnostic (RCA 2026-06-28): overshoot = how far past hard_timeout the
                # kill actually landed. ~0 = clean reaper; large = the intermittent
                # hard-kill leak (a hung worker squatting a slot). Lets us tell a true
                # 0-tok/s stall from a bounded model stutter-loop in future runs.
                print(
                    f"[hard-kill] tid={a['tid']} elapsed={_elapsed:.1f}s "
                    f"hard_timeout={hard_timeout}s "
                    f"overshoot={_elapsed - hard_timeout:.1f}s",
                    flush=True,
                )
                done = {
                    "task_id": a["tid"],
                    "type": a["type"],
                    "correct": False,
                    "error": "timeout",
                    "seconds": round(_elapsed, 1),
                }
            elif not a["p"].is_alive():
                # exited without a result still buffered: re-check the pipe, else it
                # crashed
                if a["conn"].poll():
                    try:
                        done = a["conn"].recv()
                    except EOFError:
                        done = None
                if done is None:
                    done = {
                        "task_id": a["tid"],
                        "type": a["type"],
                        "correct": False,
                        "error": f"worker died (exitcode {a['p'].exitcode})",
                        "seconds": round(time.time() - a["start"], 1),
                    }
            if done is None:
                still.append(a)  # still running, under deadline
                continue
            a["p"].join(5)  # reap (the killed/finished process)
            a["conn"].close()
            yield done
            progressed = True
            nxt = next(it, None)
            if nxt is not None:
                still.append(spawn(nxt))
        active = still
        if active and not progressed:
            time.sleep(poll)


def results_slug(
    model_name: str, arm: str | None = None, filter_type: str | None = None
) -> str:
    """Result/log file slug. For corpus-NIAH A/B runs (arm set) the task set is folded
    in so distinct sets (corpus_niah vs icd10_niah) write SEPARATE files and never mix
    in the summary. Non-arm runs keep the plain model slug, unchanged."""
    slug = model_name.replace("/", "_")
    if arm:
        slug = f"{slug}__{filter_type}__{arm}" if filter_type else f"{slug}__{arm}"
    return slug


def load_tasks(
    filter_type: str | None = None, tasks_dir: Path | None = None
) -> list[dict[str, Any]]:
    tasks = []
    for task_file in sorted((tasks_dir or TASKS_DIR).glob("*.json")):
        if filter_type and filter_type not in task_file.stem:
            continue
        with open(task_file) as f:
            data = json.load(f)
        if isinstance(data, list):
            for item in data:
                item.setdefault("source_file", task_file.name)
            tasks.extend(data)
        else:
            data.setdefault("source_file", task_file.name)
            tasks.append(data)
    return tasks


def interleave_by_family(tasks: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Round-robin across task families (id prefix before the trailing _NNN).

    Task files load family-sorted, so at concurrency N all N workers used to
    grind the same heavy family (agg, multihop) simultaneously - each task
    getting 1/N of the GPU exactly when it needed most of it to beat the
    per-task timeout. Interleaving pairs heavy tasks with light ones instead.
    Deterministic, and resume-safe because completed ids are skipped by id.
    """
    groups: dict[str, list[dict[str, Any]]] = {}
    for t in tasks:
        fam = t["id"].rsplit("_", 1)[0]
        groups.setdefault(fam, []).append(t)
    out: list[dict[str, Any]] = []
    for batch in zip_longest(*groups.values()):
        out.extend(t for t in batch if t is not None)
    return out


def normalize(text: str) -> str:
    return (
        text.strip()
        .lower()
        .replace(",", "")
        .replace(".", "")
        .replace('"', "")
        .replace("'", "")
    )


def check_answer(response: str, expected: str) -> bool:
    return normalize(expected) in normalize(response)


# Strict scorer (opt-in via run_benchmark(strict_scoring=True)). The default
# check_answer is `normalize(expected) in normalize(response)` over the whole
# 500-char response, which false-positives when a verbose answer ENUMERATES
# candidates ("could be a jade ring or a golden key") - devils_advocate_coldwarm
# threat #5. The fix is two-fold: (1) score only the COMMITTED answer (the text
# after a final "answer:" marker, else the last non-empty line), not the whole
# trace, so a candidate mentioned mid-reasoning no longer counts; (2) reject a
# committed answer that still hedges between alternatives. It stays accurate, not
# merely strict: a verbose-but-committed correct answer ("The answer is 90 days")
# still scores correct, and numbers compare numerically ("90" == "90 days").
_ANSWER_MARKER = re.compile(r"(?:final\s+answer|answer)\s*(?:is|:)\s*", re.I)
_NUMBER = re.compile(r"-?\d+(?:\.\d+)?")


def _committed_answer(response: str) -> str:
    """Extract the model's committed final answer from a (possibly verbose) trace."""
    text = (response or "").strip()
    if not text:
        return ""
    markers = list(_ANSWER_MARKER.finditer(text))
    if markers:
        tail = text[markers[-1].end() :].strip()
        if tail:
            return tail.splitlines()[0].strip()[:200]
    for line in reversed(text.splitlines()):
        if line.strip():
            return line.strip()[:200]
    return ""


def _as_number(s: str) -> float | None:
    m = _NUMBER.search(s.replace(",", ""))
    return float(m.group()) if m else None


def strict_check_answer(response: str, expected: str) -> bool:
    if not expected:
        return False
    committed = _committed_answer(response)
    if not committed:
        return False
    nexp, ncom = normalize(expected), normalize(committed)
    # Hedge guard: a committed answer offering alternatives is not a confident
    # answer. Skipped when the expected answer itself legitimately contains "or".
    if " or " not in f" {nexp} " and re.search(r"\bor\b", ncom):
        return False
    # Numeric expected -> numeric equality (tolerates unit suffixes: "90 days").
    exp_num = _as_number(expected)
    if exp_num is not None:
        com_num = _as_number(committed)
        return com_num is not None and com_num == exp_num
    # Categorical / short text -> exact normalized match, or expected contained in
    # the NARROW committed answer (far tighter than the whole-response substring).
    return ncom == nexp or nexp in ncom


def run_benchmark(
    model_name: str,
    base_url: str,
    filter_type: str | None = None,
    verbose: bool = True,
    max_depth: int = 3,
    max_iterations: int = 10,
    timeout: int = 600,
    tasks_dir: Path | None = None,
    concurrency: int = 1,
    direct_threshold: int = 0,
    n_candidates: int = 1,
    candidate_temperature: float | None = None,
    candidate_parallel: int = 1,
    confidence_elicitation: bool = False,
    scheduler_max_concurrent: int | None = None,
    scheduler_coordination_dir: str | None = None,
    max_tasks: int | None = None,
    soft_timeout_pct: float | None = None,
    memory_bank: str | None = None,
    embed_model: str | None = None,
    reflect_model: str | None = None,
    embed_url: str | None = None,
    reflect_url: str | None = None,
    memory_k_max: int | None = None,
    memory_min_cosine: float | None = None,
    subcall_context_limit: int | None = None,
    learn_from_failure: bool = False,
    seed: int | None = 42,
    strict_scoring: bool = False,
    context_signature: bool = False,
    freeze_retrieval: bool = False,
    arm: str | None = None,
) -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    tasks = load_tasks(filter_type, tasks_dir)
    if not tasks:
        print(f"No tasks found in {tasks_dir or TASKS_DIR}/")
        sys.exit(1)
    tasks = interleave_by_family(tasks)

    # Per-arm, per-task-set results/logs so the corpus-NIAH A/B arms don't clobber
    # each other (and each resumes independently); see results_slug.
    slug = results_slug(model_name, arm, filter_type)
    results_path = RESULTS_DIR / f"{slug}.json"
    log_dir = str(RESULTS_DIR / slug / "raw")
    log_dir_path = Path(log_dir)
    log_dir_path.mkdir(parents=True, exist_ok=True)

    # Resume: load existing results and find completed task IDs
    results = []
    if results_path.exists():
        with open(results_path) as f:
            results = json.load(f)
    done_ids = {r["task_id"] for r in results}

    print(f"Model:  {model_name}")
    print(f"URL:    {base_url}")
    print(f"Tasks:  {len(tasks)} ({len(done_ids)} already done)")
    print(f"Output: {results_path}")
    print()

    correct = sum(1 for r in results if r.get("correct") is True)
    failed = sum(
        1
        for r in results
        if r.get("correct") is False and "timeout" not in r.get("error", "")
    )
    timed_out = sum(1 for r in results if r.get("error") == "timeout")

    pending = [
        (i, t) for i, t in enumerate(tasks) if t.get("id", f"task_{i}") not in done_ids
    ]
    if max_tasks is not None:
        # Smoke/limited runs: cap how many pending tasks this invocation runs.
        # Applied after interleaving, so the first N are a cross-family mix.
        pending = pending[:max_tasks]

    # Run every task in its OWN process (sequential is just concurrency=1), each under a
    # hard wall-clock KILL. Processes (not threads) because local_repl swaps
    # process-global stdout around exec() and each RLM binds an ephemeral LMHandler
    # port - see _run_one_task. The parent owns results_path and writes it
    # incrementally; raw per-task jsonl is written by each worker's own RLMLogger
    # (unique file per task_id, so no collision).
    common = {
        "model_name": model_name,
        "base_url": base_url,
        "max_iterations": max_iterations,
        "max_depth": max_depth,
        "timeout": timeout,
        "log_dir": log_dir,
        "direct_threshold": direct_threshold,
        "n_candidates": n_candidates,
        "candidate_temperature": candidate_temperature,
        "candidate_parallel": candidate_parallel,
        "confidence_elicitation": confidence_elicitation,
        "scheduler_max_concurrent": scheduler_max_concurrent,
        "scheduler_coordination_dir": scheduler_coordination_dir,
        "soft_timeout_pct": soft_timeout_pct,
        # Experience-memory opt-in (ADR-0005). None -> bare SRLM, byte-identical.
        "memory_bank": memory_bank,
        "embed_model": embed_model,
        "reflect_model": reflect_model,
        "embed_url": embed_url,
        "reflect_url": reflect_url,
        "memory_k_max": memory_k_max,
        "memory_min_cosine": memory_min_cosine,
        # ADR-0009 input-axis guard: the real sub-LLM context window. None ->
        # Harness resolves from probed Runtime.ctx / get_context_limit. Set
        # explicitly (e.g. the v13 server's 98304) because router /props reports
        # n_ctx=0, so the probe is ambiguous and would otherwise fall back high.
        "subcall_context_limit": subcall_context_limit,
        # ADR-0011 contrastive failure channel: also learn negative guard rules
        # from WRONG solves (requires defer_collect, set below). Off by default.
        "learn_from_failure": learn_from_failure,
        # Fixed sampling seed for reproducible runs; threaded into Defaults and
        # sent on every solve-path request (orchestrator + sub-calls).
        "seed": seed,
        # Opt-in deterministic strict scorer (committed-answer + enumeration
        # reject). Default off = loose substring check_answer for other evals.
        "strict_scoring": strict_scoring,
        # Opt-in prehend document-signature retrieval gate (passed to MemoryConfig
        # in _run_one_task; no-op unless a memory_bank is also set).
        "context_signature": context_signature,
        # Write-only cold baseline: distill+write but inject nothing (true
        # first-exposure). The cold/warm driver sets this for its cold phase;
        # no-op unless a memory_bank is also set.
        "freeze_retrieval": freeze_retrieval,
        # corpus-NIAH A/B arm: find_off | baseline | steer_fewshot. Only consumed
        # by corpus_niah-type tasks; None/ignored for ordinary single-context tasks.
        "arm": arm,
    }
    # Outer wall-clock kill > the RLM's own max_timeout, so only genuine hangs (a
    # GIL-holding regex in model REPL code) die, not merely-slow tasks. Matches the old
    # sequential SIGALRM grace.
    hard_timeout = timeout + 60
    print(
        f"Concurrency: {concurrency}; {len(pending)} pending (hard kill at "
        f"{hard_timeout}s)"
    )

    for done_n, result in enumerate(
        _run_tasks_parallel(pending, common, concurrency, hard_timeout), start=1
    ):
        results.append(result)
        err = result.get("error", "") or ""
        if result.get("correct") is True:
            correct += 1
            mark = "CORRECT"
        elif result.get("correct") is False:
            if err == "timeout":
                timed_out += 1
                mark = f"TIMEOUT ({hard_timeout}s)"
            else:
                failed += 1
                mark = "WRONG" if not err else f"ERROR: {err[:60]}"
        else:
            mark = "NO EXPECTED"
        mode_tag = f" [{result.get('mode', 'rlm')}]" if result.get("mode") else ""
        print(
            f"[{done_n}/{len(pending)}] {result['task_id']} {mark}{mode_tag} "
            f"({result.get('seconds', 0):.0f}s)",
            flush=True,
        )
        with open(results_path, "w") as f:
            json.dump(results, f, indent=2)

    with open(results_path, "w") as f:
        json.dump(results, f, indent=2)

    _print_summary(model_name, results, results_path, correct, failed, timed_out)


def summarize_accuracy(results: list[dict[str, Any]]) -> dict[str, float]:
    """Honest denominator: every attempted task counts, and infra-failures (timeout /
    ctx overflow / worker crash) are reported SEPARATELY from genuine wrong answers -
    never folded into accuracy and never dropped from the denominator (the CPT-v2 "97.5%
    of scored" trap).

    Operates on the real result record shape: {"correct": bool|None, "error": str?}.
    """

    def is_infra(r: Mapping[str, Any]) -> bool:
        err = (r.get("error") or "").lower()
        return bool(err) and (
            "timeout" in err or "overflow" in err or "crash" in err or "context" in err
        )

    attempted = len(results)
    correct = sum(1 for r in results if r.get("correct") is True)
    infra = sum(1 for r in results if is_infra(r))
    wrong = attempted - correct - infra
    d = attempted or 1
    return {
        "attempted": attempted,
        "correct": correct,
        "wrong": wrong,
        "infra_fail": infra,
        "accuracy_pct": round(100 * correct / d, 1),
        "wrong_pct": round(100 * wrong / d, 1),
        "infra_fail_pct": round(100 * infra / d, 1),
    }


def _print_summary(
    model_name: str,
    results: list[dict[str, Any]],
    results_path: Path,
    correct: int,
    failed: int,
    timed_out: int,
) -> None:
    s = summarize_accuracy(results)
    total = s["attempted"]
    print(f"\n{'=' * 50}")
    print(f"Model:     {model_name}")
    print(
        f"Correct:   {s['correct']}/{total} ({s['accuracy_pct']:.1f}%)"
        if total
        else "Correct:   0/0"
    )
    print(
        f"Wrong:     {s['wrong']}/{total} ({s['wrong_pct']:.1f}%)   [genuine wrong "
        "answers]"
    )
    print(
        f"InfraFail: {s['infra_fail']}/{total} ({s['infra_fail_pct']:.1f}%)   "
        "[timeout/ctx-ovf/crash, NOT scored as wrong]"
    )

    by_type: dict[str, dict[str, float]] = {}
    for r in results:
        t = r.get("type", "unknown")
        by_type.setdefault(t, {"correct": 0, "total": 0, "time": 0})
        by_type[t]["total"] += 1
        by_type[t]["time"] += r.get("seconds", 0)
        if r.get("correct"):
            by_type[t]["correct"] += 1

    print("\nBy task type:")
    for t, stats in sorted(by_type.items()):
        pct = stats["correct"] / stats["total"] * 100 if stats["total"] else 0
        avg = stats["time"] / stats["total"] if stats["total"] else 0
        print(
            f"  {t:12s}  {stats['correct']}/{stats['total']} ({pct:.0f}%)  avg "
            f"{avg:.0f}s"
        )

    print(f"\nResults saved to {results_path}")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--url", required=True)
    parser.add_argument("--tasks", default=None, help="Filter: niah, agg, multihop")
    parser.add_argument(
        "--tasks-dir",
        default="tasks",
        help="Directory of task JSON files (default: tasks)",
    )
    parser.add_argument("--quiet", action="store_true")
    parser.add_argument(
        "--ignore-alerts",
        action="store_true",
        help="run even if a `page` alert is firing (e.g. GPU sysmem spill). "
        "Overrides the abort, not the fact that the numbers are suspect.",
    )
    parser.add_argument(
        "--max-depth", type=int, default=3, help="Max recursion depth (default: 3)"
    )
    parser.add_argument(
        "--max-iterations",
        type=int,
        default=10,
        help="Max REPL iterations (default: 10)",
    )
    parser.add_argument(
        "--timeout", type=int, default=600, help="RLM timeout in seconds (default: 600)"
    )
    parser.add_argument(
        "--concurrency",
        type=int,
        default=1,
        help="Tasks to run in parallel (process pool); match server slot count "
        "(default: 1)",
    )
    parser.add_argument(
        "--direct-threshold",
        type=int,
        default=0,
        help="Context char length below which tasks bypass RLM and use direct LLM "
        "call (default: 0 = disabled)",
    )
    parser.add_argument(
        "--candidates",
        type=int,
        default=1,
        help="Number of trajectory candidates per task for SRLM selection (default: 1)",
    )
    parser.add_argument(
        "--candidate-temperature",
        type=float,
        default=None,
        help="Temperature for multi-trajectory candidate sampling (default: None = "
        "server default)",
    )
    parser.add_argument(
        "--candidate-parallel",
        type=int,
        default=1,
        help="Trajectory candidates to run concurrently per task; match server slot "
        "count (default: 1 = sequential)",
    )
    parser.add_argument(
        "--confidence",
        action="store_true",
        help="Enable verbalized confidence scoring for candidate selection",
    )
    parser.add_argument(
        "--scheduler-max-concurrent",
        type=int,
        default=None,
        help="Per-process RequestScheduler cap (enables unified-KV contention retries "
        "at p1); None disables (default)",
    )
    parser.add_argument(
        "--scheduler-coordination-dir",
        default=None,
        help="Shared lock dir extending p1 contention-retry exclusivity across worker "
        "processes (requires --scheduler-max-concurrent)",
    )
    parser.add_argument(
        "--max-tasks",
        type=int,
        default=None,
        help="Run at most N pending tasks this invocation (smoke/limited runs); "
        "interleaved order makes the first N a cross-family mix",
    )
    parser.add_argument(
        "--arm",
        default=None,
        choices=["find_off", "baseline", "steer_fewshot"],
        help="corpus-NIAH A/B arm: tool/briefing variant for corpus_niah tasks. "
        "Writes per-arm results (slug__arm.json). Ignored by ordinary tasks "
        "(default: None)",
    )
    parser.add_argument(
        "--soft-timeout-pct",
        type=float,
        default=None,
        help="Inject a one-time wrap-up message at this fraction of --timeout "
        "(0<pct<1), converting the slow tail into a best-effort answer instead of "
        "a 504 (prehend finding #4); None disables (default)",
    )
    parser.add_argument(
        "--memory-bank",
        default=None,
        help="Path to a prehend experience-memory bank dir; when set, wraps the SRLM "
        "in a MemoryHarness (retrieve/inject/collect) so each solve grows the "
        "bank (ADR-0005). None disables (default = byte-identical bare SRLM)",
    )
    parser.add_argument(
        "--embed-model",
        default=None,
        help="Embedding model id served at --url, used to embed experiences for "
        "retrieval (required with --memory-bank)",
    )
    parser.add_argument(
        "--reflect-model",
        default=None,
        help="Model id served at --url, used to distill solved traces into "
        "experiences (required with --memory-bank)",
    )
    parser.add_argument(
        "--embed-url",
        default=None,
        help="OpenAI-compatible base URL for the embedding model when served "
        "separately from --url (e.g. http://localhost:8081/v1 for bge-m3); "
        "defaults to --url",
    )
    parser.add_argument(
        "--memory-k-max",
        type=int,
        default=None,
        help="Max experiences to inject per solve (prehend default 3); lower = less "
        "strategy-perturbing noise",
    )
    parser.add_argument(
        "--memory-min-cosine",
        type=float,
        default=None,
        help="Min cosine similarity for an experience to be retrieved (prehend "
        "default 0.65); higher = stricter relevance",
    )
    parser.add_argument(
        "--subcall-context-limit",
        type=int,
        default=(
            int(os.environ["PREHEND_SUBCALL_CONTEXT_LIMIT"])
            if os.environ.get("PREHEND_SUBCALL_CONTEXT_LIMIT")
            else None
        ),
        help="ADR-0009: real sub-LLM context window (tokens) for the sub-call "
        "input-size guard. Set to the server's actual ctx-size (e.g. 98304 for "
        "v13) because router /props reports n_ctx=0 so the auto-probe is "
        "ambiguous. Defaults to env PREHEND_SUBCALL_CONTEXT_LIMIT, else None "
        "(Harness falls back to get_context_limit).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Sampling seed sent on every inference connection (orchestrator + "
        "map-reduce sub-calls) for reproducible runs (default: 42)",
    )
    parser.add_argument(
        "--strict-scoring",
        action="store_true",
        help="Score the committed answer (after a final 'answer:' marker or last "
        "line) with exact/numeric match and reject hedged enumerations, instead "
        "of the loose whole-response substring match (devils_advocate_coldwarm "
        "rec #3)",
    )
    parser.add_argument(
        "--context-signature",
        action="store_true",
        help="Gate experience-memory retrieval on a document signature so the "
        "bare-question embedding cannot self-inject across distinct documents "
        "(devils_advocate_coldwarm rec #3; requires --memory-bank)",
    )
    args = parser.parse_args()
    if args.memory_bank and not (args.embed_model and args.reflect_model):
        parser.error("--memory-bank requires --embed-model and --reflect-model")

    # Refuse to benchmark a sick box. A run on a spilling GPU produces numbers that look
    # like model quality and are actually a broken machine - see
    # src/model_lab/ops/_health.py.
    from model_lab.ops import _health

    _health.preflight(ignore=args.ignore_alerts)
    run_benchmark(
        args.model,
        args.url,
        args.tasks,
        verbose=not args.quiet,
        max_depth=args.max_depth,
        max_iterations=args.max_iterations,
        timeout=args.timeout,
        tasks_dir=Path(args.tasks_dir),
        concurrency=args.concurrency,
        direct_threshold=args.direct_threshold,
        n_candidates=args.candidates,
        candidate_temperature=args.candidate_temperature,
        candidate_parallel=args.candidate_parallel,
        confidence_elicitation=args.confidence,
        scheduler_max_concurrent=args.scheduler_max_concurrent,
        scheduler_coordination_dir=args.scheduler_coordination_dir,
        max_tasks=args.max_tasks,
        soft_timeout_pct=args.soft_timeout_pct,
        memory_bank=args.memory_bank,
        embed_model=args.embed_model,
        reflect_model=args.reflect_model,
        embed_url=args.embed_url,
        memory_k_max=args.memory_k_max,
        memory_min_cosine=args.memory_min_cosine,
        subcall_context_limit=args.subcall_context_limit,
        seed=args.seed,
        strict_scoring=args.strict_scoring,
        context_signature=args.context_signature,
        arm=args.arm,
    )

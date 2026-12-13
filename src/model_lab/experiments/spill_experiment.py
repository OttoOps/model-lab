"""Instrumented spill experiment: WHAT causes the sudden VRAM spike, captured at high sampling rate.

Runs ONE process over a fixed sequential order so the CUDA allocator state carries across phases:

    warmup (short, excluded) | A short (fresh) | B long (induce spill) | C short (degraded?) |
    -- torch.cuda.empty_cache() -- | D short (recovered?)

Captures THREE time-aligned streams (all wall-clock stamped) so the transition can be reconstructed
finer than Task Manager's 1Hz:

  1. in-process torch allocator curve @ ~50Hz (thread): memory_allocated + memory_reserved. KEY: on
     WSL2 the allocator oversubscribes into shared sysmem, so memory_RESERVED climbs ABOVE the device
     total at the spill - a signal nvidia-smi physically cannot show (it flatlines at dedicated total).
  2. external nvidia-smi @ 10Hz (subprocess -lms 100): power, util, dedicated mem.used, temp, clk.
  3. per-step allocator stats (callback): peak_allocated, reserved, and the deltas of
     num_alloc_retries / num_ooms - the retry counter is the mechanism behind the multi-second stall
     (allocator fails to find a block, frees+syncs+retries, ends up with a sysmem-backed allocation).

Hypothesis: the spike is NOT slow buildup - it is a single long example's activation allocation in
one step pushing reserved past the dedicated-VRAM ceiling; reserved jumps, num_alloc_retries fires,
power collapses (450W->150W) as the GPU stalls on PCIe page migration, and the bloated pool then
taxes subsequent short steps until empty_cache() (or a restart) frees it.

    LD_LIBRARY_PATH=/usr/local/cuda-13/lib64 .venv/bin/python -m model_lab.experiments.spill_experiment
"""  # noqa: E501  # argparse prints this docstring as --help, unwrapped

import argparse
import shutil
import subprocess
import tempfile
import threading
import time
from argparse import Namespace
from datetime import datetime
from typing import IO, TYPE_CHECKING, Any, TypedDict, cast

import torch
from datasets import Dataset, load_dataset
from transformers import AutoTokenizer, TrainerCallback
from trl import SFTTrainer

from model_lab.gemma4_moe_fused.train_sft import (
    _to_prompt_completion,
    build_model,
    build_sft_config,
    tokenized_length,
)

if TYPE_CHECKING:
    from transformers import TrainerControl, TrainerState, TrainingArguments

GiB = 1024**3


class StepRow(TypedDict):
    step: int
    wall0: float
    wall1: float
    dt: float
    length: int
    peak_alloc: float
    reserved: float
    retries: int
    ooms: int


class MemSampler(threading.Thread):
    """High-rate in-process sampler of torch allocator counters.

    Cheap host-side reads, no GPU sync."""

    def __init__(self, hz: float) -> None:
        super().__init__(daemon=True)
        self.dt = 1.0 / hz
        self.stop = threading.Event()
        self.rows: list[tuple[float, float, float]] = []  # (wall, alloc, reserved)

    def run(self) -> None:
        while not self.stop.is_set():
            self.rows.append(
                (
                    time.time(),
                    torch.cuda.memory_allocated() / GiB,
                    torch.cuda.memory_reserved() / GiB,
                )
            )
            time.sleep(self.dt)


class StepTrace(TrainerCallback):  # type: ignore[misc]  # transformers resolves as Any
    def __init__(
        self, lens: list[int], empty_at: int, csv: IO[str] | None = None
    ) -> None:
        self.lens = lens  # token length per ordered example (0-indexed by step-1)
        self.empty_at = empty_at
        self.rows: list[StepRow] = []  # dict per step
        self.empty_cache_secs: float | None = None
        self._t0: float | None = None
        self._retries0 = 0
        self._ooms0 = 0
        # persist incrementally so a hard OOM mid-run never loses the trace (learned the
        # hard way)
        self._fh = csv
        if self._fh:
            self._fh.write(
                "step,phase_len,time_s,peak_alloc_GiB,reserved_GiB,retries,ooms,wall0,wall1\n"
            )
            self._fh.flush()

    def on_step_begin(
        self,
        args: "TrainingArguments",
        state: "TrainerState",
        control: "TrainerControl",
        **kwargs: Any,
    ) -> None:
        torch.cuda.reset_peak_memory_stats()
        s = torch.cuda.memory_stats()
        self._retries0 = s.get("num_alloc_retries", 0)
        self._ooms0 = s.get("num_ooms", 0)
        torch.cuda.synchronize()
        self._t0 = time.perf_counter()
        self._wall0 = time.time()

    def on_step_end(
        self,
        args: "TrainingArguments",
        state: "TrainerState",
        control: "TrainerControl",
        **kwargs: Any,
    ) -> None:
        torch.cuda.synchronize()
        dt = time.perf_counter() - cast(float, self._t0)
        s = torch.cuda.memory_stats()
        step = state.global_step
        row: StepRow = dict(
            step=step,
            wall0=self._wall0,
            wall1=time.time(),
            dt=dt,
            length=self.lens[step - 1] if step - 1 < len(self.lens) else -1,
            peak_alloc=torch.cuda.max_memory_allocated() / GiB,
            reserved=torch.cuda.memory_reserved() / GiB,
            retries=s.get("num_alloc_retries", 0) - self._retries0,
            ooms=s.get("num_ooms", 0) - self._ooms0,
        )
        self.rows.append(row)
        if self._fh:
            self._fh.write(
                f"{row['step']},{row['length']},{row['dt']:.3f},{row['peak_alloc']:.3f},"
                f"{row['reserved']:.3f},{row['retries']},{row['ooms']},{row['wall0']:.3f},{row['wall1']:.3f}\n"
            )
            self._fh.flush()
        if step == self.empty_at:
            torch.cuda.synchronize()
            t = time.perf_counter()
            torch.cuda.empty_cache()
            torch.cuda.synchronize()
            self.empty_cache_secs = time.perf_counter() - t


class _SeqTrainer(SFTTrainer):  # type: ignore[misc]  # trl resolves as Any
    def _get_train_sampler(
        self, *a: Any, **k: Any
    ) -> "torch.utils.data.SequentialSampler[int]":
        return torch.utils.data.SequentialSampler(self.train_dataset)


def _parse_smi_ts(s: str) -> float:
    # "2026/06/02 15:09:02.023"
    return datetime.strptime(s.strip(), "%Y/%m/%d %H:%M:%S.%f").timestamp()


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--model", default=".models/gemma-4-19B-REAP-fused")
    ap.add_argument("--data", default="trajectories/sft/training_data_sharegpt.json")
    ap.add_argument("--max-length", type=int, default=7168)
    ap.add_argument("--rank", type=int, default=32)
    ap.add_argument("--alpha", type=int, default=64)
    ap.add_argument("--expert-rank", type=int, default=16)
    ap.add_argument("--short-max-tok", type=int, default=1300)
    ap.add_argument("--n-short", type=int, default=10)
    ap.add_argument("--n-long", type=int, default=8)
    ap.add_argument("--mem-hz", type=float, default=50.0)
    ap.add_argument(
        "--ext-ms", type=int, default=100, help="nvidia-smi sample period (ms)"
    )
    ap.add_argument("--out-prefix", default="logs/analysis/spill_trace")
    args = ap.parse_args()

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    ds = load_dataset("json", data_files=args.data, split="train")
    ds = ds.map(_to_prompt_completion, remove_columns=ds.column_names)
    scored = sorted(
        ((tokenized_length(tokenizer, ex), ex) for ex in ds), key=lambda x: x[0]
    )
    shorts = [ex for (n, ex) in scored if n <= args.short_max_tok][: args.n_short]
    longs = [ex for (_n, ex) in scored][-args.n_long :]
    if len(shorts) < args.n_short:
        print(f"only {len(shorts)} short examples <= {args.short_max_tok} tok")
        return 1
    short_lens = [tokenized_length(tokenizer, e) for e in shorts]
    long_lens = [tokenized_length(tokenizer, e) for e in longs]
    print(
        f"short set ({args.n_short}) lens={short_lens}\n"
        f"long set ({args.n_long}) lens={long_lens}"
    )

    def rows(seq: list[dict[str, Any]]) -> list[dict[str, Any]]:
        return [{"prompt": e["prompt"], "completion": e["completion"]} for e in seq]

    order = (
        rows(shorts) + rows(shorts) + rows(longs) + rows(shorts) + rows(shorts)
    )  # warmup A B C D
    order_lens = short_lens + short_lens + long_lens + short_lens + short_lens
    nS, nL = args.n_short, args.n_long
    W = nS
    A = (W, W + nS)
    B = (A[1], A[1] + nL)
    C = (B[1], B[1] + nS)
    D = (C[1], C[1] + nS)
    empty_at = C[1]
    phases = [
        ("warmup", (0, W)),
        ("A short (fresh)", A),
        ("B long (spill)", B),
        ("C short (post-spill)", C),
        ("D short (post-empty_cache)", D),
    ]

    tmp = tempfile.mkdtemp(prefix="spill_exp_")
    ext_csv = args.out_prefix + "_smi.csv"
    try:
        targs = Namespace(
            model=args.model,
            data=args.data,
            output=tmp,
            epochs=1.0,
            max_steps=len(order),
            batch_size=1,
            grad_accum=1,
            lr=2e-4,
            max_length=args.max_length,
            rank=args.rank,
            alpha=args.alpha,
            expert_rank=args.expert_rank,
            resume_from_checkpoint=None,
        )
        model, _ = build_model(targs)  # type: ignore[no-untyped-call]  # gemma4_moe_fused stays in the mypy baseline until #3 clears it
        cfg = build_sft_config(targs)
        cfg.save_strategy = "no"
        cfg.report_to = []
        with open(args.out_prefix + "_steps.csv", "w") as steps_csv:
            trace = StepTrace(order_lens, empty_at, csv=steps_csv)
            trainer = _SeqTrainer(
                model=model,
                args=cfg,
                train_dataset=Dataset.from_list(order),
                processing_class=tokenizer,
                callbacks=[trace],
            )

            # start the two background samplers right before training
            mem = MemSampler(args.mem_hz)
            mem.start()
            ext: subprocess.Popen[bytes] | None = None
            try:
                with open(ext_csv, "w") as ext_out:
                    ext = subprocess.Popen(
                        [
                            "nvidia-smi",
                            "--query-gpu=timestamp,power.draw,utilization.gpu,memory.used,temperature.gpu,clocks.sm",
                            "--format=csv,noheader,nounits",
                            "-lms",
                            str(args.ext_ms),
                        ],
                        stdout=ext_out,
                        stderr=subprocess.DEVNULL,
                    )
                t_start = time.time()
                print(
                    f"\nphases: warmup[1..{W}] A[{A[0] + 1}..{A[1]}] "
                    f"B[{B[0] + 1}..{B[1]}] C[{C[0] + 1}..{C[1]}] "
                    f"empty_cache@{empty_at} D[{D[0] + 1}..{D[1]}]\n"
                )
                try:
                    trainer.train()
                except Exception as e:
                    # incl. torch CUDA OOM: keep the collected trace + still analyze
                    print(
                        "\n!! training stopped early: "
                        f"{type(e).__name__}: {str(e)[:200]}"
                    )
            finally:
                mem.stop.set()
                if ext is not None:
                    ext.terminate()
                    try:
                        ext.wait(timeout=3)
                    except Exception:
                        ext.kill()
    finally:
        shutil.rmtree(tmp, ignore_errors=True)

    rec = trace.rows
    dev_total = torch.cuda.get_device_properties(0).total_memory / GiB

    # per-step table
    print("\n" + "=" * 92)
    print(
        f"{'step':>4} {'phase':<22} {'len':>5} {'time_s':>8} {'peak_alloc':>11} "
        f"{'reserved':>9} {'retries':>8} {'ooms':>5}"
    )
    print("-" * 92)

    def phase_of(step: int) -> str:
        for name, (lo, hi) in phases:
            if lo < step <= hi:
                return name
        return "?"

    for r in rec:
        print(
            f"{r['step']:>4} {phase_of(r['step']):<22} {r['length']:>5} "
            f"{r['dt']:>8.2f} {r['peak_alloc']:>10.2f}G {r['reserved']:>8.2f}G "
            f"{r['retries']:>8} {r['ooms']:>5}"
        )
    print("=" * 92)
    print(
        f"device total VRAM: {dev_total:.2f} GiB   "
        "(reserved ABOVE this == sysmem spill)"
    )
    if trace.empty_cache_secs is not None:
        print(f"empty_cache() took {trace.empty_cache_secs:.2f}s")

    # find spill onset: first step whose reserved exceeds device total, and whether
    # retries fired
    spill = next((r for r in rec if r["reserved"] > dev_total), None)
    if spill:
        print(
            f"\nSPILL ONSET: step {spill['step']} (len {spill['length']} tok) - "
            f"reserved jumped to {spill['reserved']:.2f}G (> {dev_total:.2f}G device), "
            f"peak_alloc {spill['peak_alloc']:.2f}G, "
            f"alloc_retries={spill['retries']}, time {spill['dt']:.1f}s"
        )
    # phase medians
    import statistics

    def med_time(name: str) -> float | None:
        v = [r["dt"] for r in rec if phase_of(r["step"]) == name]
        return statistics.median(v) if v else None

    a, c, d = (
        med_time("A short (fresh)"),
        med_time("C short (post-spill)"),
        med_time("D short (post-empty_cache)"),
    )
    print("\nVERDICT:")
    if a and c:
        print(f"  A->C degradation: {c / a:.2f}x ({a:.2f}s -> {c:.2f}s)")
    if c and d:
        print(f"  C->D empty_cache: {c / d:.2f}x faster ({c:.2f}s -> {d:.2f}s)")

    # chart: aligned time series
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        # external smi
        et, ep, emem = [], [], []
        with open(ext_csv) as fh:
            for line in fh:
                p = [x.strip() for x in line.split(",")]
                if len(p) < 6:
                    continue
                try:
                    et.append(_parse_smi_ts(p[0]) - t_start)
                    ep.append(float(p[1]))
                    emem.append(float(p[3]) / 1024)
                except Exception:
                    continue
        mt = [w - t_start for (w, a_, r_) in mem.rows]
        ma = [a_ for (w, a_, r_) in mem.rows]
        mr = [r_ for (w, a_, r_) in mem.rows]

        fig, ax1 = plt.subplots(figsize=(15, 7))
        ax1.plot(mt, mr, color="#c44", lw=1.6, label="torch reserved (GiB)")
        ax1.plot(mt, ma, color="#48c", lw=1.2, label="torch allocated (GiB)")
        ax1.plot(
            et,
            emem,
            color="#888",
            lw=1.0,
            ls="--",
            label="nvidia-smi dedicated mem (GiB)",
        )
        ax1.axhline(dev_total, color="black", ls=":", lw=1.5)
        ax1.text(
            0,
            dev_total + 0.3,
            f"device ceiling {dev_total:.1f}G (reserved above = sysmem spill)",
            fontsize=8,
        )
        ax1.set_ylabel("memory (GiB)")
        ax1.set_xlabel("seconds since train start")
        ax2 = ax1.twinx()
        ax2.plot(et, ep, color="green", lw=1.2, alpha=0.8, label="power (W)")
        ax2.set_ylabel("power (W)", color="green")
        ax2.set_ylim(0, 560)
        # phase shading + step boundaries via per-step wall times
        for r in rec:
            ax1.axvline(r["wall1"] - t_start, color="#ddd", lw=0.4, zorder=0)
        for name, (lo, hi) in phases:
            steps = [r for r in rec if lo < r["step"] <= hi]
            if steps:
                x0 = steps[0]["wall0"] - t_start
                x1 = steps[-1]["wall1"] - t_start
                ax1.axvspan(x0, x1, alpha=0.05, color="blue")
                ax1.text(
                    (x0 + x1) / 2,
                    ax1.get_ylim()[1] * 0.96,
                    name.split()[0],
                    ha="center",
                    fontsize=8,
                )
        if trace.empty_cache_secs is not None:
            ec_step = next(r for r in rec if r["step"] == empty_at)
            ax1.axvline(ec_step["wall1"] - t_start, color="purple", ls="--", lw=2)
            ax1.text(
                ec_step["wall1"] - t_start,
                ax1.get_ylim()[1] * 0.5,
                "empty_cache()",
                color="purple",
                rotation=90,
                fontsize=9,
            )
        l1, lab1 = ax1.get_legend_handles_labels()
        l2, lab2 = ax2.get_legend_handles_labels()
        ax1.legend(l1 + l2, lab1 + lab2, loc="upper left", fontsize=8)
        ax1.set_title(
            "Spill mechanism: torch reserved crosses the ceiling -> "
            "power collapses (time-aligned)"
        )
        fig.tight_layout()
        png = args.out_prefix + ".png"
        fig.savefig(png, dpi=120)
        print(f"\nchart: {png}\nexternal samples: {ext_csv}")
    except Exception as e:
        print(f"(chart skipped: {e})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

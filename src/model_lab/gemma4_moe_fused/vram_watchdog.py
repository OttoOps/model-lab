"""VRAM watchdog for WSL2 training on the 32GB 5090.

Monitors torch CUDA allocator state each step and takes escalating action to prevent the
three-way deadlock that freezes the entire system: GPU spills into Windows shared memory
(WDDM), exhausting host RAM, triggering both Windows pagefile and WSL2 swap
simultaneously while the GPU stalls on PCIe page migration. The Windows compositor
starves and the UI (including mouse) freezes completely.

IMPORTANT: spill into sysmem is EXPECTED for some workloads (long SFT examples, DPO
pairs). The danger is not the spill itself but the RUNAWAY STAIRCASE: the default
allocator fragments, reserved ratchets monotonically (e.g. 15->24->37->55 GB), and the
spill grows until host RAM is exhausted. empty_cache() between steps is the primary
defense (resets the fragmentation so the next step starts fresh). The watchdog's job is
to detect when empty_cache is no longer enough - when reserved stays dangerously high
even AFTER a cache clear - and stop training before the system locks up.

The alternative regime (expandable_segments + mem_fraction cap) avoids fragmentation
entirely but CRASHES the NVIDIA driver with "device not ready" the instant it spills, so
it only works when the workload fits 100% in dedicated VRAM. The watchdog operates in
the spill-tolerant regime (default allocator, no expandable_segments).

Two interfaces so both HF Trainer (SFT) and hand-rolled loops (DPO) can use it:

    # HF Trainer (SFT)
    watchdog = VRAMWatchdog(device_gb=31.84)
    trainer = SFTTrainer(..., callbacks=[watchdog.as_trainer_callback()])

    # Hand-rolled loop (DPO)
    watchdog = VRAMWatchdog(device_gb=31.84)
    for step in range(total_steps):
        ...
        action = watchdog.check(step=step)
        if action == "stop":
            save_checkpoint(...)
            break

Escalation ladder (all thresholds are on the RESERVED metric, which tracks the allocator
pool including fragmented free blocks):
  1. cache  - empty_cache() to defragment; runs every check when reserved > cache_gb
  2. warn   - post-cache reserved is still above device_gb (spill, but manageable)
  3. stop   - post-cache reserved exceeds device_gb + spill_limit_gb (runaway)
"""

from typing import TYPE_CHECKING, Any, Protocol

import torch
from transformers import TrainerCallback

if TYPE_CHECKING:
    from transformers import TrainerControl, TrainerState, TrainingArguments


class _LogFn(Protocol):
    def __call__(self, msg: str, /) -> None: ...


class VRAMWatchdog:
    """Monitor CUDA memory and take escalating action to prevent sysmem-spill deadlock.

    Parameters
    ----------
    device_gb : float
        Dedicated VRAM in GB (RTX 5090 = 31.84). reserved > device_gb means spill.
    cache_frac : float
        Fraction of device_gb at which to start calling empty_cache() every check
        (default 0.90 = ~28.7 GB on 5090). This is the proactive defrag threshold.
    spill_limit_gb : float
        Maximum tolerated spill AFTER empty_cache (default 8.0 GB). If post-cache
        reserved exceeds device_gb + spill_limit_gb, the watchdog signals stop.
        Set higher to tolerate more spill (slower but completes), lower to be more
        aggressive about preventing the deadlock.
    log_fn : callable
        Logging function (default: print with flush).
    """

    def __init__(
        self,
        device_gb: float = 31.84,
        cache_frac: float = 0.90,
        spill_limit_gb: float = 8.0,
        log_fn: _LogFn | None = None,
    ) -> None:
        self.device_gb = device_gb
        self.cache_gb = device_gb * cache_frac
        self.spill_limit_gb = spill_limit_gb
        self.stop_gb = device_gb + spill_limit_gb
        self.log_fn: _LogFn = log_fn or (
            lambda msg: print(f"[watchdog] {msg}", flush=True)
        )

        self._cache_count = 0
        self._spill_high_water = 0.0
        self._last_log_step = -999

    def check(self, step: int = 0) -> str:
        """Check VRAM state and take action. Returns the action taken.

        On every call where reserved > cache_gb, empty_cache() is called FIRST (the
        primary defense against allocator fragmentation). Then the POST-cache reserved
        determines the escalation level.

        Returns
        -------
        "ok"    - within normal range, no action taken
        "cache" - called empty_cache(), post-cache reserved is within limits
        "warn"  - spilling into sysmem but within spill_limit_gb (logged, not fatal)
        "stop"  - runaway spill, training should save a checkpoint and exit
        """
        if not torch.cuda.is_available():
            return "ok"

        reserved_gb = torch.cuda.memory_reserved() / 1e9

        if reserved_gb < self.cache_gb:
            return "ok"

        # Defrag first - this is the primary lever against the fragmentation staircase
        torch.cuda.empty_cache()
        self._cache_count += 1
        post_cache_gb = torch.cuda.memory_reserved() / 1e9
        allocated_gb = torch.cuda.memory_allocated() / 1e9
        freed_gb = reserved_gb - post_cache_gb

        spill_gb = max(0.0, post_cache_gb - self.device_gb)
        self._spill_high_water = max(self._spill_high_water, spill_gb)

        # Runaway spill: post-cache reserved still exceeds the limit
        if post_cache_gb >= self.stop_gb:
            self.log_fn(
                f"STOP step {step}: post-cache reserved {post_cache_gb:.2f} GB "
                f"(spill {spill_gb:.2f} GB > limit {self.spill_limit_gb:.1f} GB, "
                f"allocated {allocated_gb:.2f}, freed {freed_gb:.2f}). "
                f"Saving checkpoint and exiting."
            )
            return "stop"

        # Spilling but within tolerance - log periodically
        if spill_gb > 0 and (step - self._last_log_step) >= 5:
            self.log_fn(
                f"spill step {step}: post-cache reserved {post_cache_gb:.2f} GB "
                f"(spill {spill_gb:.2f}/{self.spill_limit_gb:.1f} GB, "
                f"allocated {allocated_gb:.2f}, freed {freed_gb:.2f})"
            )
            self._last_log_step = step
            return "warn"

        # Cache freed enough, no spill or already logged recently
        if freed_gb > 0.5 and (step - self._last_log_step) >= 10:
            self.log_fn(
                f"cache step {step}: {reserved_gb:.2f} -> {post_cache_gb:.2f} GB "
                f"(freed {freed_gb:.2f}, allocated {allocated_gb:.2f})"
            )
            self._last_log_step = step

        return "cache" if spill_gb > 0 else ("cache" if freed_gb > 0.1 else "ok")

    def summary(self) -> str:
        """One-line summary of watchdog activity for end-of-run reporting."""
        max_gb = (
            torch.cuda.max_memory_reserved() / 1e9 if torch.cuda.is_available() else 0
        )
        parts = [
            f"max_reserved={max_gb:.2f}GB",
            f"cache_calls={self._cache_count}",
            f"spill_high_water={self._spill_high_water:.2f}GB",
        ]
        return " ".join(parts)

    def as_trainer_callback(self) -> "_WatchdogTrainerCallback":
        """Return a TrainerCallback that calls check() on every step end."""
        return _WatchdogTrainerCallback(self)


class _WatchdogTrainerCallback(TrainerCallback):  # type: ignore[misc]  # transformers resolves as Any
    """HF Trainer integration for VRAMWatchdog. Calls check() on_step_end and on_log."""

    def __init__(self, watchdog: VRAMWatchdog) -> None:
        self.watchdog = watchdog

    def on_step_end(
        self,
        args: "TrainingArguments",
        state: "TrainerState",
        control: "TrainerControl",
        **kwargs: Any,
    ) -> None:
        action = self.watchdog.check(step=state.global_step)
        if action == "stop":
            control.should_save = True
            control.should_training_stop = True

    def on_log(
        self,
        args: "TrainingArguments",
        state: "TrainerState",
        control: "TrainerControl",
        logs: dict[str, float] | None = None,
        **kwargs: Any,
    ) -> None:
        if logs is None or not torch.cuda.is_available():
            return
        logs["vram/reserved_gb"] = round(torch.cuda.memory_reserved() / 1e9, 3)
        logs["vram/allocated_gb"] = round(torch.cuda.memory_allocated() / 1e9, 3)
        logs["vram/max_reserved_gb"] = round(torch.cuda.max_memory_reserved() / 1e9, 3)

    def on_train_end(
        self,
        args: "TrainingArguments",
        state: "TrainerState",
        control: "TrainerControl",
        **kwargs: Any,
    ) -> None:
        self.watchdog.log_fn(f"run complete. {self.watchdog.summary()}")

# Training a Gemma-4 MoE Entirely in VRAM on One RTX 5090: Cracking the WSL2 Spill

How we took a 19B Gemma-4 mixture-of-experts model from "mysteriously crawling at 160W" to
SFT + DPO running **entirely in dedicated VRAM** on a single 32GB RTX 5090 under WSL2 — and the
allocator, telemetry, and gradient tricks that got us there.

> **TL;DR.** A 32GB card can train a 19B 4-bit QLoRA MoE *fast* if — and only if — you keep the
> work inside dedicated VRAM. The enemy isn't model size; it's the **PyTorch caching allocator
> fragmenting until your working set gets exiled to system RAM over PCIe.** The fixes:
> `expandable_segments:True` for the forward-fits-in-VRAM case (SFT), and a **gradient
> decomposition that halves peak memory** for the case that doesn't (DPO). Along the way we learned
> that on WSL2 your VRAM gauge lies, your GPU-utilization number lies, and the only honest
> real-time signal is **power draw**.

---

## The hardware reality

- **GPU:** RTX 5090, **31.84 GiB** usable dedicated VRAM (32607 MiB).
- **Model:** Gemma-4 19B (REAP-pruned), fused-MoE, 4-bit NF4 QLoRA (woct0rdho fused-expert kernels).
- **Host:** Windows 11 + WSL2 (Ubuntu), CUDA 13, torch 2.10, trl 1.5.1, transformers 5.9.0.
- **Goal:** SFT then DPO of an RLM (Recursive Language Model) orchestrator, all local.

The 4-bit weights are ~10GB resident. A single SFT sequence's activations (under gradient
checkpointing) peak around **25.5GB** for our longest 6,332-token example. That *fits* in 32GB with
room to spare. So why did training crawl?

---

## Act 1 — The smoke test that lied

We validated the training stack with a 2-step "smoke": run two optimizer steps, confirm the loss
moves, check VRAM. It reported **~19.5GB peak — "plenty of headroom."** We launched the full run.

VRAM climbed to **30GB**. Then it pinned at the ceiling and the whole run slowed ~6x.

The smoke wasn't wrong; it was **measuring the wrong thing.** Our dataset's token lengths are
long-tailed — median 1,252, but a tail out to 6,332. Two steps drew from the short head, so 19.5GB
was the **floor**, not the peak. Peak VRAM with batch size 1 is set by the *single longest sequence*
ever processed, and a 2-step smoke can't sample a long tail.

> **Lesson 1 — A capacity smoke must run the worst case, not an arbitrary sample.** Sort by length
> descending and push the longest examples through *first*. We built `src/model_lab/ops/vram_probe.py` to do
> exactly this: it feeds the longest example through one real training step and reports the
> allocator high-water mark, turning "will this fit?" into a 2-minute deterministic check *before*
> an overnight commitment.

This is also a corollary of a rule already in our notes that we'd forgotten to apply: *validate with
a sustained run, not a burst.* A burst measures the floor.

---

## Act 2 — The spill, and why every gauge lied

When dedicated VRAM fills on WSL2, the NVIDIA WDDM driver doesn't OOM — it **oversubscribes into
shared system memory.** Your allocations succeed, but any tensor that lands in sysmem is now across
the PCIe bus. The GPU spends its time *waiting on page migration* instead of computing.

Here's the trap: **every metric you'd naturally watch is blind to this.**

| Signal | What it showed during the spill | Reality |
|---|---|---|
| `nvidia-smi` `memory.used` | pinned at ~32GB, "full but fine" | **Cannot see the sysmem overflow** — caps at dedicated total |
| GPU **utilization** | 96-100% | **Lie.** Util counts "work scheduled," not SMs busy. The GPU was stalled. |
| GPU **temperature** | cool, 56-64°C | Not thermal throttling (a throttling GPU is *hot*) |
| GPU **power** | **450-500W → 130-160W** | **The truth.** A cool GPU pulling 160W is *starved*, waiting on the bus. |

The single most useful diagnostic was **power draw collapsing** while memory pinned and temperature
stayed low. That's the unmistakable fingerprint of a starved GPU, and it's the opposite of
throttling. We captured the transition at 10Hz: power fell from **405W to 132W in ~1.2 seconds** the
instant `memory.used` jammed the ceiling.

Two honest in-process signals *do* see through it:

- **`torch.cuda.memory_reserved()` can climb ABOVE the device total.** When the allocator
  oversubscribes, it still counts the sysmem-backed blocks as reserved — so `reserved > 31.84GB` is
  the exact, quantified spill that nvidia-smi hides.
- **The Windows "GPU Adapter Memory \ Shared Usage" WDDM counter** is the ground truth, and — neat
  trick — **you can read it from inside WSL2 via interop**: `powershell.exe "(Get-Counter '\GPU
  Adapter Memory(*)\Shared Usage')..."`, written to `C:\...` and read back through the Windows drive mount. No
  Windows agent required.

> **Lesson 2 — On WSL2, watch power and `memory_reserved()`, not the VRAM gauge or utilization.**
> We wired a PID-tracked sampler (`scripts/ops/gpu_telemetry.sh`, a single `nvidia-smi --loop` process)
> so every training run logs power/util/clocks alongside the loss.

---

## Act 3 — The root cause: allocator fragmentation, not model size

We built an instrumented experiment (`src/model_lab/experiments/spill_experiment.py`) that runs short and long
examples through one process while sampling torch's allocator counters at 50Hz and power at 10Hz,
all time-aligned. The per-step trace was decisive:

```
step  len    time    peak_alloc   reserved   retries
1-20  748    0.68s   14.9G        15.55G     0      <- fresh shorts, fast
21    4569   3.7s    20.0G        23.9G      0
22    5235   27s     21.9G        30.5G      0      <- approaching ceiling, slowing
23    5298   57s     22.1G        37.2G      0      <- SPILL: reserved > 31.84G device
24    5918   69s     24.0G        45.5G      0
25    6332   78s     25.5G        55.1G      0      <- peak
26-35 748    4.8s    14.9G        55.1G      0      <- shorts now 7x SLOWER, pool still 55G
```

Read that carefully. Four findings, each one overturning an assumption:

1. **It's a staircase, not a cliff.** `reserved` ratchets up one notch per *larger* example
   (15.5 → 24 → 30 → 37 → 46 → 55GB) and **never releases.** The "sudden" spill in Task Manager is
   just the moment `reserved` first crossed 32GB and power collapsed.
2. **No single example needs more than ~25.5GB** (`peak_alloc` at the 6,332-token max). 25.5GB
   *fits* in 31.84GB. **The spill is 100% allocator fragmentation** — monotonically growing
   allocations leaving unusable free blocks — not intrinsic memory need.
3. **The bloat poisons cheap work.** Short steps that needed 14.9GB ran 7x slower (4.8s vs 0.68s)
   purely because they inherited a 55GB reserved pool, much of it sysmem-backed.
4. **`num_alloc_retries = 0` throughout.** The stall isn't allocator retry/thrash — it's pure PCIe
   page migration on sysmem-resident blocks. (This corrected our guess that retries would fire.)

A timeline plot made the cumulative nature obvious: the **fast-step floor rose from 5s to 24s** over
the run. Even all-short batches stopped being fast once the pool had fragmented up to the ceiling.
An aggregate histogram had *hidden* this — averaging over time buried the trend. (Lesson 2.5: plot
the timeline, not just the distribution.)

---

## Act 4 — The SFT fix: `expandable_segments`, and the ban that wasn't

PyTorch ships a fix for exactly this fragmentation:
`PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`. It uses CUDA's virtual-memory APIs
(`cuMemCreate`/`cuMemMap`) so a segment **grows in place** instead of the allocator reserving fresh
ever-larger blocks that fragment.

There was a problem: our own docs **banned it** — a prior session hit `CUDA error: device not ready`
and wrote "never set expandable_segments." But that note also called it "a red herring I added while
chasing an OOM," and the stack had since changed. So instead of trusting the ban, we **tested it** in
the isolated harness. Result:

| | **default allocator** | **expandable_segments:True** |
|---|---|---|
| `reserved` peak | **55.1 GB** (23GB in sysmem) | **27.5 GB** (fits!) |
| 6,332-token step | **78.5s** | **5.1s** (~15x) |
| short steps after a long one | 4.8s | 0.7s |
| total 45 steps | ~317s | **~53s** (~6x) |
| crash | (spilled, slow) | none |

`reserved` stayed at **27.5GB** — it tracked actual need instead of ratcheting to 55GB. Everything
ran in dedicated VRAM at full power. The "ban" was a stale artifact of the *old* stack.

**But the ban wasn't pure superstition — there's a real, sharp nuance.** When we later let
`expandable_segments` actually *spill* (a workload exceeding 32GB), it crashed with the exact
"device not ready" fault from the original note. The CUDA VMM mapping **cannot oversubscribe into
WDDM shared memory.** So:

> **Lesson 3 — `expandable_segments` and the WSL2 sysmem spill are mutually exclusive.**
> - **Fits in dedicated VRAM** (e.g. SFT) → `expandable_segments:True`: zero fragmentation, fast.
> - **Must spill** (a single step truly exceeds 32GB) → **default allocator** (it spills gracefully,
>   just slow); `expandable_segments` *faults* the instant it spills.
>
> The accurate rule isn't "never use it" — it's "use it precisely when you never spill."

With this, SFT runs end-to-end in VRAM. Because the allocator strategy doesn't touch the math, we
even resumed a half-finished run from its checkpoint with `expandable_segments` on — numerically
identical, just no longer crawling.

---

## Act 5 — The DPO wall, and a gradient that fits where the graph doesn't

DPO was harder. Its loss compares a **chosen** and a **rejected** completion:

```
loss = -logσ( β · ((logp_chosen − ref_chosen) − (logp_rejected − ref_rejected)) )
```

The natural implementation forwards both sides, holds **both** computation graphs live, and does one
backward. For 8,192-token pairs that's **~2× a single sequence — over 50GB at backward.** No
allocator trick helps: it's a single step's intrinsic peak. Even allowing the sysmem spill, it
hard-OOMed, because on WSL2 the spill is **bounded by the WSL2 VM's RAM allocation** (ours was 30GB;
a prior working run had set it to 48GB).

The escape is to notice the DPO loss **decomposes exactly.** With `z` the margin inside the sigmoid:

```
dL/d(logp_chosen)   =  β·(σ(z) − 1)  ≡  g      (a scalar!)
dL/d(logp_rejected) = −β·(σ(z) − 1)  = −g
```

So `dL/dθ = g · d(logp_chosen)/dθ − g · d(logp_rejected)/dθ`. We can reproduce that **without ever
holding both graphs at once**:

1. Two cheap **`no_grad`** forwards to get the logp *values* → compute the scalar `g`.
2. Re-forward chosen → `(logp_chosen · g).backward()` — frees that graph.
3. Re-forward rejected → `(logp_rejected · −g).backward()`.

Only **one** graph is ever live, so peak drops to ~one sequence (~26GB) and **every pair fits in
dedicated VRAM.** Cost: two extra `no_grad` forwards per pair — cheap, and *far* cheaper than the
spill it replaces.

### Proving it's identical (because gradient math deserves a proof)

We didn't trust the decomposition on faith. `src/model_lab/experiments/verify_dpo_grad.py` runs the *current*
combined-backward **twice** (A1, A2 — the bf16/grad-checkpoint nondeterminism floor) and the new
separate-backward once (B), then compares the full 197M-parameter gradient vectors:

```
NOISE FLOOR  |A1-A2|/|A1| = 1.757e-03    max|A1-A2| = 4.45e-03
TEST         |A1-B |/|A1| = 1.757e-03    max|A1-B | = 1.52e-03
loss: combined 0.693147 / 0.693147   separate 0.693147   (bit-identical)
VERDICT: IDENTICAL (within noise floor)
```

Separate-backward differs from the combined path by **no more than the combined path differs from
itself** across two runs — i.e., only floating-point noise, zero systematic error. With that proof
in hand, DPO runs entirely in VRAM at 500W+.

> **Lesson 4 — When a single step's graph is the bottleneck, look for a gradient decomposition
> before you reach for more hardware.** Many pairwise/contrastive losses (DPO, IPO, margin losses)
> have a scalar coefficient structure that lets you backward each branch independently. Prove
> equivalence against a noise floor, not against zero.

---

## The reusable decision table

For training large models under WSL2 memory pressure:

| Situation | Allocator | Extra |
|---|---|---|
| Single step fits in VRAM, fragmentation is the problem | `expandable_segments:True` | none |
| Single step fits, but you can't use VMM for some reason | default | `empty_cache()` every N steps to defragment |
| Single step genuinely exceeds VRAM | default (graceful spill) | shrink the step (gradient decomposition / lower seq len) — don't rely on spill |
| You must spill and it OOMs | — | the spill is bounded by your **WSL2 VM RAM** (`.wslconfig memory=`), not host RAM |

And the iron rule: **`expandable_segments` XOR spill.** Never both.

---

## What we built

- `src/model_lab/ops/vram_probe.py` — worst-case capacity probe (longest example → 1 step → high-water mark).
- `scripts/ops/gpu_telemetry.sh` — PID-tracked power/util/clocks sampler (+ Windows Shared-Usage via interop).
- `src/model_lab/experiments/spill_experiment.py` — instrumented spill harness (50Hz torch counters + 10Hz power, time-aligned).
- `src/model_lab/experiments/verify_dpo_grad.py` — noise-floor gradient-equivalence proof.
- `EmptyCacheCallback` + `--empty-cache-pairs` — periodic defragmentation hooks.
- Separate-backward DPO loop — the gradient decomposition above.

## The debugging lessons (the part that generalizes)

1. **Smoke the worst case.** A burst over easy inputs measures the floor and reads as "all clear."
2. **Pick the honest instrument.** On WSL2, power tells the truth; VRAM and utilization don't.
3. **Plot the timeline, not the histogram.** Aggregates hide cumulative degradation.
4. **Measure before you argue.** Nearly every assumption we held — "the smoke is representative,"
   "the example is just too big," "expandable_segments is forbidden," "empty_cache will fix it" —
   was overturned by the next measurement. The data was always there; we just had to look at it
   instead of theorizing.
5. **Prove the risky change.** A gradient rewrite gets a numerical equivalence proof, not a vibe.

## What this unlocks

A 19B Gemma-4 MoE, SFT **and** DPO, **entirely in dedicated VRAM on a single 32GB RTX 5090** — no
sysmem spill, full power, all training data retained. The same playbook (worst-case probe →
power-truth telemetry → `expandable_segments` when you fit → gradient decomposition when you don't)
should generalize to any large MoE you're trying to fit on a single consumer card.

---

*Companion to `docs/blog/moe-4bit-port.md` (the fused-MoE 4-bit port) and `docs/blog/moe-4bit-casestudy.md`.
Reproduce the experiments with the scripts above under `LD_LIBRARY_PATH=/usr/local/cuda-13/lib64`.*

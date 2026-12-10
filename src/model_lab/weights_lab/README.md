# weights_lab

This package is the tooling for the weights lab, which tries to improve the Qwen4-35B-A3B UD-Q4_K_XL quant by editing its weights directly. It holds the file pins, the byte measurements and the speed and fit band that every later step reads. The manifest and byte map run on the CPU; the speed and fit runs need the GPU lane.

## Setup

The lab's pins live in `src/model_lab/weights_lab/requirements.txt` rather than `pyproject.toml`, and install into the repo's `.venv`, which the first line creates when the trainer setup has not:

```bash
[ -d .venv ] || ~/.local/bin/uv venv .venv --python 3.13
~/.local/bin/uv pip install --python .venv/bin/python -r src/model_lab/weights_lab/requirements.txt
VIRTUAL_ENV=$PWD/.venv .venv/bin/maturin develop --release -m src/model_lab/weights_lab/kquant_rs/Cargo.toml
```

The last line builds the Rust codec in `kquant_rs/` and installs it into the venv as the `wl_kquant` module (ADR-0010). `gguf_io` imports it, so rerun that line after any change under `kquant_rs/`. It calls `cargo`, which is the cargo-lane shim on this machine.

`gguf` installs from the serving fork's `gguf-py` at the commit `manifest.yaml` records as `serving-fork`, so the reader matches the llama.cpp build the baselines ran on. The `dev` group in `pyproject.toml` pins `gguf` and `numpy` the same way, so that CI's `uv sync --locked --dev` can type-check and test the lab.

## Manifest

`manifest.yaml` pins every model file by sha256, along with the llama.cpp commits the baselines ran on. `datasets` pins the tier-0 sources and `harnesses` the vendored tools. The `seeds` and `splits` sections are empty, and later PRs fill them as they freeze those pieces.

```bash
.venv/bin/python -m model_lab.weights_lab.manifest validate   # schema only
.venv/bin/python -m model_lab.weights_lab.manifest verify     # size and sha256 of every file on disk
```

`verify` caches each hash in `~/.cache/weights_lab/sha256.json`, keyed by path, size and mtime, so a rerun hashes only new or changed files. The first full run reads about 160 GB.

Hashing the files turned up three things the issue did not expect:
- The local UD-Q4_K_XL shard 1 predates the MTP graft. I downloaded it on 2026-12-05 at revision `85a5118`. Unsloth grafted the updated MTP module in on 2026-12-07, and the current revision, `3260a77`, serves a file of the same size with a different hash. The 262k profile never loads the MTP block, so the baselines stand if the graft left the main weights alone, which I have not checked byte for byte.
- UD-Q4_K_XL shard 2 holds only the IQ4_NL engram table, and I never downloaded it, because serving passes the Q8_0 table with `--shard` in its place. The manifest pins shard 2 by its Hugging Face LFS hash with `present: false`. The IQ4_NL-vs-Q8_0 easy alternative will need it on disk.
- BF16 comes in three shards, the third holding only the BF16 engram table.

## Byte map

```bash
.venv/bin/python -m model_lab.weights_lab.bytemap --model ud-q4_k_xl            # profile serve-262k
.venv/bin/python -m model_lab.weights_lab.bytemap --model bf16
.venv/bin/python -m model_lab.weights_lab.bytemap --model bf16 --profile bf16-kld
.venv/bin/python -m model_lab.weights_lab.bytemap --model ud-q4_k_xl --check    # compare with the committed map
.venv/bin/python -m model_lab.weights_lab.bytemap path/to/a.gguf path/to/b.gguf  # any qwen4exp shard set, first shard first
```

For each tensor the byte map records its type, shape, data offset, size, placement and the bytes one decoded token reads from it. Placement is GPU, CPU or not loaded. The byte map goes to [`docs/weights-lab/bytemaps/`](../../../docs/weights-lab/bytemaps/) as `<model>.<profile>.json` plus a summary, `<model>.<profile>.md`, which lists every assumption behind the per-token numbers.

`profiles.py` parses each profile from the exact launch flags of a real run:
- `serve-262k` comes from `~/qwen4-bench/eval/lcb_job.sh`, the LiveCodeBench baseline server at the 262k cap, because `models/rlm-models.ini` has no active Qwen4 section to take it from.
- `bf16-kld` comes from `~/qwen4-bench/eval/kld.sh`, the BF16 `llama-perplexity` reference run with `-ncmoe 30`.

The BF16 byte map under `serve-262k` puts 65 GiB on the GPU, which this card cannot hold. It exists so the per-token numbers compare like for like. `bf16-kld` is the placement BF16 runs with on this machine.

| | UD-Q4_K_XL, serve-262k | BF16, serve-262k |
|---|---|---|
| file bytes | 43.29 GiB | 105.06 GiB |
| GPU-resident | 22.46 GiB | 65.30 GiB |
| CPU-resident | 20.27 GiB | 38.15 GiB |
| bytes read per token | 2.89 GiB, all but 2 KiB on the GPU | 6.23 GiB |

The weights-lab edit toolkit can call `model_lab.weights_lab.bytemap.build_bytemap` for the same `ByteMap` these files come from.

## Speed and fit band

`speedrun.py` measures a model's speed and VRAM under a serving profile, and `band.py` turns the runs into a stock-vs-stock noise band, a fit verdict, or a comparison against a stored band. The keep/revert rule uses the stored band as its speed and fit gate.

One command measures any manifest model against any other, A against B, in the order AB BA AB BA that `~/qwen4-bench/linux/run_ab.sh` uses:

```bash
bash src/model_lab/weights_lab/bench/measure.sh <session-dir> <a: model[:drafter]> <b: model[:drafter]> [band.json]
```

- A and B are manifest model ids, each with an optional drafter id after a colon, and `PROFILE` picks a profile from `serve.py`'s `SERVER_PROFILES` (default `serve-262k`).
- With A and B the same (model, drafter and pins), the session is an A/A run, and `measure.sh` writes `band.json` and `band.md` into the session. `band build` refuses a session whose arms differ.
- With a band, B is the candidate, and `measure.sh` writes `compare.json` and `compare.md`: B's median paired change on each metric against the band's width. A must be the band's baseline (same model, drafter, pins and profile), and each case must run at the band's depth.

It runs for about an hour and a half of GPU time, so start it as a transient unit, which queues in the GPU lane on its own:

```bash
systemd-run --user --unit=wl-speed-<name> -p LimitNOFILE=1048576 -p CPUWeight=10000 \
  --working-directory="$PWD" --setenv="PATH=$PATH" bash -c "{ \
  scripts/ops/gpu_telemetry.sh start $PWD/logs/gpu_telemetry-wl-speed-<name>.csv; \
  bash src/model_lab/weights_lab/bench/measure.sh docs/weights-lab/speed/<name> \
    q4_k_s-hcq8:dflash2-q8_0-mv48k <candidate>:dflash2-q8_0-mv48k docs/weights-lab/speed/hcq8-aa/band.json \
  || echo FAILED; scripts/ops/gpu_telemetry.sh stop; } >> $PWD/logs/wl-speed-<name>.log 2>&1"
```

Other agents' CPU jobs halved `llama-bench` decode during the first runs, and `bench_quiesce.sh` pauses only C/C++ builds, so each run also samples, every 2 s, the runnable threads outside its own process tree. When their mean reaches `WEIGHTS_LAB_LOAD_MAX` (default 4), the pair is contended: its files move to `raw/contended/` and `measure.sh` reruns it, up to `RETRIES` (3) times. Before each lane request it waits, for up to an hour, until that count is below the limit. The log ends in `DONE` or `FAILED`, and the exit status matches. A rerun of the same command checks that the session holds the same arms, profile and pins, then skips the pairs that already have uncontended results. Before each pair it checks the model and drafter files against their manifest pins. `init` refuses ports 8080 and 8084.

Each session holds, per pair, two server runs and then two `llama-bench` runs, each pair inside one `gpu-policy run` lane hold:
- **Server runs** start llama-server (`serve.py`'s `serve-262k`: the `lcb_job.sh` flags plus the environment `run_ab.sh` gives `bench2.sh`) on port 8092, tee its log to `/tmp/llama-server.log`, and send `bench2.sh`'s four cases plus three depth cases at 32k, 128k and 262k tokens. Each case records llama-server's `timings` (`prompt_n`, `prompt_ms`, `predicted_n`, `predicted_ms`, `draft_n`, `draft_n_accepted`) and the peak `nvidia-smi` memory while it ran, with the desktop resident.
- **`llama-bench` runs** measure pp512 and tg128 at depths 0, 32k, 128k and 262k for the target alone (no drafter; random tokens).

The depth prompts use `bench2.sh`'s synthetic archival dataset. `prompts.py` regenerates its 76k request byte for byte and sizes the deeper ones with the server's own tokenizer.

Metrics:
- `ms_per_cycle` is `bench2.sh`'s ms per spec cycle, ms per token times mean accepted length. Mean length comes from the timings, `(predicted_n - 1) / (predicted_n - 1 - draft_n_accepted)`. `bench2.sh` reads the server log's `mean len` instead, which also counts a verification step the token limit cuts short, so the two differ by up to 0.4% (3.747 against 3.76 for hcq8 at 128k).
- `acceptance` is `draft_n_accepted / draft_n`.
- The band of a metric is the largest A/A pair change, in percent. A candidate is `within` when its median paired change is no larger.

The fit verdict follows the native-Linux fit rule. It takes the peak memory used during the 262k case, desktop included, and adds 1024 MiB for the :8084 bge-m3 server, which every :8080 profile is sized with resident. When `localai-llama-embed-gpu.service` was running during the run, the peak already holds bge-m3, so the verdict does not add the 1024 MiB again. At least 1024 MiB left of the 32607 MiB card is `PASS`, 512 to 1024 MiB is `MARGINAL`, and less than 512 MiB, an out-of-memory failure in any run (kept in `raw/failure-server-<run>.<time>.json`), or no finished 262k case, is `FAIL`. The 4-5 GiB margin the :8080 262k profile was designed with guarded against WSL2's WDDM spill, which native Linux does not have, and `nvidia-smi` counts memory exactly here.

`llama-bench` cannot load the engram table, which comes as a separate `--shard`. `bench/build_llama_bench.sh` exports `serving-fork` with `git archive`, applies `bench/llama-bench-shard.patch` to give `llama-bench` a `--shard` flag, and builds `llama-bench` and `llama-server` into `~/.cache/weights-lab/` with the snapshot flags, along with the `llama-quantize` and `llama-imatrix` binaries that the requant and imatrix plans call. `bench/qwen4-bench/` holds verbatim copies of the speed thread's scripts, pinned by sha256 in the manifest's `harnesses`, because `~/qwen4-bench` is not a git repo.

## Tier-0 screen

`tier0/` scores a candidate GGUF against stock hcq8 in a few minutes, and the keep/revert rule runs it on every edit. It writes `report.json` and `report.md`:

```bash
systemd-run --user --unit=wl-tier0-<name> -p LimitNOFILE=1048576 \
  --working-directory="$PWD" --setenv="PATH=$PATH" bash -c "{ \
  scripts/ops/gpu_telemetry.sh start $PWD/logs/gpu_telemetry-wl-tier0-<name>.csv; \
  .venv/bin/python -m model_lab.weights_lab.tier0 screen <candidate shard 1> \
  && echo DONE || echo FAILED; scripts/ops/gpu_telemetry.sh stop; } >> $PWD/logs/wl-tier0-<name>.log 2>&1"
```

- `screen` takes the candidate's first shard and writes its report into that run's directory under `~/.cache/weights-lab/tier0/`, or into `--out`. Every run gets its own directory, named by the hash of all the candidate's shards. The stock engram table is passed with `--shard` unless you give your own. `--bf16` adds the short-window KLD against BF16.
- `--items 3765,arc196_a,...` replaces the self-contrast item list. A later change freezes the list. Each item list gets its own spec and its own stock baseline.
- Each llama-tap run asks for its own `gpu-policy run --need 24000 --wait` lane hold, so the command queues by itself. `--no-lane` drops the wrapper, for a caller that already holds the lane: CUDA works only inside one.
- `baseline` scores stock once and keeps its full-vocab reference, 30.7 GB (28.6 GiB) for the current spec, under `~/.cache/weights-lab/tier0/<model>/<spec>/`. It checks free space before scoring and writes a new generation directory. Once that is complete, it points the `stock` symlink at it with one atomic rename. A screen pins the generation it validated with that generation's own lock, so it keeps it until it finishes, and it holds no stock lock while it waits for the GPU lane. A replaced generation that a screen still pins is removed by a later baseline. `screen` refuses to run without a baseline, or with one made from different stock shards, tap source, run arguments or vocabulary. It also refuses a candidate whose vocabulary differs from stock's. The screen works out the files the pinned loader will open the way the loader does: split names from shard 1's prefix, given files replacing them by name, other given files as extras, and missing splits skipped only when an extra holds just the per-layer embedding table. It refuses when the loader would open a file that was not given, or a shard path with a comma or quote (llama.cpp splits `--shard` values on commas), hashes the resolved list, and checks after scoring, the BF16 pass included, that the list still resolves the same and that no file's device, inode, size or timestamps changed. `run.extra_args` in `tier0.yaml` accepts only offload, attention, thread, mmap and KV-cache-type flags, so no argument can name another model file. llama-tap runs without inherited `LLAMA_*`, `GGML_*`, `CUDA_*` and `NVIDIA_*` variables, and the fingerprint records that filter. A real `stock` directory from an older layout stops `baseline` until you move it aside. Stale generations from dead runs are removed under the stock lock before the spec is written and before the free-space check, and a baseline that dies before its generation goes live removes that generation and its temporary link. `build` tokenizes the sources and writes the spec on the CPU. `verify` checks every source against its manifest pin.

The screen has three parts:
- **Self-contrast hot spots.** Stock's own PASS and FAIL traces on the item list, teacher-forced, in 2048-token windows. A FAIL window ends at its `</think>`, and each PASS trace gets one window per rushing-FAIL depth, so every stop is compared with PASS tokens at its own depth. A FAIL is rushing when its reasoning is at most half the median PASS length. The report gives the `</think>` log-prob and margin at each rushing FAIL's stop, plus the log-survival across the window, the PASS-minus-FAIL reward margin per item, and the shift at stock's decision tokens (`|margin| < 1`).
- **Drift guard.** KL(stock‖candidate) and KL(candidate‖stock), the second a lower bound (see the tier-0 README), same-top-1 rate, ΔNLL, and 32-token greedy agreement on five slices. Standard errors are cluster-robust (CR1), with one cluster per sequence.
- **BF16 check (optional).** KLD against `ref-bf16.kld` on wikitext chunks at c=512, the way llama-perplexity scores them.

`tier0.yaml` defines the slices, and `docs/weights-lab/tier0/README.md` documents them along with the stock results.

`llama-perplexity` cannot score a chosen range of a chat transcript or return the log-prob of a token it did not pick, so the screen uses its own tool. `tier0/build_tap.sh` exports `serving-fork` with `git archive`, adds `tier0/tap/` as `tools/tap` and builds `llama-tap` into `~/.cache/weights-lab/llama-tap-<commit>-<source sha>`. `runner.py` finds the build by its source sha and stops with the build command when it is missing. The manifest's `harnesses` pins all three sources.

`tier0.perturb` adds Gaussian noise to one Q4_K tensor of a `gguf_io` working copy under `~/.cache/weights-lab/tier0/work`, screens the copy, and deletes it unless you pass `--keep`.

## Tier-1 eval harness

`tier1/` runs the tier-1 suites against stock or a candidate GGUF served by llama-server under `serve-262k`. EvalScope 1.15.1 runs LiveCodeBench, GPQA Diamond, MMLU-Pro, IFBench, BFCL v4 and MRCR over chat completions; lm-evaluation-harness 0.4.13 runs RULER at 32k, 128k and 262k. Every multiple-choice suite runs generatively. `docs/weights-lab/tier1/README.md` lists the suites, their sizes, and each place the harness departs from upstream.

```bash
.venv/bin/python -m model_lab.weights_lab.tier1 env      # hash-locked harness venvs, IFBench checkout, NLTK data
.venv/bin/python -m model_lab.weights_lab.tier1 fetch    # download and verify the pinned datasets
systemd-run --user --unit=wl-tier1-<name> -p LimitNOFILE=1048576 \
  --working-directory="$PWD" --setenv="PATH=$PATH" bash -c "{ \
  scripts/ops/gpu_telemetry.sh start $PWD/logs/gpu_telemetry-wl-tier1-<name>.csv; \
  .venv/bin/python -m model_lab.weights_lab.tier1 run --suites all --tier smoke --model <manifest id> \
  && echo DONE || echo FAILED; scripts/ops/gpu_telemetry.sh stop; } >> $PWD/logs/wl-tier1-<name>.log 2>&1"
```

- `run` prepares every selected suite on the CPU, then generates inside one `gpu-policy run --need 26000 --wait` lane hold, then grades on the CPU after the server has stopped. `--suites` takes a comma list or `all`, `--tier` is `smoke` or `full`, `--repeats` sets samples per item, and `--seed` the sampling seed root (random when omitted, always recorded). `--publish <dir>` copies the summary, report and per-suite scores and calls out of the run directory.
- The model is a manifest id, so its files are verified against their pins before the server starts. The server runs `serve.server_command` on `--port` (8092 by default, never 8080 or 8084) with the profile's drafter, its log teed to the run directory and `/tmp/llama-server.log`. The launched server gets `LLAMA_SERVER_SLOTS_DEBUG=1`, without which `/slots` leaves out the rendered prompt the effort check reads. It also gets `--ctx-checkpoints 0`, since the pinned fork aborts on a DFlash2 checkpoint when a multi-turn prompt reuses the cache. `--upstream host:port` uses a server that is already running, which must have it too, and launches nothing; its `/props` `model_path` must be an absolute path to the plan model's first file, so `--upstream` assumes a server on this machine (other shards are not visible there). A rerun with the same `--out` resumes only when the plan is identical, and the plan records the manifest's sha256, so `generate --plan` and `grade --plan` refuse a manifest that changed. `generate --plan` and `grade --plan` rerun one phase; generation skips suites that finished.
- The harness venvs live under `~/.cache/weights-lab/tier1/venv-<name>-<lock sha>`, built with `uv pip sync --require-hashes` from `tier1/env/*.lock`. The drivers in `tier1/drivers/` run inside them with `python -I`, no CUDA device and the Hugging Face hub offline, so every dataset comes from the manifest pins.

Every request passes through a proxy (`tier1/proxy.py`) between the harness and llama-server:
- It rejects a request whose sampler fields differ from the suite's: temperature 1.0, top_p 0.95, top_k 20, min_p 0, presence_penalty 0, the suite's `reasoning_effort` (`high`, `xhigh` for LiveCodeBench), a 262,144-token reasoning budget and 393,216 max tokens.
- It caps max tokens and the reasoning budget so the prompt, the reasoning and an answer reserve fit the 282,624-token context, counting the prompt with the server's own template and tokenizer, and it sets a seed derived from the run seed, the prompt and the repeat.
- After each response it reads `/slots` back and checks the sampler the server ran: the five sampler fields, `n_predict`, the seed, and the reasoning effort in the prompt the server rendered. Any mismatch fails the suite. The server does not echo the reasoning budget, so a probe at startup sends a 64-token budget and checks that the reasoning stopped there.
- Each call goes to `calls.jsonl` with the full response, token counts and timings.

Grading starts only after generation has finished and the server has stopped. `check-graders` runs each suite against a CPU stub server, swaps in gold answers and then empty ones, regrades, and requires 100% and 0% on every item. It writes `docs/weights-lab/tier1/grader-checks.json`.

`tier1/stats.py` holds the analysis: unbiased pass@k (Chen et al. 2021), cluster-robust (CR1) standard errors, the Miller (2024) power analysis with between- and within-item variance, constructive and destructive flips against stock, the rushing rate (reasoning under 2,000 characters), the budget-exhaustion rate (a generation that stopped on `length` or used its whole token cap), and tokens and wall-clock per solve.

## Tensor I/O and the K-quant codec

`gguf_io.py` opens the GGUF files of one model as a `ShardSet` indexed by tensor name. For hcq8 that is shard 1 plus the Q8_0 engram file that serving passes with `--shard`. It reads a tensor's raw bytes, or its values as float32, for the whole tensor or a block range. The Rust codec below dequantizes `Q4_K`, `Q5_K`, `Q6_K` and `Q8_0`, and gguf-py every other type. A whole-tensor read fills a buffer the caller can pass, such as a disk-backed memmap, because the Q8_0 engram table decodes to 76 GiB of float32. Writes go into a working copy, through a writable memory map or, for the round trip, `pwrite` on descriptors checked against the file the set indexed. They keep the tensor's type and byte size, so every offset in the file stays the same. `ShardSet.working_copy` makes that copy, as a reflink where the filesystem allows, in a new owner-only directory with owner-only files. A writable open accepts only the files a working copy made, matched by inode number and inode generation and opened without following links, and refuses by inode any file the manifest pins, the copy's sources, and any file with a second hard link.

`kquant.py` unpacks `Q4_K`, `Q5_K`, `Q6_K` and `Q8_0` blocks into their fields and packs them back. The fields are `d`, `dmin`, the 6-bit sub-block scales and mins, and one code per weight. Every bit of these layouts carries a field, so `pack(unpack(raw))` returns `raw` for any bytes. `encode` puts new float values onto a block's existing grid with the scales fixed. Each weight takes the nearest code, and the current code wins a tie, so re-encoding a block's own dequantized values changes nothing.

`gguf_io` itself runs the Rust port of that codec, `wl_kquant`, from `kquant_rs/`. It reads each file's tensor table without loading the metadata. It dequantizes `Q4_K`, `Q5_K`, `Q6_K` and `Q8_0` ranges, and `wl_kquant.requantize` re-encodes float32 or float64 values onto a block's grid. Its output is byte-identical to `kquant.py` and gguf-py, which stay in the tests as the oracle (`tests/test_weights_lab_rust.py`).

The round trip runs every block of a shard set through unpack, re-encode and pack, writes it back in place in a working copy, and compares the copy's sha256 with the stock file's. Each chunk of up to 2M weights is read with `pread`, converted in Rust and written back with `pwrite`, on 4 threads by default (`--jobs`). Each thread opens its own descriptors and holds one chunk buffer, so the process stays near 200 MB. Every long run still goes in a capped transient unit, so it cannot crowd the desktop:

```bash
systemd-run --user --unit=wl-gguf-roundtrip -p LimitNOFILE=1048576 \
  -p CPUQuota=400% -p MemoryMax=8G --working-directory="$PWD" \
  .venv/bin/python -m model_lab.weights_lab.gguf_io roundtrip \
  /srv/models/unsloth-qwen4-35b-a3b-gguf/Q4_K_S-hcq8/Qwen4-35B-A3B-Q4_K_S-hcq8-00001-of-00002.gguf \
  --work-dir <dir with room>
.venv/bin/python -m model_lab.weights_lab.gguf_io show <gguf>... --tensor blk.0.ffn_gate_exps.weight
```

The working copy goes in a new directory under `--work-dir` and is deleted when the check ends, unless you pass `--keep`. Cleanup deletes only the files the copy created, checked the same way, and the report lists anything it left behind. Rewriting every block unshares a reflinked copy, so the run needs the shard's full size free either way, 20.8 GB for hcq8 shard 1, and it checks for that room before it starts.

The generation comes from the `FS_IOC_GETVERSION` ioctl, because ext4 hands a freed inode number to the next new file at once, so a file swapped in under the copy's name could carry the copy's inode number. ext4 gives each new inode a new generation, and btrfs does not reuse inode numbers. On a filesystem without the ioctl the generation reads as 0, and the check falls back to the inode number alone.

On hcq8 shard 1 under these caps, the no-edit round trip with re-encoding took 1:25 wall time and 297 CPU-seconds at commit 7431664, with a peak RSS of 175 MB and no swap. The copy came out sha256-identical to stock. The unit's memory peak reaches the 8G cap, but almost all of it is page cache for the copy being read and rewritten: anonymous memory stayed under 160 MB. The numpy version took 15:30 and 3,576 CPU-seconds and ran its unit at the 8G cap with about 5.9 GB in swap.

## Zero-byte edits

`edits.py` applies items 1, 2, 4 and 5 of ADR-0009 §3, the edits that keep every tensor's type and byte size. An `Editor` holds a working copy of the main GGUF and a log directory, and each edit is one method call:

| Method | Kind | What it changes |
|---|---|---|
| `block(tensor, [BlockChange(...)])` | `block` | `d`, `dmin`, the 6-bit sub-block scales and mins, and single codes of chosen `Q4_K`, `Q5_K`, `Q6_K` or `Q8_0` blocks |
| `tune_scales(tensor, start, d=..., dmin=...)` | `scale-tune` | the fp16 `d` and `dmin` of a run of blocks, with every code, scale and min fixed. It is the update an optimizer calls, not an optimizer |
| `set_f32(tensor, values, start)` | `f32` | elements of an F32 tensor, such as a router (`ffn_gate_inp`) or a norm |
| `fold(tensor, LowRank(a, b, alpha), expert=)` | `fold` | adds `alpha * a @ b` (or `LowRank.direction(u, v, alpha)`) to one matrix, or to one expert of an expert tensor, and re-encodes it on the existing grid with `wl_kquant.requantize` |

```python
from model_lab.weights_lab.edits import BlockChange, Editor, LowRank

with Editor.working_copy([shard1], work_dir, log_dir, extra=[engram_q8_0]) as ed:
    m = ed.block("blk.10.ffn_gate_exps.weight", [BlockChange(5, scales={0: 40})])
    ed.revert()
```

`extra` names files the byte map needs but the editor never writes, here the engram table that serving passes with `--shard`. ADR-0009 keeps the engram table and the drafter stock, so copy only the main GGUF. The editor refuses `per_layer_token_embd` even when its file is in the working copy.

Every edit runs in the same order. It first writes the original bytes of each region it changes, the new bytes, and a `pending.json` that says how to undo them, into a pending entry under the log directory, syncs them to disk, and only then writes the file. An edit refused part way, by a guard or a bad argument, leaves the file and the log untouched. It then hashes the files it changed, prices the edit with `bytemap.build_bytemap` under `serve-262k` or the profile passed in, and publishes the entry as `NNNN-<kind>/` with one rename. The entry holds:
- `manifest.json`: the site (tensor, type, file, block range), the kind and its parameters, a kind-specific report, bytes and blocks changed, each region with the sha256 of its original and edited bytes, each file's parent and new sha256, the set hash before and after, the parent edit, and the cost: `delta_bytes_per_token`, `delta_vram_bytes` (GPU-resident bytes) and the full totals. All of these edits keep every offset, so both deltas are 0.
- `original.bin`: the original bytes of every region, in the order the manifest lists them.
- `params.npz`: the arrays a scale-tune, F32 or fold edit took, so the edit can be rerun.

`revert()` undoes the latest edit still applied. It checks that each region still holds the edited bytes and that `original.bin` still has the sha256 the manifest recorded, journals itself the same way, writes the original bytes back, and checks that the files hash to that edit's parent again, then publishes a `revert` entry. Edits revert newest first.

A change that fails after it starts writing the file, by a crash, a signal or an I/O error, leaves its `.pending` entry, and the editor refuses every edit and revert until `recover()` settles it. Recovery rolls an edit back, writing its original bytes over every region, and finishes a revert. Both rewrite whole regions, so a second interruption leaves nothing worse.

One editor at a time holds a log and a working copy, and a `ShardSet` takes one editor. A writable `ShardSet` holds a shared `flock` on each file until it closes or is garbage-collected. The editor takes an exclusive lock on the log and turns its own set's locks exclusive, so any other writable open of the copy fails, whether it came before the editor or after it, the round trip's included. `flock` drops a lock before it changes it, so an editor that is refused puts its set's shared locks back, and closes the set if another writer took the file in between. The log records the working copy's device, inode and inode generation, and an editor refuses a log, or a pending entry, written for another copy. Before each change the editor checks that the files still hash to the log's head and are still the files it opened, so it refuses a write from outside the editor and a file swapped in under the same name.

The log holds weight bytes, so the editor creates it and each entry as mode 0700 and each file in them as a new 0600 file, and refuses an existing log directory that other users can read. It also refuses a log whose parent directory another user owns, or that other users can write to without the sticky bit, and before each change it checks that the log directory is still the one it opened. The editor ignores symlinked entry directories. It does not guard against the owner rewriting the log's files while an edit runs, or renaming the log or one of its parents mid-edit, which strands that edit's rollback journal. Two threads that open editors on one `ShardSet` at the same moment can both succeed, and an editor dropped without `close()` keeps the log locked until the process exits.

The guards refuse a new `d` or `dmin` that is negative or not finite, as given or as fp16, because survey §7.2 found the CUDA kernels unchecked with negative scales and a non-finite fp16 loads silently without `--check-tensors`. The editor never edits `ssm_a` or `ssm_dt.bias`. Scales, mins and codes must be integers in their field's range. A report value that overflows float64, from a badly scaled fold, refuses the edit.

The fold report gives the share of the delta that survived rounding: `surviving_fraction` is `<applied, intended> / |intended|^2`, and `residual_fraction` is `|applied - intended| / |intended|`. A delta smaller than half a quant step everywhere rounds away to 0. On hcq8 shard 1, a random rank-4 delta of 2% of the matrix norm kept 0.2% on expert 7 of the `Q4_K` `blk.10.ffn_up_exps` and 97.6% on the `Q8_0` `blk.10.hc_attn_up`.

On that shard, five edits (one of each kind, two folds) and their five reverts took 4:01 under the round trip's caps, about 24 s each, most of it hashing the 20.8 GB file, and the copy came back to the stock sha256. The working copy is a reflink on btrfs, so an edit unshares only the extents it writes.

## Requantization, imatrix, grafts and the engram swap

These are items 3 and 6 of ADR-0009 §3 and the engram precision swap. Unlike the edits above, they can change a tensor's type and so its byte size, which makes their Δbytes/token and ΔVRAM nonzero. Each one prices itself before it writes anything. `price` and `Editor.price` repack the changed file's tensor table as a rewrite would and rerun the byte map on it, so the price is exact. The manifest records it as `price` next to the measured `cost`.

### Requant plans

`requant.py` plans a requantization from the local BF16 GGUF into hcq8's types with `llama-quantize`. It never passes `--allow-requantize`, and it refuses a source that holds any quantized tensor. The plan writes one anchored line per tensor into a `--tensor-type-file`, such as `^blk\.1\.ple_key\.weight$=q8_0`, so every tensor's type is fixed and none falls to the `Q4_K_S` mixture rules. The plan refuses:

- a type llama-quantize cannot write
- an `IQ1`, `IQ2` or `IQ3_XXS` type without `--imatrix`
- a source llama-quantize would not load whole from its first file
- a change that matches nothing
- a change that targets the engram table, `ssm_a` or `ssm_dt.bias`
- a change that targets a tensor llama-quantize leaves in float, such as a norm or a router
- a type the tensor's rows do not fit, which llama-quantize would swap for a fallback type without a warning

```bash
.venv/bin/python -m model_lab.weights_lab.requant plan --name ple-kv-q8 --tensor-type 'ple_(key|value)\.weight$=q8_0' --dry-run
.venv/bin/python -m model_lab.weights_lab.requant plan --name hcq8-reasoning --all --imatrix <imatrix.gguf>
```

The dry run prints the targets, Δbytes/token, ΔVRAM, ΔCPU-resident and Δfile for the hcq8 working copy with the targets grafted in. It prices under `serve-262k` by default, and `--profile` picks another profile. It also prints the `llama-quantize` command and the capped unit to run it in. For `ple_key` and `ple_value` at `Q8_0`, both deltas are +10,485,760 B, or 10.00 MiB.

Without `--dry-run`, the plan writes `plan.json` and `types.txt` into a new directory, `.models/weights-lab/requant/<name>/`, so each plan name holds one plan and the output its command writes. `--all` targets every quantized tensor except the engram table, each at its current type, which is the reasoning-imatrix requant of D3 option a. The command caps `--max-buffer-size` at 2048 MiB and runs on 4 threads, so it fits the unit's 8G cap. Its output holds every tensor, the engram table included, about 40 GiB for hcq8.

### Grafts

`Editor.graft(donor, tensors)` copies whole tensors from a donor GGUF into the working copy. `Editor.requant(plan, donor)` grafts a plan's targets from the file the plan's command wrote. The donor must be that file and hold each target in the plan's type. The working copy must also price the plan as the plan did, so a plan made before another edit has to be planned again.

The donor's shapes must match. The editor refuses a donor scale or value that is not finite, for every type gguf-py can dequantize, and it refuses an `MXFP4` scale of `0xff`. It refuses an `NVFP4` donor outright, because no check covers its scales. Otherwise the editor takes the donor's scales as the quantizer wrote them, negative `Q6_K` `d` included.

A graft that keeps every type is a zero-byte edit, journaled by region like the edits above. A graft that changes a type rewrites the file in place, on the same inode, so the editor's locks and the log's binding to the copy hold:

1. The tensor table must be packed, as llama.cpp and gguf-py write it. Tensors sit in table order, each padded to the alignment with zeros, with nothing after the last. The editor refuses a file a rewrite would not reproduce byte for byte.
2. The editor writes each grafted tensor's original and new bytes into the pending entry. Before it journals the change, it takes a snapshot of the file next to it, which is a reflink on btrfs.
3. The editor rewrites the file from the snapshot. It first grows the file to its new size, so a file stopped part way still opens for `recover()`. It then writes the new tensor table and every tensor from the first one that moves, through `copy_file_range`. It reads only the snapshot, so a second run after an interruption writes the same file.
4. The editor reindexes and remaps the file, hashes it, prices it and publishes the entry. The entry's `tensors` list gives each grafted tensor's types, sizes, offsets, blob offsets and hashes. The editor then deletes the snapshot.

`revert()` puts the original types and bytes back the same way and checks that the file hashes to the parent again. `recover()` restores an interrupted graft from its snapshot. It finishes an interrupted revert with the costs and profile journaled before the revert started.

The editor records each snapshot's identity in the entry before it fills the snapshot, and it deletes a snapshot only while the file is still that one. An editor refuses a working copy that holds another log's snapshot, because restoring that change would erase edits made through this log in the meantime. The editor opens a donor under a shared lock, so a graft refuses a donor that another editor is rewriting.

A working copy whose tensor table was left half written no longer opens. `edits.restore_snapshots(log_dir, paths)` puts it back from its snapshot without reading the table, and `recover()` then settles the change. The log keeps each grafted tensor's original bytes, so an `--all` requant keeps about 20 GB there.

On hcq8 shard 1, which is 19.2 GB, a requant graft of `ple_key` and `ple_value` to `Q8_0` moves every tensor after block 1. It took 47 s, and its cost equaled the plan's price of +10,485,760 B per token and on the GPU. Its revert took 35 s and brought back the stock sha256. A reflink working copy took 15 s.

### Reasoning-domain imatrix

```bash
.venv/bin/python -m model_lab.weights_lab.imatrix plan --name lcb-pass
.venv/bin/python -m model_lab.weights_lab.imatrix check logs/wl-imatrix-lcb-pass.log .models/weights-lab/imatrix/lcb-pass/imatrix.gguf
```

`plan` renders every hcq8 PASS trace in `~/qwen4-bench/eval/lab/lcb-hard-traces.jsonl`, 32 of 64, through the chat template stored in the hcq8 GGUF. It uses the settings each trace was sampled under, `reasoning_effort: xhigh`, and renders the prompt, the `<think>` reasoning and the answer, 5.0M characters in all.

`plan` writes `corpus.txt` and `corpus.json` into a new directory per run name, readable only by you. `corpus.json` holds the trace ids, seeds and hashes, plus the edit manifest's `schema_version` and `cost`. The cost's deltas are 0, because an imatrix changes no weights.

`plan` then prints a `llama-imatrix` command with `--parse-special`, which keeps the special tokens as single tokens, and `-c 4096`. The command runs on BF16 with the `bf16-kld` placement by default, and `--model q4_k_s-hcq8` collects on hcq8 itself. It runs as a transient unit that queues in the GPU lane. Without `--nextn` the MTP block gets no imatrix data, and `serve-262k` never loads that block. `llama-imatrix` looks for NextN tensors in the first file only, so `plan` refuses `--nextn` for a model whose first file holds none, such as BF16. An imatrix counts every token equally, so it carries no termination signal on its own, per ADR-0009.

`check` lists the experts the corpus never routed to. It reads the entries with partial data from the per-expert counts in the final imatrix, lowest coverage first. It reads the entries with no data, which `llama-imatrix` drops, from the log's last save. `check` exits 1 when the run failed, a GGUF write failed, or the final imatrix does not read back as one. An imatrix reads back when it has `general.type` `imatrix`, a chunk count, and F32 sums and counts for each entry. A narrow corpus leaves some of the 256 experts per layer without data, and `llama-quantize` quantizes those experts without importance weights.

The renderer is `jinja2` in a sandbox with the Hugging Face template helpers `raise_exception`, `tojson` and the `{% generation %}` block. llama.cpp's own template engine plays no part in it.

### Engram swap

`Editor.swap_shard(path)` serves the engram table from another file in place of the `Q8_0` table in `extra`. That file can be BF16 shard 3, or the IQ4_NL UD shard 2 once it is downloaded. The working copy does not change. The file must hold only `per_layer_token_embd.weight`, at the same shape. The entry records both files with their sha256 and types. The cost moves CPU-resident bytes and the row-gather bytes per token while VRAM stays the same. `revert()` swaps back after checking the old file's sha256.

Every entry now records the `extra` files it was priced with. An editor opened with other `extra` files than the log's latest entry refuses to start.

The manifest schema is now version 2. Entries gain `extra`, and grafts gain `tensors` and `price`. Version 1 entries still load.

## Load, hash and kernel-path checks

`verify.py` checks an edit in the llama.cpp fork that serves the model and records each result in the edit's own log entry. It checks the head of an edit log, the latest entry, with the working copy at that entry's hashes and the `extra` files the entry recorded:

```bash
.venv/bin/python -m model_lab.weights_lab.verify noop --work-dir <dir> --log-dir <log>       # stock hcq8 copy, one edit that writes nothing
.venv/bin/python -m model_lab.weights_lab.verify load --log-dir <log> --copy <working copy>  # CPU, no lane
.venv/bin/python -m model_lab.weights_lab.verify hashes --log-dir <log> --copy <working copy>
.venv/bin/python -m model_lab.weights_lab.verify kernels --log-dir <log> --copy <working copy> [--baseline <kernels record>]
.venv/bin/python -m model_lab.weights_lab.verify all --log-dir <log> --copy <working copy>   # load, hashes, and kernels when a type changes
.venv/bin/python -m model_lab.weights_lab.verify status --log-dir <log>
```

- **`load`** starts `llama-server` from `speedrun.BUILD` with `--check-tensors` on the CPU alone (`CUDA_VISIBLE_DEVICES=`, `--device none`, `-ngl 0`, a 4096-token context), so it needs no GPU lane. llama.cpp validates every tensor's data as it loads, so a non-finite scale anywhere stops the load with `tensor '<name>' has invalid data`. The check passes when the server comes up healthy with no such line and no `ggml_validate_row_data` finding. The loader skips tensors the architecture does not use, such as hcq8's NextN block `blk.40`, and so never validates them; the check fails when any tensor the log edited is among them. It reads every byte of the model, 42 GB for hcq8 with the engram table, so run it in the capped unit the round trip uses.
- **`hashes`** serves the copy under `serve-262k` with the drafter of the reference session, sends `bench2.sh`'s four cases (`prompts.BENCH2_CASES`), and compares each response's content hash with the one stock gave. The reference is a stock-vs-stock speed session, `docs/weights-lab/speed/hcq8-aa` by default. Its eight runs all gave `a9cac90534ac`, `d156ed81802d`, `0f60b79bef57` and `57b63a393a93`, the hashes `bench2.sh` itself printed for hcq8 in the speed thread. The check refuses a session that ran another `llama-server` build, another `serve-262k` profile, other stock files than the ones the log started from or another drafter than the manifest pins, different files across its runs, a run whose arm, environment or case set does not match the session or whose command is not the one `serve.py` builds for the session's pinned files, and one whose runs disagree on a hash. The record says whether each `extra` file is the one the session ran; after an engram swap it is not, and the hashes are not expected to match.
- **`kernels`** runs the same server under `nsys profile --trace=cuda,osrt --cuda-graph-trace=node`, sends `short_code_g` and `short_math_g`, then exports the report to SQLite. The record lists every kernel by its demangled name without the parameter list, with its call count, total time and the GGML types it names, in its template arguments or its own name, and the kernels each new type landed on. Each type change also says where the tensor sits under `serve-262k` and how far the profile ties the new type's kernels to it: `none` when the tensor runs on the CPU or no kernel names the type, `shared` when an unedited GPU tensor or a tensor of the drafter, read while its files were pinned, has that type too or the baseline ran its kernels, `direct` when only edited tensors have that type and only this run names it, and `unknown` without a baseline. A baseline that failed, or that ran another server build or library set, profile, reference session or drafter, is refused; records made before libraries were recorded cannot serve as one. nsys sees kernels, not tensors, so `shared` is as far as it goes for a type the model already uses. The record's `conclusive` is true only when every type change is `direct`. With `--baseline`, a `kernels` record from another entry such as the no-op, it also lists the kernels only one side ran and the call count and time per type on each side. `all` runs it when the entry changes a tensor's type: a graft or requant to another type, an engram swap to a table of another type, or the revert of one of those.

Every check starts the server with the caller's environment minus `LLAMA_*`, `GGML_*` and `LD_*` settings, plus the profile's own, and points `XDG_CONFIG_HOME` at an empty directory; it refuses to run when `/etc/llama.cpp/config.ini` exists. Either could otherwise name a model URL, and llama.cpp downloads that over the `--model` path. The server runs in an empty working directory, because its `RUNPATH` (`$ORIGIN:`) and ggml's backend search both look in the current one, and once it is up the check reads its memory map and refuses if any llama.cpp or ggml library it loaded is not, by directory and inode, one of the files beside the binary that the check hashed when it started. Every check's record lists the libraries the server mapped. `hashes` and `kernels` serve on a free port, never 8080 or 8084, through `speedrun.serving`, the server runner the speed band uses, with the log teed to `/tmp/llama-server.log`. Each takes its own `gpu-policy run --need 26000 --wait` lane hold, so start them in a transient unit, which then queues on its own. `--no-lane` runs in the calling process, for a caller that already holds the lane.

A check takes shared `flock`s on the log and the working copy before it reads the head, and holds them until its last result is recorded, so no editor can open the copy while it runs, and an editor that is open stops the check. `all` runs its checks under one hold. It refuses a file list llama.cpp would load differently: a `--shard` path with a comma or quote, or a numbered split beside the first file that the list leaves out and no `--shard` of the same name replaces. It refuses a working copy that is not the one the log was made in, by device, inode and inode generation, a copy that does not hash to the entry, a log with a change in flight, and an `extra` file with no pin, from the manifest or from a shard swap in the log, or one that no longer matches its pin. A refusal records nothing and exits 2. A check that starts and cannot finish, such as a server that dies, is recorded as failed with the error, and `all` goes on to the next check. Nothing is recorded when the files', the drafter's, the server's or its shared libraries' stamps changed between hashing and the end of a check; the lane child checks them again before it starts the server, and a change it finds, a removed file included, is a refusal, not a failed check. Cancelling a served check that is still queued kills its `gpu-policy` wait, so the job never starts; one the lane has started, which it marks in its output directory first, gets SIGTERM and stops its server.

Each result goes to `<log>/<entry>/checks/NNNN-<check>.json`, mode 0600 in a 0700 directory, written whole to a temporary file and linked into place: the entry's id, kind and set hash, every file with its sha256, the `llama-server` binary with its sha256 and source commit and the sha256 of each shared library beside it, the command, pass or fail, and the check's result. Server logs, the nsys report and its SQLite export stay in `~/.cache/weights-lab/verify/<entry hash>/<check>-<time>/`, and the record names them. With `--out`, `all` puts each check in its own subdirectory. The editor ignores the `checks` directory, so recording a result never changes the entry's `manifest.json`.

The speed thread's `~/qwen4-bench/linux/prof_unified.sh` is not vendored or called. It serves on port 8080 and stops whatever process listens there when it finishes, which on this machine is the production router. `verify.py` keeps its nsys flags, serves under `serve-262k` like the other checks, and stops only the server it started.

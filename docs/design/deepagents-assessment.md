# Assessment: harness-guided agent loops for knowledge and memory (deepagents)

Date: 2026-07-05. Status: investigation deliverable, no build decision made.
Follow-up to the AutoMem scaffold-loop pilot (see
`runs/scaffold-loop/pilot-1/report.md`).

## Question

The scaffold-loop pilot proved that harness-side structure, not weights, is the
live lever for the KB librarian. Does langchain-ai/deepagents offer a better
inner-loop agent substrate (planning + filesystem-as-memory + subagents) than
prehend's REPL, or is it a sidegrade with LangChain lock-in? And how should the
librarian get persistent memory, which AutoMem explicitly lacks?

Sources examined: deepagents main @ 2026-07-05 (v0.6.12, MIT, Python), full
clone; core package `libs/deepagents/deepagents/` (~22.7k lines) read directly
(graph.py, backends/, middleware/memory|subagents|skills|composite), plus the
official docs pages (overview, memory, middleware).

## What deepagents actually is

An opinionated harness on top of LangChain's `create_agent`, which itself runs
on LangGraph. `create_deep_agent()` assembles a middleware stack around a
native-tool-calling agent loop:

- **Planning**: LangChain's `TodoListMiddleware` (`write_todos` tool). A
  prompt-visible todo list, no execution semantics.
- **Filesystem**: `FilesystemMiddleware` exposes `ls/read_file/write_file/
  edit_file/glob/grep` (plus `execute` on sandbox backends) over a pluggable
  `BackendProtocol`. Backends: `StateBackend` (ephemeral, lives in LangGraph
  checkpoint state), `FilesystemBackend` (real disk), `StoreBackend` (LangGraph
  `BaseStore`, persistent cross-thread), `CompositeBackend` (routes by path
  prefix, e.g. `/memories/` -> store, everything else -> state).
- **Subagents**: `SubAgentMiddleware` exposes a `task` tool; children run with
  isolated context windows, own tools/model/prompt, optional structured
  `response_format` returned as the tool result.
- **Memory**: `MemoryMiddleware` loads AGENTS.md-style files from the backend,
  injects them into the system prompt each turn, and instructs the agent to
  persist learnings by calling `edit_file` on its own memory files. The
  canonical persistent recipe is `memory=["/memories/AGENTS.md"]` +
  `CompositeBackend` routing `/memories/` to a `StoreBackend`.
- **Skills**: Anthropic-style SKILL.md progressive disclosure, loaded from
  backend paths, layered sources (base -> user -> project).
- **Context management**: summarization middleware, message eviction, overflow
  clip, offload-tool-outputs-to-disk.
- Plus: human-in-the-loop interrupts, per-model "harness profiles" (prompt
  tuning per model family), prompt-cache middleware, sandbox partners
  (modal/daytona/runloop/quickjs).

Security model is "trust the LLM": boundaries live in tools/sandboxes, not in
model self-policing. That matches the scaffold-loop lesson (driver owns control
flow; prompt-enforced discipline drifts).

## Map to what we already have

| deepagents piece | model-lab / prehend equivalent | Verdict |
| --- | --- | --- |
| Tool-calling agent loop | prehend SRLM REPL (code cells, exec, output) | Different substrate, see below |
| `task` subagents, isolated ctx | `rlm_query` children (capped max_depth=1 after v13-ep1 fix), `llm_query`/`llm_query_batched` leaves | Equivalent capability; ours is tuned to the failure modes we hit |
| `write_todos` planning | Briefing's mandated 3-step map-reduce plan | Ours is stronger for this task: fixed procedure beats freeform todos on a weak-IF model |
| Filesystem backends | `docs`/`manifest` REPL variables, `find()` | Ours is corpus-specific and already trained-for |
| MemoryMiddleware (AGENTS.md self-edit) | **Nothing** - the gap AutoMem also has | The genuinely new pattern |
| CompositeBackend persistence routing | **Nothing** (KB_TRACE_DIR is write-only traces) | Pattern worth borrowing, not the code |
| Skills middleware | Briefing text; scaffold-loop-revisable `librarian/**` | Same job (behavior injection), ours is gated by eval instead of self-loaded |
| Summarization/eviction | Chunked corpus (scripts/chunk_corpus.py), 8-doc cap, inline-doc briefing | Ours solved the same overflow problem structurally |
| Harness profiles per model | Briefing iterated per model version (v8->v13) | Same idea, ours is eval-gated |
| LangSmith tracing | KB_TRACE_DIR per-ask prehend RLMLogger jsonl + Trajectory Studio | Ours feeds the scaffold loop directly |

## The core mismatch: tool calling vs REPL on a 12B

deepagents is "model-agnostic" in the sense that any model with *reliable
native tool calling* works. The librarian is gemma-4-12b, and the record says:

- The KB DPO arc showed the bare `<|tool_call>` gate failing across v1/v2/v3 -
  native tool-call formatting is exactly this model's weak spot.
- v13-ep1 has weak instruction following; structural fixes bind it, prompt
  rules do not. deepagents' default harness is prompt-heavy (base prompt +
  memory guidelines + skills listing + todo instructions + 9 tool schemas).
- The entire fine-tuning investment (v8->v13 SFT trajectories, the teacher
  pipeline, Trajectory Studio, the eval traces) is in prehend REPL format.
  Swapping substrates orphans that data and the trained behavior.

Adopting deepagents as the librarian's inner loop would bet a weak-IF model on
a heavier prompt surface, a tool-call format it demonstrably fumbles, and a
LangChain/LangGraph dependency stack, while discarding trained REPL behavior.
For the inner loop it is a sidegrade with lock-in. The FAQ's own layering
advice agrees: when the agent loop "isn't the right shape", drop down - our
shape (map-reduce over an inlined corpus with leaf sub-calls) is already
purpose-built and eval-tuned.

Where deepagents *would* fit: as the harness for a Claude-backed service (the
LightRAG+Claude fallback, or a future orchestrator where the model is a
frontier tool-caller). If the strategic LightRAG-vs-librarian decision lands on
the fallback, deepagents is a reasonable off-the-shelf harness for it - but
that service already works as ad-hoc code, so even there it is a refactor, not
a capability unlock.

## What is worth taking: memory as gated, evolvable files

The valuable deepagents idea is not the framework; it is the convention:
**memory is plain markdown files, loaded into the prompt every run, and
improved by editing them - with the editor being whoever you trust.**
deepagents trusts the runtime model to self-edit. AutoMem's outer loop trusts
a meta-LLM with an acceptance gate. For a 12B with weak instruction following,
self-editing is the wrong trust model; the gated outer loop is our proven one.

The decisive local fact: the scaffold loop's revisable surface is already
`librarian/**` (the campaign's path guard), and the briefing is a static
string in `librarian/ask.py` assembled by `render_context()`. So:

1. Add a knowledge file, e.g. `librarian/knowledge/corpus_notes.md` - corpus
   quirks, retrieval strategies, known-trap codes, phrasing-to-doc hints.
2. `render_context()` appends its contents to the briefing (10 lines of code).
3. The scaffold loop's meta-reviewer may edit it like any other file in
   `librarian/**` - it is ALREADY inside the path guard; only the meta-reviewer prompt
   needs a paragraph telling the reviewer the file exists and is fair game.
4. The existing acceptance gate (ground-cite strictly up, completion and
   refusal-correct within one ask) decides whether a knowledge edit ships.

That is AutoMem's "memory as first-class trainable/reviewable actions" thesis,
implemented as a near-zero-cost extension of infrastructure that already
passed a pilot. It also gives the librarian what AutoMem lacks: memory that
persists and accretes across campaigns, in git, with an audit trail.

A second, complementary source for that file: offline distillation of
KB_TRACE_DIR traces (what searches worked, which docs answered which phrasing
families) into candidate notes, proposed to the same gate. This is the
episodic->persistent bridge, done batch-side where it is reviewable, not live
where a weak model could poison its own prompt.

## Options considered

- **(a) Adopt deepagents as the librarian's inner loop**: rejected. Tool-call
  substrate mismatch for gemma-4-12b, orphans REPL training data, adds
  LangChain/LangGraph lock-in, prompt-heavy harness on a weak-IF model.
- **(b) Borrow patterns into prehend/librarian**: partially adopt. Take the
  memory-as-files convention (and, later, skills-style progressive disclosure
  if briefing size becomes a problem). Do not port the middleware; our
  equivalents are corpus-specific and eval-tuned.
- **(c) Extend the scaffold loop to evolve memory files (AutoMem outer loop)**:
  recommended, and it subsumes (b)'s useful part. Nearly free: knowledge file +
  briefing hook + meta-prompt paragraph; gate and path guard unchanged.
- **(d) Runtime self-editing memory (deepagents' trust model)**: rejected for
  the 12B librarian; revisit only for a frontier-model service.

## Recommendation

Do (c): next scaffold campaign runs with `librarian/knowledge/corpus_notes.md`
in the revisable surface and a briefing hook that injects it. Optionally seed
it via offline trace distillation before the campaign. Keep deepagents on the
shelf as a candidate harness only for Claude-backed services, and only when
one needs a rebuild anyway. Any actual build goes through brainstorming first
per the scaffold-loop precedent; this document is the assessment, not the spec.

---
status: "accepted"
date: "2026-06-28"
deciders: "Paul Otto"
consulted: "Qwen-AgentWorld-35B-A3B model card (arXiv 2606.24597)"
informed: ""
---

# Do not adopt Qwen-AgentWorld as the trajectory-generation environment; reserve it for realism-judging and future agentic specialties

## Context and Problem Statement

We generate RLM training trajectories by having a teacher solve tasks inside the
prehend harness, then distilling those trajectories to train the Gnosis models.
The recurring quality lever is **trajectory realism + task diversity**. Qwen-AgentWorld-35B-A3B
(a "native language world model" that, given an agent action + history, predicts
the next environment observation across 7 domains: MCP/Search/Terminal/SWE/Android/Web/OS)
was raised as a possible way to generate "more realistic trajectories." Should it
become the environment in our trajectory-generation loop?

## Decision Drivers

- The realism bottleneck in our trajectories is **corpus content and task diversity**,
  not the execution observations (cf. prehend the entry-id-collapse finding: only 5
  distinct questions starves the contrastive channel).
- In the prehend harness the environment **is a real Python REPL** executing against a
  real offloaded-context variable. Observations (stdout, errors, sliced data) are
  *actually executed*, not predicted.
- A world model earns its keep only when the real environment is expensive or
  unavailable (live web, Android, SWE sandboxes) - not when a real interpreter is
  cheap and on hand.
- Adoption cost: 35B-A3B is ~70GB BF16 (won't fit the 32GB 5090 without W4A16), is a
  *second* model family (`qwen3_5_moe` + Gated DeltaNet) on our gemma-4/vLLM-0.23
  stack, and re-opens the heterogeneous-head-dim attention-backend questions
  (prehend reference: gemma4-heterogeneous-head-dims).

## Considered Options

- **A. Substitute AgentWorld for the REPL** as the environment that returns observations
  during trajectory generation.
- **B. Do not substitute; keep the real REPL.** Reserve AgentWorld for (1) its
  realism rubric/judge prompts as a distillation quality gate, (2) perturbation-driven
  corpus diversity, and (3) a future pivot to agentic tool-use Gnosis specialties.
- **C. Ignore AgentWorld entirely.**

## Decision Outcome

Chosen option: **B**. Substituting a world model for our real REPL would make
observations *simulated instead of executed* - the opposite of "more realistic" - so
A is rejected. C discards transferable value. B keeps the real environment where it
wins and files AgentWorld's genuine uses without paying serving cost now.

### Consequences

- Good, because trajectory observations stay ground-truth (real execution), preserving
  the harness's core realism advantage at zero new serving cost.
- Good, because the realism rubric (Format / Factuality / Consistency / Realism /
  Quality) and `judge_system_prompt.txt` are a cleaner distillation quality signal than
  our current correct-only heuristic, and can be cribbed without hosting the model.
- Bad, because if/when Gnosis expands into agentic tool-use domains (MCP, terminal,
  SWE), we will need to revisit and pay the second-family serving cost to simulate
  those environments - this ADR should be reconsidered at that point.
- Neutral, because perturbation-driven corpus diversity (option B.2) is achievable with
  a generic strong LLM; AgentWorld's unique edge there is marginal (only interactive
  domains).

## Pros and Cons of the Options

### A. Substitute AgentWorld for the REPL

- Good, because it would unify environment simulation across many domains in one model.
- Bad, because our environment is a real interpreter; predicted observations are
  strictly less faithful than executed ones.
- Bad, because ~70GB weights / second model family / new attention-backend risk for no
  realism gain on our current medical-policy retrieval workload.

### B. Keep the REPL; reserve AgentWorld for judging / perturbation / future agentic specialties

- Good, because it separates "the environment" (keep real) from "quality signal and
  task diversity" (where external tooling helps).
- Good, because the realism rubric/judge prompts transfer with no hosting cost.
- Bad, because it defers the agentic-specialty work rather than building toward it now.

### C. Ignore AgentWorld entirely

- Good, because zero effort.
- Bad, because it discards the transferable realism rubric and the strategic option for
  agentic specialties.

## More Information

- Model: `Qwen/Qwen-AgentWorld-35B-A3B`, Apache-2.0, 262K ctx, `qwen3_5_moe`
  (Gated DeltaNet + gated attention + 256-expert MoE), CPT->SFT->RL native world model.
  Eval = AgentWorldBench (LLM-judge, 5-dimension rubric). Per-domain
  `system_prompt.txt` + `judge_system_prompt.txt` in the GitHub `prompts/` dir.
- Scrape archived at prehend `.firecrawl/qwen-agentworld-35b-a3b.md` (this investigation).
- Related: prehend ADR-0021 (vLLM served inference), prehend reference
  gemma4-heterogeneous-head-dims (attention-backend constraints that a second family
  re-opens).

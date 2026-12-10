# Gnosis-MedPolicy

Medical-policy & billing decomposition specialty of the Gnosis family (custom RLM-pattern models
that run as the inference/orchestrator in the [prehend](https://github.com/potto007/prehend) harness).

**HF repo:** `gnosis-lm/Gnosis-MedPolicy-12B` (version = git tag)
**Served:** the current `served` version in [`../registry.yaml`](../registry.yaml), exposed on
`localai-vllm` as the version-less on-wire id `gnosis-medpolicy`.

## Lineage

```
google/gemma-4-12B-it
  -> (SFT, kb-librarian)            v13      # ancestor; base for the preference-tuned line
  -> (corrected-prompt KTO)           v0.2     # rendered-prompt fix; cut tool-misuse
  -> (on-policy DPO 84pairs + SLERP)  v0.3     # grounding + ICD gains, low degradation
  -> (span-masked confab DPO + SLERP) v0.4     # current; doubled ICD grounded-correct, cut confab
```

Each step = prior + one preference/merge step. Per-version detail (producer chain, eval, artifacts)
is in each `v*/manifest.yaml`; the published card is each `v*/model-card.md`.

**v0.4 is the family capstone: the preference-tuning line is frozen**.
The arc is monotone-up on its own eval but migrates the answer/refuse boundary in a way that
regresses find-and-cite work (librarian A/B 2026-07-06); see the ADR for the mechanism and
the revisit conditions.

## Versions at a glance (baseline arm, full held-out)

| Version | Synthetic grounded✓ | ICD grounded✓ | Notes |
|---|---|---|---|
| v0.2 | 29/199 (14.6%) | 3/40 (7.5%) | KTO, rendered-prompt fix |
| v0.3 | 43/197 (21.8%) | 7/40 (17.5%) | DPO + SLERP (`late`) |
| **v0.4** | **50/196 (25.5%)** | **14/39 (35.9%)** | span-masked confab DPO + DPOP + SLERP (`late`); **serving** |

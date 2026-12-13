#!/usr/bin/env python3
"""Compare expert activation patterns between the original REAP calibration data
(evol-codealpaca, generic code) and tool-call-specific prompts that exercise the
bare-default `<|tool_call>` failure mode.

Runs the LayerwiseGemma4MoEObserver on the UNPRUNED 26B model with two calibration
datasets and reports which experts are differentially important for tool-call prompts
vs the original calibration data - specifically, whether any of the 32 pruned experts
were disproportionately important for the tool-call pathway.

Usage:
    cd /srv/src/reap && \
        python /srv/src/model-lab/src/model_lab/experiments/probe_pruned_experts.py

Requires: the reap package installed (editable from /srv/src/reap), the unpruned 26B
model at /srv/src/reap/artifacts/models/gemma-4-26B-A4B-text, and the original REAP
observations at
/srv/src/reap/artifacts/gemma-4-26B-A4B-text/evol-codealpaca-v1/layerwise/.
"""

import json
import sys
from pathlib import Path
from typing import TYPE_CHECKING

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

if TYPE_CHECKING:
    from transformers import BatchEncoding, PreTrainedTokenizerBase

# The system prompt from the bare-default failure case
SYSTEM_PROMPT = (
    "You are tasked with answering a query with associated context. You can access, "
    "transform, and analyze this context interactively in a REPL environment that can "
    "recursively query sub-LLMs, which you are strongly encouraged to use as much as "
    "possible. You will be queried iteratively until you provide a final answer.\n\n"
    "The REPL environment is initialized with:\n"
    "1. A `context` variable that contains extremely important information about your "
    "query. You should check the content of the `context` variable first.\n"
    "2. A `prompt` variable that contains the original question.\n"
    "3. A `query(question)` function that queries a sub-LLM for help.\n\n"
    "To execute REPL code, wrap it in a ```repl code block.\n"
    "To provide a final answer, use ```answer followed by your answer."
)

# Varied user prompts that should trigger ```repl output (the behavior that fails)
TOOL_CALL_PROMPTS = [
    # Bare-default: just the system + a user query (the exact failure mode)
    [
        {"role": "system", "content": SYSTEM_PROMPT},
        {
            "role": "user",
            "content": "Your context is a str with 12286 total characters.\n\n"
            "Think step-by-step on what to do using the REPL environment to answer: "
            "\"How many lines beginning with 'TIMELY-FILING-ENTRY' appear? "
            'Give the exact count."',
        },
    ],
    [
        {"role": "system", "content": SYSTEM_PROMPT},
        {
            "role": "user",
            "content": "Your context is a str with 8421 total characters.\n\n"
            'Use the REPL to find: "What is the total dollar amount across all '
            'billing entries?"',
        },
    ],
    [
        {"role": "system", "content": SYSTEM_PROMPT},
        {
            "role": "user",
            "content": "Your context is a str with 15302 total characters.\n\n"
            "Start by examining the context variable to understand its structure, "
            "then answer: "
            '"List all unique department names mentioned."',
        },
    ],
    [
        {"role": "system", "content": SYSTEM_PROMPT},
        {
            "role": "user",
            "content": "Your context is a str with 6891 total characters.\n\n"
            "You have not interacted with the REPL environment yet. Your next action "
            "should be "
            'to look through the context. Answer: "How many records have status '
            'APPROVED?"',
        },
    ],
    # With explicit-repl hint (the variant that passes)
    [
        {
            "role": "system",
            "content": SYSTEM_PROMPT
            + "\n\nIMPORTANT: When you want to run Python, output a ```repl ... ``` "
            "fenced code block. Do not use any other tool-call syntax.",
        },
        {
            "role": "user",
            "content": "Your context is a str with 12286 total characters.\n\n"
            "Think step-by-step on what to do using the REPL environment to answer: "
            "\"How many lines beginning with 'TIMELY-FILING-ENTRY' appear?\"",
        },
    ],
    # More bare-default variations
    [
        {"role": "system", "content": SYSTEM_PROMPT},
        {
            "role": "user",
            "content": "Context has 9200 characters. Use the REPL to count "
            'how many times "DENIED" appears in the context.',
        },
    ],
    [
        {"role": "system", "content": SYSTEM_PROMPT},
        {
            "role": "user",
            "content": "Context is 11500 chars. Examine it and extract all dates.",
        },
    ],
    [
        {"role": "system", "content": SYSTEM_PROMPT},
        {
            "role": "user",
            "content": "You have a context variable with billing data. "
            "Write REPL code to parse and summarize it.",
        },
    ],
]


def tokenize_prompts(
    tokenizer: "PreTrainedTokenizerBase",
    prompts: list[list[dict[str, str]]],
    max_length: int = 1024,
) -> list["BatchEncoding"]:
    """Tokenize chat prompts into BatchEncoding objects for the observer."""
    batches = []
    for messages in prompts:
        text = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        encoded = tokenizer(
            text, return_tensors="pt", truncation=True, max_length=max_length
        )
        batches.append(encoded)
    return batches


def main() -> None:
    model_path = Path.home() / "src/reap/artifacts/models/gemma-4-26B-A4B-text"
    obs_path = (
        Path.home()
        / "src/reap/artifacts/gemma-4-26B-A4B-text"
        / "evol-codealpaca-v1/layerwise/observations_gemma4_layerwise.pt"
    )

    if not model_path.exists():
        sys.exit(f"Model not found at {model_path}")
    if not obs_path.exists():
        sys.exit(f"Original observations not found at {obs_path}")

    print(f"Loading original REAP observations from {obs_path}")
    orig_obs = torch.load(obs_path, weights_only=False)

    # Figure out which 32 experts were pruned per layer (lowest REAP scores)
    pruned_per_layer = {}
    for layer_idx in range(30):
        reap_scores = orig_obs[layer_idx]["reap"]
        pruned_per_layer[layer_idx] = set(reap_scores.argsort()[:32].tolist())

    print(f"Loading tokenizer from {model_path}")
    tokenizer = AutoTokenizer.from_pretrained(str(model_path))

    print(f"Tokenizing {len(TOOL_CALL_PROMPTS)} tool-call prompts")
    batches = tokenize_prompts(tokenizer, TOOL_CALL_PROMPTS)
    for i, b in enumerate(batches):
        print(f"  prompt {i}: {b['input_ids'].shape[1]} tokens")

    print(
        "\nLoading 26B model "
        "(low_cpu_mem_usage=True, no quantization - layerwise observer)"
    )
    model = AutoModelForCausalLM.from_pretrained(
        str(model_path),
        torch_dtype=torch.bfloat16,
        low_cpu_mem_usage=True,
    )
    model.eval()

    # Use the layerwise observer (one block on GPU at a time)
    from reap.layerwise_observer import LayerwiseGemma4MoEObserver
    from reap.observer import OBSERVER_CONFIG_REGISTRY

    observer_config = OBSERVER_CONFIG_REGISTRY["Gemma4ForCausalLM"](
        distance_measure="cosine",
        renormalize_router_weights=True,
        record_pruning_metrics_only=True,
    )
    observer = LayerwiseGemma4MoEObserver(
        model=model,
        hook_config=observer_config,
        free_offloaded_blocks=True,
    )

    print("\nRunning layerwise observation on tool-call prompts...")
    tc_obs = observer.record_all_blocks(batches)

    # Compare: for each layer, which experts are differentially important
    # for tool-call vs evol-codealpaca?
    print("\n" + "=" * 80)
    print(
        "DIFFERENTIAL EXPERT ANALYSIS: tool-call prompts vs evol-codealpaca calibration"
    )
    print("=" * 80)

    tc_total_tokens = tc_obs[0]["total_tokens"]
    orig_total_tokens = orig_obs[0]["total_tokens"].item()
    print(f"Original calibration: {orig_total_tokens} tokens")
    print(f"Tool-call prompts:    {tc_total_tokens} tokens")

    flagged_experts = []

    for layer_idx in range(30):
        pruned = pruned_per_layer[layer_idx]

        # Normalize frequencies to fractions
        orig_freq = orig_obs[layer_idx]["expert_frequency"].float() / orig_total_tokens
        tc_freq_raw = tc_obs[layer_idx].get("expert_frequency")
        if tc_freq_raw is None:
            continue
        tc_freq = (
            tc_freq_raw.float() / tc_total_tokens
            if tc_total_tokens > 0
            else tc_freq_raw.float()
        )

        # Normalize REAP scores
        orig_reap = orig_obs[layer_idx]["reap"]
        tc_reap_raw = tc_obs[layer_idx].get("reap")
        if tc_reap_raw is None:
            continue
        tc_reap = tc_reap_raw

        # Find pruned experts that are MORE important for tool-call prompts
        for expert_id in sorted(pruned):
            of = orig_freq[expert_id].item()
            tf = tc_freq[expert_id].item()
            orr = orig_reap[expert_id].item()
            tr = tc_reap[expert_id].item()

            # Flag if tool-call frequency or REAP is notably higher than calibration
            freq_ratio = tf / max(of, 1e-8)
            reap_ratio = tr / max(orr, 1e-8)

            if freq_ratio > 1.5 or reap_ratio > 1.5:
                flagged_experts.append(
                    {
                        "layer": layer_idx,
                        "expert": expert_id,
                        "orig_freq": of,
                        "tc_freq": tf,
                        "freq_ratio": freq_ratio,
                        "orig_reap": orr,
                        "tc_reap": tr,
                        "reap_ratio": reap_ratio,
                    }
                )

    if flagged_experts:
        print(f"\n{'PRUNED experts MORE important for tool-call prompts':}")
        print(
            f"{'Layer':>5} {'Expert':>6} {'Freq(orig)':>10} {'Freq(tc)':>10} "
            f"{'Freq ratio':>10} "
            f"{'REAP(orig)':>10} {'REAP(tc)':>10} {'REAP ratio':>10}"
        )
        print("-" * 82)
        for e in sorted(flagged_experts, key=lambda x: -x["reap_ratio"]):
            print(
                f"{e['layer']:5d} {e['expert']:6d} {e['orig_freq']:10.5f} "
                f"{e['tc_freq']:10.5f} "
                f"{e['freq_ratio']:10.2f} {e['orig_reap']:10.4f} {e['tc_reap']:10.4f} "
                f"{e['reap_ratio']:10.2f}"
            )
        print(
            f"\nTotal: {len(flagged_experts)} pruned experts flagged across "
            f"{len(set(e['layer'] for e in flagged_experts))} layers"
        )
    else:
        print("\nNo pruned experts show differential importance for tool-call prompts.")

    # Save for further analysis
    out_path = Path("scripts/tool_call_expert_analysis.json")
    with open(out_path, "w") as f:
        json.dump(
            {
                "flagged_experts": flagged_experts,
                "pruned_per_layer": {
                    str(k): sorted(v) for k, v in pruned_per_layer.items()
                },
                "tc_total_tokens": int(tc_total_tokens)
                if isinstance(tc_total_tokens, (int, float))
                else tc_total_tokens.item()
                if hasattr(tc_total_tokens, "item")
                else int(tc_total_tokens),
                "orig_total_tokens": orig_total_tokens,
            },
            f,
            indent=2,
        )
    print(f"\nFull analysis saved to {out_path}")


if __name__ == "__main__":
    main()

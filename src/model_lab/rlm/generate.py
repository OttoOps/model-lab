"""
Trajectory generator for RLM post-training.

Uses DeepSeek-V4-Flash (DeepInfra) as the teacher/orchestrator and
Qwen3.5-9B (local llama.cpp) as the sub-call model.

Captures JSONL trajectories that can be converted to SFT format
for fine-tuning Qwen3.5-9B into an RLM orchestrator via Unsloth Studio.
"""

import json
import multiprocessing
import os
import shutil
import signal
import sys
from concurrent.futures import as_completed
from concurrent.futures.process import BrokenProcessPool, ProcessPoolExecutor
from pathlib import Path
from types import FrameType
from typing import Any, NoReturn, cast

from dotenv import find_dotenv, load_dotenv
from prehend import RLM
from prehend.logger import RLMLogger

from model_lab.rlm.grading import grade_answer

TASK_TIMEOUT = 600


class TaskTimeout(Exception):
    pass


def _timeout_handler(signum: int, frame: FrameType | None) -> NoReturn:
    raise TaskTimeout(f"Task killed after {TASK_TIMEOUT}s")


load_dotenv(find_dotenv(usecwd=True))
load_dotenv(".env.secrets")

from model_lab.rlm import mapreduce  # noqa: E402  # reads its env at import until #15

DEEPINFRA_API_KEY = os.getenv("DEEPINFRA_API_KEY") or os.getenv("OPENAI_API_KEY")
LOCAL_LLM_BASE_URL = os.getenv("LOCAL_LLM_BASE_URL", "http://localhost:8080/v1")
LOCAL_LLM_MODEL = os.getenv("LOCAL_LLM_MODEL", "qwen3.5-9b")

TRAJECTORIES_DIR = Path("trajectories")
TASKS_DIR = Path("tasks")
SCRATCH_DIR = (TRAJECTORIES_DIR / "scratch").resolve()

# corpus-NIAH trajectory generation: route through the eval Harness so the trajectory
# distribution MATCHES inference (same system prompt, same offloaded-corpus tools), then
# rejection-sample - keep only grounded_correct. Self-distillation from the served
# Gnosis model by default (the find-tool 'baseline' arm; steer_fewshot backfires on
# unknowable labels, per the corpus-NIAH arm A/B). Override via env for an external
# teacher.
CORPUS_GEN_MODEL = os.getenv("CORPUS_GEN_MODEL", "local-model")
CORPUS_GEN_BASE_URL = os.getenv("CORPUS_GEN_BASE_URL", "http://127.0.0.1:8080/v1")
CORPUS_GEN_API_KEY = os.getenv("CORPUS_GEN_API_KEY", "not-needed")
CORPUS_GEN_ARM = os.getenv("CORPUS_GEN_ARM", "baseline")
# sentiment_/policy_ are NOT here: their synthetic mapreduce tools (review-polarity
# tally; SECTION/Case regex) mismatch the KB planted-fact design (a single 'DECISION ...
# approved/denied' or 'AUDIT FINDING ... compliant' line). Like niah, they are
# find-the-planted-line lookups, so they route to the comprehension path (chunk +
# delegate + return the label) which handles them uniformly.
MAPREDUCE_PREFIXES = ("contradict_",)

# task-id prefix -> (task_type, orchestrator prompt attr, whether the prompt needs the
# query injected)
_TYPED_TOOL_ROUTES = {
    "contradict_": ("contradiction", "CONTRADICTION_ORCHESTRATOR_PROMPT", False),
}

ORCHESTRATOR_PROMPT = (
    "You are an RLM (Recursive Language Model) orchestrator. You solve tasks by "
    "writing Python code in a REPL environment.\n\n"
    "Your REPL has a `context` variable containing the full input text. "
    "You NEVER see this text directly - only metadata (length, type, prefix). "
    "You must write code to interact with it programmatically.\n\n"
    "CRITICAL RULES - READ BEFORE WRITING ANY CODE:\n"
    "1. Write EXACTLY ONE ```repl block per response. STOP after it. Wait for "
    "output before writing more code. Multiple code blocks = broken execution.\n"
    "2. NEVER call context.count(), context.find(), re.search(), re.findall(), "
    "or ANY direct text operation on `context`. You are the ORCHESTRATOR. You "
    "chunk and delegate. Sub-RLMs do the searching.\n"
    "3. ONLY use ```repl fences. ```python blocks are NOT executed.\n\n"
    "AVAILABLE FUNCTIONS:\n"
    "- rlm_query(prompt) - Delegates work to a sub-RLM that gets its own REPL "
    "with the prompt as its `context` variable. The sub-RLM writes code to "
    "analyze its chunk programmatically (regex, find, slicing).\n"
    "- rlm_query_batched(prompts) - YOUR PRIMARY TOOL. Same as rlm_query but "
    "takes a LIST of prompts and runs all sub-RLMs IN PARALLEL. Returns a list "
    "of results in the same order. Use this to process multiple chunks at once.\n"
    "- llm_query(prompt) - Quick LM completion for SHORT text only (under 500 "
    "chars). Use only for summarizing or interpreting small sub-RLM results. "
    "NEVER pass context chunks to this.\n"
    "- answer - A dict to submit your final answer. Set answer['content'] to "
    "your answer string, then set answer['ready'] = True to finish.\n"
    "- SHOW_VARS() - Display all REPL variables.\n\n"
    "WORKFLOW (follow this EXACTLY - one step per response):\n"
    "Step 1 - Size check and format discovery:\n"
    "  ```repl\n"
    "  print(len(context))\n"
    "  print(context[:500])\n"
    "  ```\n"
    "Step 2 - Chunk and delegate (this is your ONLY job):\n"
    "Keep the sub-call prompt SHORT: just 'FIND: pattern' on the first line, "
    "then the chunk data. Nothing else.\n"
    "  ```repl\n"
    "  lines = context.split('\\n')\n"
    "  chunks, c = [], ''\n"
    "  for ln in lines:\n"
    "      if len(c) + len(ln) > 10000 and c:\n"
    "          chunks.append(c)\n"
    "          c = ''\n"
    "      c += ln + '\\n'\n"
    "  if c: chunks.append(c)\n"
    "  prompts = [f'FIND: category: food\\n\\n{{chunk}}' for chunk in chunks]\n"
    "  results = rlm_query_batched(prompts)\n"
    "  print(results)\n"
    "  ```\n"
    "Step 3 - Aggregate and answer:\n"
    "  ```repl\n"
    "  total = sum(int(r) for r in results if r.strip().isdigit())\n"
    "  answer['content'] = str(total)\n"
    "  answer['ready'] = True\n"
    "  ```\n\n"
    "Frame sub-queries neutrally: 'Search this text for X' not 'Decode this "
    "cipher'. The context is plaintext - random-looking text is filler, not "
    "ciphertext.\n\n"
    "HANDLING SUB-CALL FAILURES:\n"
    "If a result contains 'Error', split that chunk in half and retry:\n"
    "  ```repl\n"
    "  half = len(bad_chunk) // 2\n"
    "  r1 = rlm_query(f'instruction...\\n\\n{{bad_chunk[:half]}}')\n"
    "  r2 = rlm_query(f'instruction...\\n\\n{{bad_chunk[half:]}}')\n"
    "  ```\n"
    "Do not abandon a chunk on timeout - subdivide and retry.\n\n"
    "REMEMBER: You are a MANAGER. You never read `context` yourself. You chunk "
    "it, hand chunks to sub-RLMs via rlm_query/rlm_query_batched, and combine "
    "their results. That is ALL you do.\n\n"
    "{custom_tools_section}"
)


CHILD_PROMPT = (
    "You are a text-search worker. Your `context` variable starts with "
    "'FIND: pattern' on the first line, followed by text data.\n\n"
    "Extract the pattern from line 1, count how many times it appears in the "
    "rest of the text, and return the count.\n\n"
    "ALWAYS write this EXACT code (replacing the pattern):\n"
    "```repl\n"
    "import re\n"
    "lines = context.split('\\n', 1)\n"
    "pattern = lines[0].replace('FIND: ', '')\n"
    "data = lines[1] if len(lines) > 1 else ''\n"
    "count = len(re.findall(re.escape(pattern), data))\n"
    "answer['content'] = str(count)\n"
    "answer['ready'] = True\n"
    "```\n"
    "{custom_tools_section}"
)


COMPREHENSION_PROMPT = (
    "You are an RLM (Recursive Language Model) orchestrator. You solve tasks by "
    "writing Python code in a REPL environment.\n\n"
    "Your REPL has a `context` variable containing the full input text. "
    "You NEVER see this text directly - only metadata (length, type, prefix). "
    "You must write code to interact with it programmatically.\n\n"
    "CRITICAL RULES - READ BEFORE WRITING ANY CODE:\n"
    "1. Write EXACTLY ONE ```repl block per response. STOP after it. Wait for "
    "output before writing more code. Multiple code blocks = broken execution.\n"
    "2. NEVER call context.count(), context.find(), re.search(), re.findall(), "
    "or ANY direct text operation on `context`. You are the ORCHESTRATOR. You "
    "chunk and delegate. Sub-RLMs do the searching.\n"
    "3. ONLY use ```repl fences. ```python blocks are NOT executed.\n\n"
    "AVAILABLE FUNCTIONS:\n"
    "- rlm_query(prompt) - Delegates work to a sub-RLM that gets its own REPL "
    "with the prompt as its `context` variable. The sub-RLM writes code to "
    "analyze its chunk programmatically.\n"
    "- rlm_query_batched(prompts) - Same as rlm_query but takes a LIST of "
    "prompts and runs all sub-RLMs IN PARALLEL. Returns a list of results.\n"
    "- llm_query(prompt) - AVOID this. The sub-RLMs already reason for you. If "
    "you ever call it, the prompt MUST contain the actual text - never call it "
    "with just a question and no data.\n"
    "- answer - A dict to submit your final answer. Set answer['content'] to "
    "your answer string, then set answer['ready'] = True to finish.\n"
    "- SHOW_VARS() - Display all REPL variables.\n\n"
    "WORKFLOW (follow this EXACTLY - one step per response):\n"
    "Step 1 - Size check:\n"
    "  ```repl\n"
    "  print(len(context))\n"
    "  print(context[:500])\n"
    "  ```\n"
    "Step 2 - Chunk and delegate:\n"
    "Pass the QUESTION and the chunk to each sub-RLM. The sub-RLM will search "
    "the chunk for relevant information and return what it finds.\n"
    "  ```repl\n"
    "  lines = context.split('\\n')\n"
    "  chunks, c = [], ''\n"
    "  for ln in lines:\n"
    "      if len(c) + len(ln) > 30000 and c:\n"
    "          chunks.append(c)\n"
    "          c = ''\n"
    "      c += ln + '\\n'\n"
    "  if c: chunks.append(c)\n"
    "  question = 'What is the secret code?'\n"
    "  prompts = [f'QUESTION: {{question}}\\n\\n{{chunk}}' for chunk in chunks]\n"
    "  results = rlm_query_batched(prompts)\n"
    "  print(results)\n"
    "  ```\n"
    "Step 3 - Synthesize and answer:\n"
    "The sub-RLM results ALREADY contain the reasoned answer for each chunk. "
    "Your ONLY job is to pick the one REAL finding (non-NONE, not a 'not found' "
    "hedge). NEVER call llm_query() here - the sub-RLMs already did the reasoning.\n"
    "  ```repl\n"
    "  # Each sub-RLM returns the bare value or 'NONE'. Drop NONE and verbose "
    "non-answers\n"
    "  # (hedges), then take the FIRST real finding - the answer is a terse value, "
    "and with a\n"
    "  # strict child prompt only the chunk holding it answers. NEVER pick by "
    "longest: a wordy\n"
    "  # 'no such value here' from a filler chunk would beat the correct short value.\n"
    "  HEDGES = ('not found','no mention','not mention','cannot find',\"can't find\",\n"
    "            'does not contain','not present','no answer','no timely','not "
    "stated','unable to')\n"
    "  findings = [r.strip() for r in results if r.strip() and r.strip().upper() != "
    "'NONE'\n"
    "              and not any(h in r.strip().lower() for h in HEDGES)]\n"
    "  answer['content'] = findings[0] if findings else 'NONE'\n"
    "  answer['ready'] = True\n"
    "  ```\n\n"
    "IMPORTANT: Adapt the question in Step 2 to match the ACTUAL task query. "
    "The example above uses 'What is the secret code?' as a placeholder.\n\n"
    "DO NOT do multiple rounds of exploratory sub-calls. Step 2 delegates ONCE "
    "with the real question, Step 3 picks the answer. That is the whole job.\n\n"
    "Frame sub-queries neutrally: 'Search this text for X' not 'Decode this "
    "cipher'. The context is plaintext - random-looking text is filler.\n\n"
    "HANDLING SUB-CALL FAILURES:\n"
    "If a result contains 'Error', split that chunk in half and retry.\n\n"
    "REMEMBER: You are a MANAGER. You never read `context` yourself. You chunk "
    "it, hand chunks to sub-RLMs via rlm_query/rlm_query_batched, and combine "
    "their results. That is ALL you do.\n\n"
    "{custom_tools_section}"
)


CHILD_COMPREHENSION_PROMPT = (
    "You are a text-analysis worker. Your `context` variable starts with "
    "'QUESTION: ...' on the first line, followed by text data to analyze.\n\n"
    "The text contains many repeated filler lines. Your job is to extract the "
    "unique content, then use llm_query() to reason about it and answer the "
    "question.\n\n"
    "ALWAYS write this EXACT code:\n"
    "```repl\n"
    "parts = context.split('\\n', 1)\n"
    "question = parts[0].replace('QUESTION: ', '')\n"
    "data = parts[1] if len(parts) > 1 else ''\n"
    "seen = set()\n"
    "unique = []\n"
    "for line in data.split('\\n'):\n"
    "    s = line.strip()\n"
    "    if s and s not in seen:\n"
    "        unique.append(s)\n"
    "        seen.add(s)\n"
    "content = '\\n'.join(unique)\n"
    "result = llm_query(f'{{question}}\\n\\nAnswer with ONLY the exact "
    "value/number/word requested, nothing else. If the text does not contain the "
    "answer, reply with exactly NONE.\\n\\nText:\\n{{content}}')\n"
    "answer['content'] = result.strip() if result.strip() else 'NONE'\n"
    "answer['ready'] = True\n"
    "```\n"
    "{custom_tools_section}"
)


COMPREHENSION_NOSUB_PROMPT = (
    "You are an RLM (Recursive Language Model) orchestrator. You solve tasks by "
    "writing Python code in a REPL environment.\n\n"
    "Your REPL has a `context` variable containing the full input text. "
    "You can read this text directly using Python string operations.\n\n"
    "CRITICAL RULES:\n"
    "1. Write EXACTLY ONE ```repl block per response. STOP after it.\n"
    "2. ONLY use ```repl fences. ```python blocks are NOT executed.\n\n"
    "AVAILABLE FUNCTIONS:\n"
    "- llm_query(prompt) - LM completion for reasoning over extracted text. "
    "Include the actual text in the prompt - the LM has no access to your "
    "REPL variables.\n"
    "- answer - A dict to submit your final answer. Set answer['content'] to "
    "your answer string, then set answer['ready'] = True to finish.\n"
    "- SHOW_VARS() - Display all REPL variables.\n\n"
    "WORKFLOW (follow this EXACTLY):\n"
    "Step 1 - Inspect the context:\n"
    "  ```repl\n"
    "  print(len(context))\n"
    "  print(context[:1000])\n"
    "  ```\n"
    "Step 2 - Extract relevant content using Python:\n"
    "Use regex, string search, or line-by-line scanning to find the relevant "
    "parts of the context. Deduplicate filler lines.\n"
    "  ```repl\n"
    "  import re\n"
    "  seen = set()\n"
    "  unique = []\n"
    "  for line in context.split('\\n'):\n"
    "      s = line.strip()\n"
    "      if s and s not in seen:\n"
    "          unique.append(s)\n"
    "          seen.add(s)\n"
    "  content = '\\n'.join(unique[:200])\n"
    "  print(f'{{len(unique)}} unique lines')\n"
    "  print(content[:500])\n"
    "  ```\n"
    "Step 3 - Reason and answer:\n"
    "Pass the extracted content and question to llm_query for reasoning, "
    "or answer directly if the answer is clear from the extracted text.\n"
    "  ```repl\n"
    "  result = llm_query(f'Question: {{question}}\\n\\nText:\\n{{content}}\\n\\n"
    "Answer with ONLY the exact value requested.')\n"
    "  answer['content'] = result.strip()\n"
    "  answer['ready'] = True\n"
    "  ```\n\n"
    "You work DIRECTLY with the context - no sub-RLM delegation. Use Python "
    "string operations and llm_query for reasoning.\n\n"
    "{custom_tools_section}"
)


MULTIHOP_PROMPT = (
    "You are an RLM (Recursive Language Model) orchestrator. You solve tasks by "
    "writing Python code in a REPL environment.\n\n"
    "Your REPL has a `context` variable containing the full input text. "
    "You NEVER see this text directly - only metadata (length, type, prefix). "
    "You must write code to interact with it programmatically.\n\n"
    "CRITICAL RULES - READ BEFORE WRITING ANY CODE:\n"
    "1. Write EXACTLY ONE ```repl block per response. STOP after it. Wait for "
    "output before writing more code. Multiple code blocks = broken execution.\n"
    "2. NEVER call context.count(), context.find(), re.search(), re.findall(), "
    "or ANY direct text operation on `context`. You are the ORCHESTRATOR. You "
    "chunk and delegate. Sub-RLMs do the searching.\n"
    "3. ONLY use ```repl fences. ```python blocks are NOT executed.\n\n"
    "AVAILABLE FUNCTIONS:\n"
    "- rlm_query(prompt) - Delegates work to a sub-RLM that gets its own REPL "
    "with the prompt as its `context` variable. The sub-RLM writes code to "
    "analyze its chunk programmatically.\n"
    "- rlm_query_batched(prompts) - Same as rlm_query but takes a LIST of "
    "prompts and runs all sub-RLMs IN PARALLEL. Returns a list of results.\n"
    "- llm_query(prompt) - Quick LM completion for SHORT text only (under 500 "
    "chars). Use only for summarizing or interpreting small sub-RLM results. "
    "NEVER pass context chunks to this.\n"
    "- answer - A dict to submit your final answer. Set answer['content'] to "
    "your answer string, then set answer['ready'] = True to finish.\n"
    "- SHOW_VARS() - Display all REPL variables.\n\n"
    "THIS IS A MULTI-HOP TASK. The answer requires chaining facts that live in "
    "DIFFERENT chunks. No single chunk contains the full answer. You must:\n"
    "1. Extract relevant facts from each chunk (not try to answer directly)\n"
    "2. Pool the extracted facts\n"
    "3. Chain them to reach the answer\n\n"
    "WORKFLOW (follow this EXACTLY - one step per response):\n"
    "Step 1 - Size check:\n"
    "  ```repl\n"
    "  print(len(context))\n"
    "  print(context[:500])\n"
    "  ```\n"
    "Step 2 - Chunk and EXTRACT facts (not answer - EXTRACT):\n"
    "Pass the QUESTION to each sub-RLM along with its chunk. The sub-RLM will "
    "extract any statements relevant to the question - not answer it, just find "
    "the relevant passages.\n"
    "  ```repl\n"
    "  lines = context.split('\\n')\n"
    "  chunks, c = [], ''\n"
    "  for ln in lines:\n"
    "      if len(c) + len(ln) > 30000 and c:\n"
    "          chunks.append(c)\n"
    "          c = ''\n"
    "      c += ln + '\\n'\n"
    "  if c: chunks.append(c)\n"
    "  question = 'What does Alice own?'\n"
    "  prompts = [f'EXTRACT: {{question}}\\n\\n{{chunk}}' for chunk in chunks]\n"
    "  results = rlm_query_batched(prompts)\n"
    "  print(results)\n"
    "  ```\n"
    "Step 3 - Chain the extracted facts to answer the question:\n"
    "The sub-RLM results are extracted facts (or NONE for chunks with no relevant "
    "content). Collect the non-NONE facts and chain them to answer the question.\n"
    "  ```repl\n"
    "  facts = [r.strip() for r in results if r.strip() and r.strip().upper() != "
    "'NONE']\n"
    "  if facts:\n"
    "      chain = '\\n'.join(facts)\n"
    "      result = llm_query(f'Chain these facts to answer: "
    "{{question}}\\n\\nFacts:\\n{{chain}}\\n\\n"
    "Answer with ONLY the final value (a short phrase). Nothing else.')\n"
    "      answer['content'] = result.strip()\n"
    "  else:\n"
    "      answer['content'] = 'NONE'\n"
    "  answer['ready'] = True\n"
    "  ```\n\n"
    "IMPORTANT: Adapt the question in Steps 2 and 3 to match the ACTUAL task "
    "query. The example above uses 'What does Alice own?' as a placeholder.\n\n"
    "DO NOT try to answer the question from a single chunk. This is multi-hop: "
    "the facts you need are SPREAD across different chunks. Extract first, chain "
    "second.\n\n"
    "REMEMBER: You are a MANAGER. You never read `context` yourself. You chunk "
    "it, hand chunks to sub-RLMs via rlm_query/rlm_query_batched, and combine "
    "their results. That is ALL you do.\n\n"
    "{custom_tools_section}"
)


CHILD_MULTIHOP_PROMPT = (
    "You are a fact-extraction worker. Your `context` variable starts with "
    "'EXTRACT: <question>' on the first line, followed by text data.\n\n"
    "Your job is to find and return any statements in the text that are RELEVANT "
    "to answering the question. Do NOT answer the question yourself - just extract "
    "the relevant passages. The text may contain filler or unrelated content; "
    "ignore anything not relevant to the question.\n\n"
    "ALWAYS write this EXACT code:\n"
    "```repl\n"
    "parts = context.split('\\n', 1)\n"
    "question = parts[0].replace('EXTRACT: ', '')\n"
    "data = parts[1] if len(parts) > 1 else ''\n"
    "seen = set()\n"
    "unique = []\n"
    "for line in data.split('\\n'):\n"
    "    s = line.strip()\n"
    "    if s and s not in seen:\n"
    "        unique.append(s)\n"
    "        seen.add(s)\n"
    "content = '\\n'.join(unique)\n"
    "result = llm_query(f'Extract any facts from this text relevant to: "
    "{{question}}\\n\\n"
    "Return ONLY the relevant sentences, copied verbatim, one per line. "
    "Include facts about people, places, or things mentioned in the question, AND "
    "facts that connect those entities to other entities (e.g. locations, ownership, "
    "relationships). If nothing is relevant, reply NONE.\\n\\nText:\\n{{content}}')\n"
    "answer['content'] = result.strip() if result.strip() else 'NONE'\n"
    "answer['ready'] = True\n"
    "```\n"
    "{custom_tools_section}"
)


# The JSON example uses doubled braces: prehend's build_rlm_system_prompt calls
# .format(custom_tools_section=...) on the WHOLE system prompt, so unescaped
# braces raise KeyError before the first completion of every --confidence run.
CONFIDENCE_SUFFIX = (
    "\n\nCONFIDENCE REPORTING (required at end of EVERY response):\n"
    "After your code block, on a NEW line, report your confidence in this "
    "step's correctness:\n"
    '{{"confidence": N}}\n'
    "where N is 0-100. Be precise: 100 = certain, 50 = guessing, "
    "0 = no idea. This line MUST appear after every response you give."
)


AGG_PREFIXES = ("agg_",)
MULTIHOP_PREFIXES = ("multihop_",)
REASONING_PREFIXES = ("contradict_", "policy_", "sentiment_")


def make_rlm(
    task_name: str,
    verbose: bool = True,
    max_iterations: int = 10,
    max_depth: int = 3,
    timeout: int = 600,
    child_max_iterations: int = 5,
    child_system_prompt: str | None = None,
    orchestrator_prompt: str | None = None,
    custom_tools: dict[str, Any] | None = None,
    confidence: bool = False,
) -> tuple[RLM, RLMLogger]:
    prompt = orchestrator_prompt or ORCHESTRATOR_PROMPT
    if confidence:
        prompt = prompt.replace(
            "{custom_tools_section}",
            CONFIDENCE_SUFFIX + "\n\n{custom_tools_section}",
        )

    logger = RLMLogger(log_dir=str(TRAJECTORIES_DIR / "raw"), file_name=task_name)

    rlm = RLM(
        backend="openai",
        backend_kwargs={
            "model_name": os.getenv("TEACHER_MODEL", "google/gemma-4-31B-it-turbo"),
            "base_url": os.getenv(
                "TEACHER_BASE_URL", "https://api.deepinfra.com/v1/openai"
            ),
            "api_key": os.getenv("TEACHER_API_KEY", DEEPINFRA_API_KEY),
        },
        other_backends=["openai"],
        other_backend_kwargs=[
            {
                "model_name": os.getenv("SUBCALL_MODEL", "google/gemma-4-26b-a4b"),
                "base_url": os.getenv("SUBCALL_BASE_URL", LOCAL_LLM_BASE_URL),
                "api_key": os.getenv("SUBCALL_API_KEY", "not-needed"),
                # Recursive sub-calls (llm_query/rlm_query) are mechanical extraction,
                # not reasoning. gemma CoT here is ~40x slower and its reasoning eats
                # the sub-call max_tokens cap, truncating answers. Disable thinking on
                # the SUBCALL backend only; the root orchestrator keeps CoT (gemma
                # reasons better with it). A/B toggle (default off = "split"):
                # RLM_SUBCALL_THINKING=1 keeps CoT on the recursive sub-calls too.
                # TEMPORARY: clean-data CoT A/B only; remove after the decision.
                "default_extra_body": {
                    "chat_template_kwargs": {
                        "enable_thinking": os.getenv("RLM_SUBCALL_THINKING") == "1"
                    }
                },
            }
        ],
        environment="local",
        max_iterations=max_iterations,
        max_depth=max_depth,
        max_tokens=None,
        max_timeout=timeout,
        max_errors=3,
        child_max_iterations=child_max_iterations,
        custom_system_prompt=prompt,
        child_system_prompt=child_system_prompt,
        custom_tools=custom_tools,
        environment_kwargs={"max_output_chars": 500},
        logger=logger,
        verbose=verbose,
    )

    return rlm, logger


def load_tasks(filter_type: str | None = None) -> list[dict[str, Any]]:
    tasks = []
    for task_file in sorted(TASKS_DIR.glob("*.json")):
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


def run_task(rlm: RLM, task: dict[str, Any]) -> dict[str, Any]:
    context = task["context"]
    query = task["query"]
    expected = task.get("expected_answer")

    response = rlm.completion(context, query)

    return {
        "task_id": task.get("id", "unknown"),
        "query": query,
        "expected_answer": expected,
        "rlm_response": response.response,
        "correct": grade_answer(
            task.get("id", "unknown"), query, expected, response.response
        ),
    }


def run_corpus_task(
    task: dict[str, Any], candidate_name: str, *, timeout: int
) -> dict[str, Any]:
    """Generate one corpus-NIAH trajectory via the eval Harness (distribution match
    with benchmark.py). Logs per-step to trajectories/raw for convert_to_sft; scores
    3-way + grounding. `correct` == grounded_correct so the SFT filter keeps only
    trajectories that actually retrieved-then-answered (not lucky/ungrounded hits)."""
    from prehend import Harness

    from model_lab.rlm import corpus_niah

    custom_tools, accessed, briefing = corpus_niah.build_corpus_tools(
        task["corpus"], CORPUS_GEN_ARM
    )
    logger = RLMLogger(log_dir=str(TRAJECTORIES_DIR / "raw"), file_name=candidate_name)
    harness = Harness(
        model=CORPUS_GEN_MODEL,
        base_url=CORPUS_GEN_BASE_URL,
        api_key=CORPUS_GEN_API_KEY,
        timeout=timeout,
        runtime="auto",
        logger=logger,
        custom_tools=custom_tools,
        dynamic_kv_pool=(os.getenv("PREHEND_DYNAMIC_KV_POOL") == "1"),
    )
    response = harness.completion(briefing, task["query"])
    score = corpus_niah.score_outcome(task, response.response, accessed)
    return {
        # task_id = candidate_name (matches the raw-log filename stem) so
        # convert_to_sft's per-file correct-filter keeps ONLY grounded_correct
        # candidates; convert groups back to the base id for best-of-K. (The base
        # task id is retained separately for analysis.)
        "task_id": candidate_name,
        "base_task_id": task.get("id", "unknown"),
        "query": task["query"],
        "expected_answer": task.get("expected_answer"),
        "rlm_response": response.response,
        "correct": score["outcome"] == "grounded_correct",
        "outcome": score["outcome"],
        "grounded": score["grounded"],
        "refused": score["refused"],
        "arm": CORPUS_GEN_ARM,
        "trace": list(accessed),
    }


def _candidate_worker(
    task: dict[str, Any], task_id: str, candidate_name: str, timeout: int
) -> dict[str, Any]:
    """Run one corpus-NIAH candidate under its own wall-clock cap.

    Executes in a forked pool worker's MAIN thread, so the SIGALRM cap works
    exactly as in the serial path (prehend's LocalREPL is not thread-safe
    across instances - see the 2026-07-02 parallel-candidates spec). Always
    returns a plain dict, never raises: the executor only ever transports
    picklable results, and an error entry matches the serial path's shape.
    """
    try:
        signal.signal(signal.SIGALRM, _timeout_handler)
        signal.alarm(timeout + 60)
        result = run_corpus_task(task, candidate_name, timeout=timeout)
        signal.alarm(0)
        return result
    except (TaskTimeout, Exception) as e:
        signal.alarm(0)
        return {"task_id": task_id, "error": str(e), "correct": False}


def _terminate_pool_children() -> None:
    """Terminate live pool workers so SIGTERM teardown doesn't orphan them
    mid-generation against a server that's about to be torn down."""
    for p in multiprocessing.active_children():
        p.terminate()


def _run_candidates_parallel(
    pool: ProcessPoolExecutor,
    task: dict[str, Any],
    task_id: str,
    candidates: int,
    timeout: int,
) -> tuple[list[dict[str, Any]], bool]:
    """Run all K candidates of one task on the pool.

    Returns (results ordered by candidate index, pool_broken). Finish order is
    nondeterministic; appending sorted by index keeps run_results.json
    deterministic. A dead worker (BrokenProcessPool) becomes an error entry
    and flags the pool for recreation so one crash can't kill the campaign.
    """
    futs = {
        pool.submit(_candidate_worker, task, task_id, f"{task_id}_c{ci}", timeout): ci
        for ci in range(candidates)
    }
    collected: dict[int, dict[str, Any]] = {}
    broken = False
    for fut in as_completed(futs):
        ci = futs[fut]
        try:
            result = fut.result()
        except BrokenProcessPool as e:
            result = {
                "task_id": task_id,
                "error": f"worker died: {e}",
                "correct": False,
            }
            broken = True
        except Exception as e:
            result = {"task_id": task_id, "error": str(e), "correct": False}
        summary = (
            result.get("rlm_response")
            if "outcome" in result
            else result.get("error", "")
        )
        print(
            f"  [c{ci}] {result.get('outcome', 'FAILED')} "
            f"grounded={result.get('grounded')}: {str(summary)[:120]}"
        )
        collected[ci] = result
    ordered = []
    for ci in sorted(collected):
        result = collected[ci]
        result["candidate"] = ci
        ordered.append(result)
    return ordered, broken


def completed_task_ids(candidates: int = 1) -> set[str]:
    import re

    raw_dir = TRAJECTORIES_DIR / "raw"
    if not raw_dir.exists():
        return set()

    # Logger appends _YYYY-MM-DD_HH-MM-SS_hexhash to the task name
    suffix = re.compile(r"_\d{4}-\d{2}-\d{2}_\d{2}-\d{2}-\d{2}_[0-9a-f]+$")
    candidate_suffix = re.compile(r"_c\d+$")

    # Map base_task_id -> set of candidate indices found
    task_candidates: dict[str, set[int]] = {}
    for f in raw_dir.glob("*.jsonl"):
        name = suffix.sub("", f.stem)
        if name == f.stem:
            continue
        # Extract candidate index if present
        m = candidate_suffix.search(name)
        if m:
            ci = int(name[m.start() + 2 :])
            base_id = name[: m.start()]
        else:
            ci = 0
            base_id = name
        task_candidates.setdefault(base_id, set()).add(ci)

    # A task is complete when it has all required candidate indices
    required = set(range(candidates))
    return {tid for tid, cis in task_candidates.items() if cis >= required}


def run_all(
    verbose: bool = True,
    filter_type: str | None = None,
    max_depth: int = 3,
    max_iterations: int = 10,
    timeout: int = 600,
    child_max_iterations: int = 5,
    no_subcall: bool = False,
    candidates: int = 1,
    confidence: bool = False,
    parallel_candidates: int = 1,
) -> None:
    TRAJECTORIES_DIR.mkdir(parents=True, exist_ok=True)
    (TRAJECTORIES_DIR / "raw").mkdir(exist_ok=True)
    (TRAJECTORIES_DIR / "results").mkdir(exist_ok=True)
    (TRAJECTORIES_DIR / "leaves").mkdir(
        exist_ok=True
    )  # per-task extract/reduce/verify records
    # Prune any leftover map-reduce scratch from interrupted prior runs.
    if SCRATCH_DIR.exists():
        shutil.rmtree(SCRATCH_DIR, ignore_errors=True)
    SCRATCH_DIR.mkdir(parents=True, exist_ok=True)

    tasks = load_tasks(filter_type)
    if not tasks:
        print(f"No tasks found in {TASKS_DIR}/. Create JSON task files first.")
        print("Run: python -m model_lab.tasks.make_tasks")
        sys.exit(1)

    done = completed_task_ids(candidates)
    remaining = [t for t in tasks if t.get("id", "") not in done]
    print(
        f"Loaded {len(tasks)} tasks, {len(done)} already done, {len(remaining)} "
        "remaining"
    )

    if not remaining:
        print("All tasks complete.")
        return

    results_path = TRAJECTORIES_DIR / "results" / "run_results.json"
    results = []
    if results_path.exists():
        with open(results_path) as f:
            results = json.load(f)

    # Candidate-level process pool (corpus_niah only), created lazily on first
    # use. Fork context: workers inherit CORPUS_GEN_* module state, and each
    # worker's main thread can run its own SIGALRM cap. While the pool exists a
    # SIGTERM (campaign teardown) terminates workers instead of orphaning them.
    pool: ProcessPoolExecutor | None = None
    prev_sigterm = None

    def _sigterm_handler(signum: int, frame: FrameType | None) -> NoReturn:
        _terminate_pool_children()
        sys.exit(143)

    def _get_pool() -> ProcessPoolExecutor:
        nonlocal pool, prev_sigterm
        if pool is None:
            if prev_sigterm is None:
                prev_sigterm = signal.signal(signal.SIGTERM, _sigterm_handler)
            pool = ProcessPoolExecutor(
                max_workers=min(parallel_candidates, candidates),
                mp_context=multiprocessing.get_context("fork"),
            )
        return pool

    for i, task in enumerate(remaining):
        task_id = task.get("id", f"task_{i}")
        print(f"\n[{i + 1}/{len(remaining)}] Running: {task_id}")

        # corpus-NIAH: offloaded-corpus tasks run through the eval Harness (own tools +
        # 3-way/grounding scorer), not the make_rlm context-chunking path. Each
        # candidate is an independent rejection-sample; resume + logging are unchanged.
        if task.get("type") == "corpus_niah":
            if parallel_candidates > 1 and candidates > 1:
                ordered, broken = _run_candidates_parallel(
                    _get_pool(), task, task_id, candidates, timeout
                )
                results.extend(ordered)
                if broken:
                    cast(ProcessPoolExecutor, pool).shutdown(
                        wait=False, cancel_futures=True
                    )
                    pool = None  # recreated on next task
                with open(results_path, "w") as f:
                    json.dump(results, f, indent=2)
                continue
            for ci in range(candidates):
                candidate_name = f"{task_id}_c{ci}" if candidates > 1 else task_id
                if candidates > 1:
                    print(f"  candidate {ci + 1}/{candidates}")
                try:
                    signal.signal(signal.SIGALRM, _timeout_handler)
                    signal.alarm(timeout + 60)
                    result = run_corpus_task(task, candidate_name, timeout=timeout)
                    signal.alarm(0)
                    if candidates > 1:
                        result["candidate"] = ci
                    results.append(result)
                    print(
                        f"  {result['outcome']} grounded={result['grounded']}: "
                        f"{result['rlm_response'][:120]}"
                    )
                except (TaskTimeout, Exception) as e:
                    signal.alarm(0)
                    print(
                        f"  {'TIMEOUT' if isinstance(e, TaskTimeout) else 'FAILED'}: "
                        f"{e}"
                    )
                    entry: dict[str, Any] = {
                        "task_id": task_id,
                        "error": str(e),
                        "correct": False,
                    }
                    if candidates > 1:
                        entry["candidate"] = ci
                    results.append(entry)
            with open(results_path, "w") as f:
                json.dump(results, f, indent=2)
            continue

        iters = max_iterations
        if max_iterations == 10 and task_id.startswith(REASONING_PREFIXES):
            iters = 20

        # Determine routing once per task (depends on task_id prefix, not candidate).
        # Build make_rlm kwargs reused for each candidate.
        is_mapreduce = task_id.startswith(MAPREDUCE_PREFIXES)
        rlm_base_kwargs: dict[str, Any] = dict(
            verbose=verbose,
            max_depth=max_depth,
            timeout=timeout,
            child_max_iterations=child_max_iterations,
            confidence=confidence,
        )
        mr_route = None
        if is_mapreduce:
            prefix = next(p for p in _TYPED_TOOL_ROUTES if task_id.startswith(p))
            task_type, prompt_attr, needs_query = _TYPED_TOOL_ROUTES[prefix]
            orch_prompt = getattr(mapreduce, prompt_attr)
            if needs_query:
                orch_prompt = orch_prompt.replace(
                    "'QUESTION'", json.dumps(task.get("query", ""))
                )
            mr_iters = iters if iters != 20 else 8  # thin orchestrator; few iterations
            rlm_base_kwargs.update(
                max_iterations=mr_iters, orchestrator_prompt=orch_prompt
            )
            mr_route = (task_type,)  # stash for per-candidate scratch/tools setup
        elif no_subcall and not is_mapreduce:
            # SRLM no-subcall mode: orchestrator processes context directly
            # with Python string ops + llm_query, no sub-RLM delegation.
            rlm_base_kwargs.update(
                max_iterations=iters, orchestrator_prompt=COMPREHENSION_NOSUB_PROMPT
            )
        elif task_id.startswith(MULTIHOP_PREFIXES):
            rlm_base_kwargs.update(
                max_iterations=iters,
                child_system_prompt=CHILD_MULTIHOP_PROMPT,
                orchestrator_prompt=MULTIHOP_PROMPT,
            )
        elif task_id.startswith(AGG_PREFIXES):
            rlm_base_kwargs.update(
                max_iterations=iters,
                child_system_prompt=CHILD_PROMPT,
                orchestrator_prompt=ORCHESTRATOR_PROMPT,
            )
        else:
            rlm_base_kwargs.update(
                max_iterations=iters,
                child_system_prompt=CHILD_COMPREHENSION_PROMPT,
                orchestrator_prompt=COMPREHENSION_PROMPT,
            )

        for ci in range(candidates):
            candidate_name = f"{task_id}_c{ci}" if candidates > 1 else task_id
            if candidates > 1:
                print(f"  candidate {ci + 1}/{candidates}")

            task_scratch = None
            if mr_route is not None:
                (task_type,) = mr_route
                task_scratch = str(SCRATCH_DIR / candidate_name)
                leaf_log = str(TRAJECTORIES_DIR / "leaves" / f"{candidate_name}.jsonl")
                mr_tools = mapreduce.make_tools(
                    task_scratch, task_type, log_path=leaf_log
                )
                rlm, logger = make_rlm(
                    candidate_name, custom_tools=mr_tools, **rlm_base_kwargs
                )
            else:
                rlm, logger = make_rlm(candidate_name, **rlm_base_kwargs)

            try:
                signal.signal(signal.SIGALRM, _timeout_handler)
                signal.alarm(timeout + 60)
                result = run_task(rlm, task)
                signal.alarm(0)
                if candidates > 1:
                    result["candidate"] = ci
                results.append(result)
                print(f"  Response: {result['rlm_response'][:200]}")
                if result["expected_answer"]:
                    print(f"  Expected: {result['expected_answer']}")
            except TaskTimeout as e:
                signal.alarm(0)
                print(f"  TIMEOUT: {e}")
                entry = {
                    "task_id": task_id,
                    "error": str(e),
                    "correct": False,
                }
                if candidates > 1:
                    entry["candidate"] = ci
                results.append(entry)
            except Exception as e:
                signal.alarm(0)
                print(f"  FAILED: {e}")
                entry = {
                    "task_id": task_id,
                    "error": str(e),
                    "correct": False,
                }
                if candidates > 1:
                    entry["candidate"] = ci
                results.append(entry)
            finally:
                if task_scratch and os.path.isdir(task_scratch):
                    shutil.rmtree(task_scratch, ignore_errors=True)

    if pool is not None:
        pool.shutdown(wait=False, cancel_futures=True)
    if prev_sigterm is not None:
        signal.signal(signal.SIGTERM, prev_sigterm)

    with open(results_path, "w") as f:
        json.dump(results, f, indent=2)

    print(f"\nDone. {len(results)} results saved to {results_path}")
    print(f"Raw trajectories in {TRAJECTORIES_DIR / 'raw'}/")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Generate RLM training trajectories")
    parser.add_argument("--quiet", action="store_true", help="Suppress verbose output")
    parser.add_argument(
        "--tasks", default=None, help="Filter tasks by type: niah, agg, multihop, etc."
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
        "--child-max-iterations",
        type=int,
        default=5,
        help="Max iterations for child sub-RLMs (default: 5)",
    )
    parser.add_argument(
        "--no-subcall",
        action="store_true",
        help="Use no-subcall comprehension mode for all non-mapreduce tasks (SRLM "
        "paper finding)",
    )
    parser.add_argument(
        "--confidence",
        action="store_true",
        help="Append confidence elicitation suffix to orchestrator prompts",
    )
    parser.add_argument(
        "--candidates",
        type=int,
        default=1,
        help="Number of trajectory candidates per task (default: 1)",
    )
    parser.add_argument(
        "--parallel-candidates",
        type=int,
        default=1,
        help="Run up to N candidates of one task concurrently (corpus_niah "
        "tasks only; same-task candidates share the vllm prefix cache). "
        "Default: 1 (serial, unchanged behavior)",
    )
    args = parser.parse_args()
    run_all(
        verbose=not args.quiet,
        filter_type=args.tasks,
        max_depth=args.max_depth,
        max_iterations=args.max_iterations,
        timeout=args.timeout,
        child_max_iterations=args.child_max_iterations,
        no_subcall=args.no_subcall,
        confidence=args.confidence,
        candidates=args.candidates,
        parallel_candidates=args.parallel_candidates,
    )

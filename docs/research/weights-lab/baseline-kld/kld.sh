#!/usr/bin/env bash
set -uo pipefail
EV=$HOME/qwen4-bench/eval
B=/srv/models/unsloth-qwen4-35b-a3b-gguf
PPL=$HOME/src/llama.cpp-eval/build/bin/llama-perplexity
W=$EV/data/wikitext-2-raw/wiki.test.raw
REF=$EV/kld/ref-bf16.kld
COMMON=(-f "$W" -c 512 --chunks 100 -b 2048 -ub 2048 -fa on -ngl 99)
mkdir -p "$EV/kld"
until grep -q DL_DONE "$EV/bf16-dl.log"; do
  grep -q DL_FAILED "$EV/bf16-dl.log" && { echo "KLD_FAILED download"; exit 1; }
  sleep 30
done
if [ ! -f "$EV/kld/ref.ok" ]; then
  gpu-policy run --need 30000 --wait=86400 -- "$PPL" -m "$B/BF16/Qwen4-35B-A3B-BF16-00001-of-00003.gguf" "${COMMON[@]}" \
    -ncmoe 30 -ot 'per_layer_token_embd=CPU' --kl-divergence-base "$REF" > "$EV/kld/ref.log" 2>&1 \
    && touch "$EV/kld/ref.ok" && echo KLD_REF_DONE || { echo "KLD_FAILED ref"; tail -30 "$EV/kld/ref.log"; exit 1; }
fi
for K in hcq8 udxl; do
  case $K in
    hcq8) M=$B/Q4_K_S-hcq8/Qwen4-35B-A3B-Q4_K_S-hcq8-00001-of-00002.gguf ;;
    udxl) M=$B/UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf ;;
  esac
  gpu-policy run --need 28000 --wait=86400 -- "$PPL" -m "$M" --shard "$B/engram/Qwen4-35B-A3B-engram-Q8_0.gguf_file" "${COMMON[@]}" \
    -ot 'per_layer_token_embd=CPU' --kl-divergence-base "$REF" --kl-divergence > "$EV/kld/$K.log" 2>&1 \
    && echo "KLD_DONE $K" || { echo "KLD_FAILED $K"; tail -30 "$EV/kld/$K.log"; }
done
echo KLD_ALL_DONE

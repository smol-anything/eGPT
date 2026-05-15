#!/usr/bin/env bash
# Initialize eGPT model(s) and push to HuggingFace Hub (LLMsHub/eGPT-{size}-untrained).
#
# Prerequisites:
#   huggingface-cli login   (needs write access to LLMsHub org)
#
# Usage:
#   bash scripts/init_model.sh 100M
#   bash scripts/init_model.sh all
#   SIZE=500M NO_PUSH=1 bash scripts/init_model.sh
#   SIZE=1B TOKENIZER=meta-llama/Meta-Llama-3-8B bash scripts/init_model.sh
set -euo pipefail

SIZE=${1:-${SIZE:-all}}
TOKENIZER=${TOKENIZER:-google/byt5-small}
NO_PUSH=${NO_PUSH:-0}

PUSH_FLAG=""
[[ "${NO_PUSH}" == "1" ]] && PUSH_FLAG="--no-push"

echo "size      : ${SIZE}"
echo "tokenizer : ${TOKENIZER}"
echo "push      : $([[ -z ${PUSH_FLAG} ]] && echo yes || echo no)"
echo

python scripts/init_model.py \
    --size "${SIZE}" \
    --tokenizer "${TOKENIZER}" \
    ${PUSH_FLAG}

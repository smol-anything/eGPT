#!/usr/bin/env bash
# Train a BPE tokenizer on a text corpus and save in HuggingFace format.
#
# Usage:
#   bash scripts/train_tokenizer.sh                              # defaults
#   DATA=data/train.txt bash scripts/train_tokenizer.sh
#   DATA=data/ VOCAB_SIZE=32000 OUTPUT=tokenizers/big bash scripts/train_tokenizer.sh
#
# After training, use in eGPT:
#   torchrun -m eGPT.train config=eGPT/configs/gpt_125M.yaml \
#       data.tokenizer.type=huggingface \
#       data.tokenizer.name_or_path=${OUTPUT}
set -euo pipefail

DATA=${DATA:-data/}
OUTPUT=${OUTPUT:-tokenizers/egpt-bpe}
VOCAB_SIZE=${VOCAB_SIZE:-16000}
MIN_FREQ=${MIN_FREQ:-2}

echo "data     : ${DATA}"
echo "output   : ${OUTPUT}"
echo "vocab    : ${VOCAB_SIZE}"
echo "min_freq : ${MIN_FREQ}"
echo

python scripts/train_tokenizer.py \
    --data "${DATA}" \
    --output "${OUTPUT}" \
    --vocab-size "${VOCAB_SIZE}" \
    --min-freq "${MIN_FREQ}"

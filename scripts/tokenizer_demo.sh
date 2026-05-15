#!/usr/bin/env bash
# Demo the eGPT tokenizer.  Defaults to the bytes backend (same as lingua training).
#
# Usage:
#   bash scripts/tokenizer_demo.sh
#   bash scripts/tokenizer_demo.sh "your text here"
#   bash scripts/tokenizer_demo.sh --type huggingface --model gpt2
#   bash scripts/tokenizer_demo.sh --type sentencepiece --model path/to/tokenizer.model
set -euo pipefail

python scripts/test_tokenizer.py "$@"

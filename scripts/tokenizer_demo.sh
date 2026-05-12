#!/usr/bin/env bash
# Demonstrate the three tokenizer backends on a single sentence.
#
# Usage:
#   bash scripts/tokenizer_demo.sh
#   bash scripts/tokenizer_demo.sh "your text here"
#   HF_MODEL=gpt2 bash scripts/tokenizer_demo.sh
#   SP_MODEL=path/to/tokenizer.model bash scripts/tokenizer_demo.sh
set -euo pipefail

TEXT=${1:-"The quick brown fox jumps over the lazy dog."}
HF_MODEL=${HF_MODEL:-}
SP_MODEL=${SP_MODEL:-}

run() {
    python - "$@" <<'PYEOF'
import sys
from hfGPT.tokenizer import TokenizerConfig, build_tokenizer

label, tok_type, name_or_path = sys.argv[1], sys.argv[2], sys.argv[3] or None
text = sys.argv[4]

tok = build_tokenizer(TokenizerConfig(type=tok_type, name_or_path=name_or_path))
ids = tok.encode(text)
preview = ids[:10]
print(f"{label}")
print(f"  vocab_size : {tok.vocab_size}")
print(f"  n_tokens   : {len(ids)}")
print(f"  ids        : {preview}{'...' if len(ids) > 10 else ''}")
print(f"  roundtrip  : {tok.decode(ids)!r}")
PYEOF
}

echo "text: \"${TEXT}\""
echo

run "bytes"          bytes  ""          "${TEXT}"

if [[ -n "${HF_MODEL}" ]]; then
    echo
    run "huggingface (${HF_MODEL})"  huggingface  "${HF_MODEL}"  "${TEXT}"
else
    echo
    echo "huggingface — set HF_MODEL=<name_or_path> to test, e.g. HF_MODEL=gpt2"
fi

if [[ -n "${SP_MODEL}" ]]; then
    echo
    run "sentencepiece (${SP_MODEL})"  sentencepiece  "${SP_MODEL}"  "${TEXT}"
else
    echo "sentencepiece — set SP_MODEL=<path/to/tokenizer.model> to test"
fi

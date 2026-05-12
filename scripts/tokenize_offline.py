"""Tokenize a HuggingFace dataset once and save to disk for repeated training runs.

Usage:
    python scripts/tokenize_offline.py config=hfGPT/configs/gpt_125M_offline.yaml
    python scripts/tokenize_offline.py config=... data.tokenized_dir=data/tokens data.num_proc=16
"""

import sys
import json
from pathlib import Path

from hfGPT.train import load_config
from hfGPT.data import offline_tokenize


def main():
    cfg = load_config(sys.argv[1:])

    if not cfg.data.offline:
        print("warning: data.offline is false — set data.offline=true to enable offline mode")

    if not cfg.data.tokenized_dir:
        raise ValueError("data.tokenized_dir must be set")

    print(f"dataset  : {cfg.data.dataset_name} / {cfg.data.dataset_config or 'default'}")
    print(f"split    : {cfg.data.dataset_split}")
    print(f"tokenizer: {cfg.data.tokenizer.type}  {cfg.data.tokenizer.name_or_path or ''}")
    print(f"output   : {cfg.data.tokenized_dir}")
    print()

    out = offline_tokenize(cfg.data)

    meta_path = Path(out) / "meta.json"
    if meta_path.exists():
        meta = json.loads(meta_path.read_text())
        n_tokens = meta["num_tokens"]
        n_seqs = (n_tokens - 1) // (cfg.data.seq_len + 1)
        print(f"done — {n_tokens:,} tokens  {n_seqs:,} sequences at seq_len={cfg.data.seq_len}")


if __name__ == "__main__":
    main()

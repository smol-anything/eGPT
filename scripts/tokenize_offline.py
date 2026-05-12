"""
Standalone offline tokenization script.

Tokenizes a HuggingFace dataset once and writes a flat binary file that
hfGPT's DataLoader memory-maps during training — no re-tokenization on
subsequent runs.

Usage:
    python scripts/tokenize_offline.py config=hfGPT/configs/gpt_125M_offline.yaml

    # Override the output dir on the fly:
    python scripts/tokenize_offline.py \\
        config=hfGPT/configs/gpt_125M_offline.yaml \\
        data.tokenized_dir=data/my_dataset_tokenized \\
        data.num_proc=16
"""

import sys
import json
from pathlib import Path

from hfGPT.train import load_config
from hfGPT.data import offline_tokenize


def main():
    cfg = load_config(sys.argv[1:])

    if not cfg.data.offline:
        print(
            "Warning: data.offline is false in the config. "
            "Set data.offline=true or override with data.offline=true on the CLI."
        )

    if not cfg.data.tokenized_dir:
        raise ValueError("data.tokenized_dir must be set for offline tokenization.")

    print(f"Dataset  : {cfg.data.dataset_name} / {cfg.data.dataset_config}")
    print(f"Split    : {cfg.data.dataset_split}")
    print(f"Tokenizer: {cfg.data.tokenizer.type} ({cfg.data.tokenizer.name_or_path or 'built-in'})")
    print(f"Output   : {cfg.data.tokenized_dir}")
    print(f"Workers  : {cfg.data.num_proc}")
    print()

    out = offline_tokenize(cfg.data)

    meta_path = Path(out) / "meta.json"
    if meta_path.exists():
        meta = json.loads(meta_path.read_text())
        num_tokens = meta["num_tokens"]
        seq_len    = cfg.data.seq_len
        num_seqs   = (num_tokens - 1) // (seq_len + 1)
        print()
        print(f"Tokenization complete.")
        print(f"  Total tokens : {num_tokens:,}")
        print(f"  Sequences    : {num_seqs:,}  (at seq_len={seq_len})")
        print(f"  Output dir   : {out}")


if __name__ == "__main__":
    main()

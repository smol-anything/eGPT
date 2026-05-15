"""Train a BPE tokenizer on a text corpus and save in HuggingFace format.

The saved tokenizer can be loaded with AutoTokenizer.from_pretrained() and used
directly in eGPT configs via:
    data.tokenizer.type=huggingface
    data.tokenizer.name_or_path=./tokenizers/my-tokenizer

Usage:
    python scripts/train_tokenizer.py --data data/train.txt --output tokenizers/my-tokenizer
    python scripts/train_tokenizer.py --data data/ --vocab-size 8000 --output tokenizers/math-bpe
    python scripts/train_tokenizer.py --data data/ --vocab-size 32000 --output tokenizers/my-tokenizer --min-freq 5
"""

import argparse
import glob
import os
from pathlib import Path

from tokenizers import ByteLevelBPETokenizer
from transformers import PreTrainedTokenizerFast


SPECIAL_TOKENS = ["<|endoftext|>", "<|pad|>", "<|unk|>"]


def collect_files(data: str) -> list[str]:
    p = Path(data)
    if p.is_file():
        return [str(p)]
    if p.is_dir():
        files = sorted(glob.glob(str(p / "**" / "*.txt"), recursive=True))
        if not files:
            raise FileNotFoundError(f"No .txt files found under {data}")
        return files
    raise FileNotFoundError(f"{data} is not a file or directory")


def train(files: list[str], vocab_size: int, min_frequency: int, output: str):
    print(f"training on {len(files)} file(s)  vocab_size={vocab_size}  min_freq={min_frequency}")
    for f in files:
        print(f"  {f}")

    tokenizer = ByteLevelBPETokenizer()
    tokenizer.train(
        files=files,
        vocab_size=vocab_size,
        min_frequency=min_frequency,
        special_tokens=SPECIAL_TOKENS,
    )

    out = Path(output)
    out.mkdir(parents=True, exist_ok=True)
    tokenizer.save_model(str(out))
    print(f"\nsaved vocab + merges → {out}")

    fast = PreTrainedTokenizerFast(
        tokenizer_file=str(out / "tokenizer.json") if (out / "tokenizer.json").exists() else None,
        vocab_file=str(out / "vocab.json"),
        merges_file=str(out / "merges.txt"),
        bos_token="<|endoftext|>",
        eos_token="<|endoftext|>",
        unk_token="<|unk|>",
        pad_token="<|pad|>",
    )
    fast.save_pretrained(str(out))
    print(f"saved HF tokenizer    → {out}")
    print(f"\nload with:")
    print(f"  AutoTokenizer.from_pretrained('{output}')")
    print(f"\nuse in eGPT config:")
    print(f"  data.tokenizer.type=huggingface data.tokenizer.name_or_path={output}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True,
                        help="Text file or directory of .txt files to train on")
    parser.add_argument("--output", required=True,
                        help="Directory to save the trained tokenizer")
    parser.add_argument("--vocab-size", type=int, default=16_000)
    parser.add_argument("--min-freq", type=int, default=2,
                        help="Minimum token frequency to include in vocab")
    args = parser.parse_args()

    files = collect_files(args.data)
    train(files, args.vocab_size, args.min_freq, args.output)


if __name__ == "__main__":
    main()

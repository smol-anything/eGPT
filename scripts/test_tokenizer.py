"""Test eGPT tokenizer backends — runs all three by default.

Usage:
    python scripts/test_tokenizer.py
    python scripts/test_tokenizer.py "your text here"
    python scripts/test_tokenizer.py "your text" --hf-model meta-llama/Llama-3.2-1B
    python scripts/test_tokenizer.py "your text" --sp-model path/to/tokenizer.model
"""

import argparse

from eGPT.tokenizer import TokenizerConfig, build_tokenizer, BytesTokenizer, HFTokenizer, SPTokenizer


def _byte_piece(i: int) -> str:
    if i == 256:
        return "<BOS>"
    if i == 257:
        return "<EOS>"
    c = chr(i)
    return c if 32 <= i <= 126 else f"\\x{i:02x}"


def _pieces(tok, ids):
    if isinstance(tok, BytesTokenizer):
        return [_byte_piece(i) for i in ids]
    if isinstance(tok, HFTokenizer):
        return tok._tok.convert_ids_to_tokens(ids)
    if isinstance(tok, SPTokenizer):
        return [tok._sp.IdToPiece(i) for i in ids]
    return ids


def show(label: str, tok, text: str):
    ids = tok.encode(text, add_bos=True, add_eos=True)
    pieces = _pieces(tok, ids)
    decoded = tok.decode([i for i in ids if i not in (tok.bos_id, tok.eos_id)])

    print(f"[{label}]  vocab={tok.vocab_size}  n_tokens={len(ids)}")
    print(f"  ids     : {ids}")
    print(f"  tokens  : {pieces}")
    print(f"  decoded : {decoded!r}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("text", nargs="?", default="(4*x^4 + x^3 + 3*x^2 + 4*x + 1) - (x^2 + 3*x + 4) = 4*x^4 + x^3 + 2*x^2 + 7*x + 5"X``)
    parser.add_argument("--hf-model", default="gpt2", help="HuggingFace model name or path")
    parser.add_argument("--sp-model", default=None, help="Path to SentencePiece .model file")
    args = parser.parse_args()

    print(f"input: {args.text!r}\n")

    show("bytes", build_tokenizer(TokenizerConfig(type="bytes")), args.text)
    print()

    show(f"huggingface:{args.hf_model}", build_tokenizer(TokenizerConfig(type="huggingface", name_or_path=args.hf_model)), args.text)
    print()

    if args.sp_model:
        show(f"sentencepiece:{args.sp_model}", build_tokenizer(TokenizerConfig(type="sentencepiece", name_or_path=args.sp_model)), args.text)
    else:
        print("[sentencepiece]  set --sp-model path/to/tokenizer.model to run")


if __name__ == "__main__":
    main()

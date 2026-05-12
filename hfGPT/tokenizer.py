"""
Tokenizer abstractions for hfGPT.

Supported backends:
  bytes        – raw byte-level encoding; vocab_size=258 (BOS=256, EOS=257)
  huggingface  – any tokenizer on the HuggingFace Hub via AutoTokenizer
  sentencepiece – local SentencePiece .model file
"""

import abc
from dataclasses import dataclass
from typing import List, Optional


# ── Config ────────────────────────────────────────────────────────────────────

@dataclass
class TokenizerConfig:
    type: str = "bytes"           # bytes | huggingface | sentencepiece
    name_or_path: Optional[str] = None  # HF model name or path to SP .model file


# ── Abstract base ─────────────────────────────────────────────────────────────

class Tokenizer(abc.ABC):
    vocab_size: int
    bos_id: Optional[int]
    eos_id: Optional[int]

    @abc.abstractmethod
    def encode(self, text: str, add_bos: bool = True, add_eos: bool = True) -> List[int]:
        ...

    @abc.abstractmethod
    def decode(self, ids: List[int]) -> str:
        ...


# ── Bytes ─────────────────────────────────────────────────────────────────────

class BytesTokenizer(Tokenizer):
    """Encodes text as raw UTF-8 bytes.  BOS=256, EOS=257, vocab_size=258."""

    vocab_size = 258
    bos_id = 256
    eos_id = 257

    def encode(self, text: str, add_bos: bool = True, add_eos: bool = True) -> List[int]:
        ids = list(text.encode("utf-8", errors="replace"))
        if add_bos:
            ids = [self.bos_id] + ids
        if add_eos:
            ids = ids + [self.eos_id]
        return ids

    def decode(self, ids: List[int]) -> str:
        raw = bytes(i for i in ids if 0 <= i <= 255)
        return raw.decode("utf-8", errors="replace")


# ── HuggingFace ───────────────────────────────────────────────────────────────

class HFTokenizer(Tokenizer):
    """Thin wrapper around any HuggingFace AutoTokenizer."""

    def __init__(self, name_or_path: str):
        from transformers import AutoTokenizer
        self._tok = AutoTokenizer.from_pretrained(name_or_path, use_fast=True)
        self.vocab_size = len(self._tok)
        self.bos_id = self._tok.bos_token_id
        self.eos_id = self._tok.eos_token_id

    def encode(self, text: str, add_bos: bool = True, add_eos: bool = True) -> List[int]:
        ids = self._tok.encode(text, add_special_tokens=False)
        if add_bos and self.bos_id is not None:
            ids = [self.bos_id] + ids
        if add_eos and self.eos_id is not None:
            ids = ids + [self.eos_id]
        return ids

    def decode(self, ids: List[int]) -> str:
        return self._tok.decode(ids, skip_special_tokens=True)


# ── SentencePiece ─────────────────────────────────────────────────────────────

class SPTokenizer(Tokenizer):
    """SentencePiece tokenizer loaded from a local .model file."""

    def __init__(self, model_path: str):
        import sentencepiece as spm
        self._sp = spm.SentencePieceProcessor()
        self._sp.Load(model_path)
        self.vocab_size = self._sp.vocab_size()
        self.bos_id = self._sp.bos_id()
        self.eos_id = self._sp.eos_id()

    def encode(self, text: str, add_bos: bool = True, add_eos: bool = True) -> List[int]:
        return self._sp.Encode(text, add_bos=add_bos, add_eos=add_eos)

    def decode(self, ids: List[int]) -> str:
        return self._sp.Decode(ids)


# ── Factory ───────────────────────────────────────────────────────────────────

def build_tokenizer(cfg: TokenizerConfig) -> Tokenizer:
    if cfg.type == "bytes":
        return BytesTokenizer()
    if cfg.type == "huggingface":
        assert cfg.name_or_path, "name_or_path required for huggingface tokenizer"
        return HFTokenizer(cfg.name_or_path)
    if cfg.type == "sentencepiece":
        assert cfg.name_or_path, "name_or_path required for sentencepiece tokenizer"
        return SPTokenizer(cfg.name_or_path)
    raise ValueError(f"Unknown tokenizer type: {cfg.type!r}")

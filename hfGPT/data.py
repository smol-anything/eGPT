"""
Dataset loading for hfGPT.

Two modes controlled by DataConfig.offline:

  online  (default) – stream from HuggingFace Hub; tokenize and pack on-the-fly.
                       No local storage required.  Each GPU rank gets an
                       independently seeded shuffle so data is non-overlapping.

  offline           – tokenize the full dataset once into a flat binary file,
                       then memory-map it for zero-copy reads on every future run.
                       Ideal for large datasets that will be trained on repeatedly.
                       Run offline_tokenize() once before training starts.

Both modes expose the same DataLoader interface and produce
(input_ids, labels) pairs of shape (batch_size, seq_len).

Checkpoint resumption:
  DataLoader.state_dict() / DataLoader.load_state_dict() let the training
  script save and restore data-pipeline position alongside model weights.
"""

import functools
import json
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterator, List, Optional

import numpy as np
import torch

from hfGPT.tokenizer import Tokenizer, TokenizerConfig, build_tokenizer

logger = logging.getLogger(__name__)

# ── Config ────────────────────────────────────────────────────────────────────

@dataclass
class DataConfig:
    # HuggingFace dataset coordinates
    dataset_name: str = ""
    dataset_config: Optional[str] = None   # e.g. "sample-10BT" for fineweb-edu
    dataset_split: str = "train"
    text_column: str = "text"

    # offline tokenization
    offline: bool = False
    tokenized_dir: Optional[str] = None    # where to save/load tokens.bin + meta.json

    # shape
    seq_len: int = 2048
    batch_size: int = 4                    # per-GPU micro-batch size
    seed: int = 42

    # HuggingFace loading
    cache_dir: Optional[str] = None
    num_proc: int = 8                      # parallel workers for offline tokenization

    tokenizer: TokenizerConfig = field(default_factory=TokenizerConfig)


# ── Offline: one-time tokenization ───────────────────────────────────────────

_TOKENS_FILE = "tokens.bin"
_META_FILE   = "meta.json"

# Module-level tokenizer cache so datasets.map workers don't rebuild it on
# every example.  Each worker process gets its own copy.
_worker_tok: Optional[Tokenizer] = None
_worker_tok_cfg: Optional[tuple] = None


def _get_worker_tokenizer(tok_type: str, tok_path: Optional[str]) -> Tokenizer:
    global _worker_tok, _worker_tok_cfg
    key = (tok_type, tok_path)
    if _worker_tok_cfg != key:
        cfg = TokenizerConfig(type=tok_type, name_or_path=tok_path)
        _worker_tok = build_tokenizer(cfg)
        _worker_tok_cfg = key
    return _worker_tok


def _map_tokenize(batch: dict, tok_type: str, tok_path: Optional[str], text_col: str) -> dict:
    tok = _get_worker_tokenizer(tok_type, tok_path)
    return {"input_ids": [tok.encode(t, add_bos=True, add_eos=True) for t in batch[text_col]]}


def offline_tokenize(cfg: DataConfig) -> Path:
    """
    Tokenize the HuggingFace dataset once and write to cfg.tokenized_dir.

    Output:
      {tokenized_dir}/tokens.bin  – flat uint32 array of all token IDs
      {tokenized_dir}/meta.json   – metadata (num_tokens, vocab_size, …)

    Idempotent: does nothing if the output already exists.
    In distributed training, call this on rank 0 only then barrier.
    """
    from datasets import load_dataset

    assert cfg.tokenized_dir, "tokenized_dir must be set for offline mode"
    out = Path(cfg.tokenized_dir)
    out.mkdir(parents=True, exist_ok=True)

    bin_path  = out / _TOKENS_FILE
    meta_path = out / _META_FILE
    if bin_path.exists() and meta_path.exists():
        logger.info(f"[offline] Tokenized data found at {out} — skipping.")
        return out

    logger.info(f"[offline] Loading {cfg.dataset_name!r} …")
    dataset = load_dataset(
        cfg.dataset_name,
        name=cfg.dataset_config,
        split=cfg.dataset_split,
        cache_dir=cfg.cache_dir,
        num_proc=cfg.num_proc,
    )

    fn = functools.partial(
        _map_tokenize,
        tok_type=cfg.tokenizer.type,
        tok_path=cfg.tokenizer.name_or_path,
        text_col=cfg.text_column,
    )
    logger.info(f"[offline] Tokenizing {len(dataset):,} examples with {cfg.num_proc} workers …")
    tokenized = dataset.map(
        fn,
        batched=True,
        batch_size=512,
        num_proc=cfg.num_proc,
        remove_columns=dataset.column_names,
        desc="Tokenizing",
    )

    logger.info("[offline] Concatenating …")
    total = sum(len(row) for row in tokenized["input_ids"])
    buf = np.empty(total, dtype=np.uint32)
    pos = 0
    for ids in tokenized["input_ids"]:
        arr = np.asarray(ids, dtype=np.uint32)
        buf[pos : pos + len(arr)] = arr
        pos += len(arr)

    logger.info(f"[offline] Writing {total:,} tokens → {bin_path}")
    buf.tofile(bin_path)

    tok = build_tokenizer(cfg.tokenizer)
    meta_path.write_text(
        json.dumps({
            "num_tokens": int(total),
            "vocab_size": tok.vocab_size,
            "tokenizer_type": cfg.tokenizer.type,
            "dataset_name": cfg.dataset_name,
            "dataset_config": cfg.dataset_config,
        }, indent=2)
    )
    logger.info("[offline] Done.")
    return out


# ── Internal sequence generators ──────────────────────────────────────────────

def _offline_sequences(
    cfg: DataConfig,
    rank: int,
    world_size: int,
    start_epoch: int,
    start_local_pos: int,
) -> Iterator[np.ndarray]:
    """
    Yields token pairs (seq_len, 2) from a memory-mapped binary file.

    The file is split into world_size equal stripes; each rank owns one.
    Within its stripe the rank shuffles sequence order every epoch with a
    deterministic seed so training is non-repetitive but reproducible.
    """
    meta = json.loads((Path(cfg.tokenized_dir) / _META_FILE).read_text())
    tokens = np.memmap(
        Path(cfg.tokenized_dir) / _TOKENS_FILE,
        dtype=np.uint32, mode="r", shape=(meta["num_tokens"],)
    )
    stride = cfg.seq_len + 1
    total_seqs = (meta["num_tokens"] - 1) // stride
    per_rank   = total_seqs // world_size
    r_start    = rank * per_rank
    r_end      = r_start + per_rank

    epoch     = start_epoch
    start_pos = start_local_pos

    while True:
        rng = np.random.default_rng(cfg.seed + rank + epoch * world_size)
        idx = np.arange(r_start, r_end, dtype=np.int64)
        rng.shuffle(idx)

        for local_pos in range(start_pos, len(idx)):
            t0  = int(idx[local_pos]) * stride
            chunk = tokens[t0 : t0 + stride].astype(np.int64)
            yield np.stack([chunk[:-1], chunk[1:]], axis=1)  # (seq_len, 2)

        epoch    += 1
        start_pos = 0


def _online_sequences(
    cfg: DataConfig,
    rank: int,
    start_sequences: int,
) -> Iterator[np.ndarray]:
    """
    Streams from HuggingFace, tokenizes and packs into seq_len sequences.

    On resume, fast-forwards past start_sequences by counting (not by running
    the model), which is bounded by the checkpoint interval.
    """
    from datasets import load_dataset

    dataset = load_dataset(
        cfg.dataset_name,
        name=cfg.dataset_config,
        split=cfg.dataset_split,
        cache_dir=cfg.cache_dir,
        streaming=True,
    ).shuffle(seed=cfg.seed + rank, buffer_size=10_000)

    tok = build_tokenizer(cfg.tokenizer)
    buf: List[int] = []
    produced = 0

    if start_sequences:
        logger.info(f"[online] Rank {rank}: fast-forwarding {start_sequences:,} sequences …")

    for example in dataset:
        buf.extend(tok.encode(example[cfg.text_column], add_bos=True, add_eos=True))

        while len(buf) >= cfg.seq_len + 1:
            chunk = buf[: cfg.seq_len + 1]
            buf   = buf[cfg.seq_len + 1 :]
            produced += 1

            if produced <= start_sequences:
                continue   # fast-forward without yielding

            arr = np.array(chunk, dtype=np.int64)
            yield np.stack([arr[:-1], arr[1:]], axis=1)  # (seq_len, 2)


# ── DataLoader ────────────────────────────────────────────────────────────────

class DataLoader:
    """
    Stateful infinite dataloader.

    Yields (input_ids, labels) CPU tensors of shape (batch_size, seq_len).
    Move them to GPU in the training loop.

    State is preserved across checkpoints via state_dict() / load_state_dict().
    Call iter(dataloader) after load_state_dict() to restart from saved position.
    """

    def __init__(self, cfg: DataConfig, rank: int, world_size: int):
        self.cfg        = cfg
        self.rank       = rank
        self.world_size = world_size
        # offline state
        self._epoch     = 0
        self._local_pos = 0
        # online state
        self._seqs_produced = 0

    # ── Public iteration ──────────────────────────────────────────────────────

    def __iter__(self) -> Iterator[tuple[torch.Tensor, torch.Tensor]]:
        if self.cfg.offline:
            seq_gen = _offline_sequences(
                self.cfg, self.rank, self.world_size,
                self._epoch, self._local_pos,
            )
        else:
            seq_gen = _online_sequences(
                self.cfg, self.rank, self._seqs_produced,
            )
        yield from self._batch(seq_gen)

    def _batch(
        self, seq_gen: Iterator[np.ndarray]
    ) -> Iterator[tuple[torch.Tensor, torch.Tensor]]:
        buf: List[np.ndarray] = []
        for pair in seq_gen:
            buf.append(pair)
            if self.cfg.offline:
                self._local_pos += 1
            else:
                self._seqs_produced += 1
            if len(buf) == self.cfg.batch_size:
                batch = np.stack(buf)          # (B, seq_len, 2)
                yield (
                    torch.from_numpy(batch[:, :, 0]),  # input_ids
                    torch.from_numpy(batch[:, :, 1]),  # labels
                )
                buf = []

    # ── Checkpoint state ──────────────────────────────────────────────────────

    def state_dict(self) -> dict:
        if self.cfg.offline:
            return {"epoch": self._epoch, "local_pos": self._local_pos}
        return {"seqs_produced": self._seqs_produced}

    def load_state_dict(self, state: dict):
        if self.cfg.offline:
            self._epoch     = state.get("epoch", 0)
            self._local_pos = state.get("local_pos", 0)
        else:
            self._seqs_produced = state.get("seqs_produced", 0)

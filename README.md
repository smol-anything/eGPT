# hfGPT

A clean, self-contained LLM pre-training pipeline built on top of HuggingFace datasets.  
No framework lock-in — pure PyTorch with DDP and FSDP support.

---

## Highlights

- **LLaMA-style architecture** — RMSNorm, RoPE, Grouped-Query Attention (GQA), SwiGLU FFN
- **HuggingFace datasets** — stream any dataset from the Hub with no download required
- **Two tokenization modes** — on-the-fly streaming or one-time offline tokenization with memory-mapped reuse
- **Multi-GPU parallelism** — DDP (default) and FSDP for larger models, both via `torchrun`
- **YAML + CLI config** — every value overridable from the command line with dot-notation
- **Automatic checkpointing** — saves model, optimizer, and data-pipeline position; resumes transparently
- **Optional W&B logging** — one config key away

---

## Installation

**Requirements:** Python ≥ 3.11, PyTorch ≥ 2.5, CUDA-capable GPU(s).

### conda

```bash
conda create -n hfgpt python=3.11 -y
conda activate hfgpt

git clone git@github.com:macabdul9/hfGPT.git
cd hfGPT
pip install -e .

# Optional extras
pip install -e ".[sentencepiece]"   # SentencePiece tokenizer support
pip install -e ".[huggingface]"     # HuggingFace AutoTokenizer support
```

### uv

```bash
git clone git@github.com:macabdul9/hfGPT.git
cd hfGPT

uv venv --python 3.11
source .venv/bin/activate

uv pip install -e .

# Optional extras
uv pip install -e ".[sentencepiece]"
uv pip install -e ".[huggingface]"
```

PyTorch with CUDA is not always pulled in automatically by the extras metadata.
If `torch` is not already installed in your environment, install it manually:

```bash
# CUDA 12.1
pip install torch --index-url https://download.pytorch.org/whl/cu121
# or with uv
uv pip install torch --index-url https://download.pytorch.org/whl/cu121
```

---

## Quick Start

### Single GPU

```bash
python -m hfGPT.train config=hfGPT/configs/gpt_125M.yaml
```

### Multi-GPU (DDP, single node)

```bash
torchrun --nproc_per_node=4 -m hfGPT.train config=hfGPT/configs/gpt_125M.yaml
```

### Multi-node

```bash
# Node 0 (master)
torchrun --nnodes=2 --nproc_per_node=8 \
         --node_rank=0 --master_addr=<NODE0_IP> --master_port=29500 \
         -m hfGPT.train config=hfGPT/configs/gpt_125M.yaml

# Node 1
torchrun --nnodes=2 --nproc_per_node=8 \
         --node_rank=1 --master_addr=<NODE0_IP> --master_port=29500 \
         -m hfGPT.train config=hfGPT/configs/gpt_125M.yaml
```

### CLI overrides

Any config key can be overridden from the command line using dot-notation:

```bash
torchrun --nproc_per_node=4 -m hfGPT.train \
    config=hfGPT/configs/gpt_125M.yaml \
    name=my_run \
    model.dim=1024 \
    model.n_layers=24 \
    training.lr=1e-4 \
    training.grad_acc_steps=8 \
    data.batch_size=8 \
    parallelism.backend=fsdp \
    logging.wandb_project=my-project
```

### Launch script

`scripts/pretrain.sh` wraps the above with environment variable overrides:

```bash
bash scripts/pretrain.sh                              # defaults (4 GPUs, gpt_125M config)
N_GPUS=8 BACKEND=fsdp bash scripts/pretrain.sh
N_GPUS=2 CONFIG=hfGPT/configs/gpt_125M.yaml LR=1e-4 bash scripts/pretrain.sh
```

---

## Configuration

All settings live in a single YAML file.  
See [`hfGPT/configs/gpt_125M.yaml`](hfGPT/configs/gpt_125M.yaml) for a fully annotated example.

### Top-level keys

| Key | Description |
|---|---|
| `name` | Run name (used for W&B and log files) |
| `dump_dir` | Directory for checkpoints, logs, and config snapshot |

### `model`

| Key | Default | Description |
|---|---|---|
| `dim` | 768 | Model (embedding) dimension |
| `n_layers` | 12 | Number of transformer layers |
| `n_heads` | 12 | Number of query attention heads |
| `n_kv_heads` | 12 | Number of key/value heads — set `< n_heads` to enable GQA |
| `head_dim` | null | Head dimension; defaults to `dim // n_heads` |
| `ffn_multiplier` | 4.0 | FFN hidden ≈ `dim × ffn_multiplier × 2/3`, rounded to `multiple_of` |
| `multiple_of` | 256 | Rounds FFN hidden dim to this multiple |
| `max_seq_len` | 2048 | Maximum sequence length (must match `data.seq_len`) |
| `norm_eps` | 1e-5 | RMSNorm epsilon |
| `rope_theta` | 10000.0 | RoPE base frequency |
| `weight_tying` | false | Tie input embeddings and output projection |
| `vocab_size` | -1 | Auto-set from the tokenizer at startup |

### `data`

| Key | Default | Description |
|---|---|---|
| `dataset_name` | — | HuggingFace dataset identifier, e.g. `"HuggingFaceFW/fineweb-edu"` |
| `dataset_config` | null | Dataset config/subset, e.g. `"sample-10BT"` |
| `dataset_split` | `"train"` | Dataset split |
| `text_column` | `"text"` | Column that contains the raw text |
| `offline` | false | Enable offline pre-tokenization (see below) |
| `tokenized_dir` | null | Path to save/load the binary token cache (offline mode) |
| `seq_len` | 2048 | Sequence length for training |
| `batch_size` | 4 | Per-GPU micro-batch size |
| `seed` | 42 | Data shuffling seed |
| `num_proc` | 8 | Parallel workers for offline tokenization |
| `tokenizer.type` | `"bytes"` | `bytes` \| `huggingface` \| `sentencepiece` |
| `tokenizer.name_or_path` | null | HF model name or path to `.model` file |

### `training`

| Key | Default | Description |
|---|---|---|
| `steps` | 100000 | Total optimizer steps |
| `seed` | 42 | Training RNG seed |
| `grad_acc_steps` | 4 | Gradient accumulation steps (effective batch = `batch_size × grad_acc_steps × n_gpus`) |
| `lr` | 3e-4 | Peak learning rate |
| `weight_decay` | 0.1 | AdamW weight decay |
| `beta1` / `beta2` | 0.9 / 0.95 | AdamW betas |
| `grad_clip` | 1.0 | Gradient clipping norm |
| `warmup_steps` | 2000 | Linear LR warmup steps |
| `lr_min_ratio` | 0.1 | Final LR = `lr × lr_min_ratio` (cosine schedule) |
| `model_dtype` | `"bf16"` | `bf16` or `fp32` |
| `compile` | false | Enable `torch.compile` for ~15% throughput gain |

### `parallelism`

| Key | Default | Description |
|---|---|---|
| `backend` | `"ddp"` | `ddp` (DistributedDataParallel) or `fsdp` (FullyShardedDataParallel) |

DDP is recommended for models that fit in a single GPU's memory (≤ ~1B parameters with bf16).  
FSDP shards weights, gradients, and optimizer states across all GPUs — use for larger models.

### `checkpoint`

| Key | Default | Description |
|---|---|---|
| `every` | 1000 | Save a checkpoint every N optimizer steps |
| `keep` | 3 | Keep the N most recent checkpoints |
| `resume` | null | Path to a checkpoint dir to resume from; if null, auto-detects the latest |

### `logging`

| Key | Default | Description |
|---|---|---|
| `every` | 10 | Log metrics every N optimizer steps |
| `wandb_project` | null | W&B project name (W&B logging disabled if null) |
| `wandb_entity` | null | W&B entity (user or org) |
| `wandb_tags` | `[]` | Tags attached to the W&B run |

---

## Tokenizers

### Bytes (default)
Raw UTF-8 bytes.  `vocab_size=258` (256 bytes + BOS + EOS).  No external dependency.
```yaml
tokenizer:
  type: bytes
```

### HuggingFace AutoTokenizer
Any tokenizer available on the HuggingFace Hub.
```yaml
tokenizer:
  type: huggingface
  name_or_path: "meta-llama/Llama-3.2-1B"   # or a local path
```

### SentencePiece
```yaml
tokenizer:
  type: sentencepiece
  name_or_path: tokenizer/tokenizer.model
```

---

## Offline Tokenization

For large datasets that you will train on repeatedly, tokenize once and memory-map the result.
The binary cache is only written on the first run; subsequent runs skip tokenization automatically.

**Step 1 — tokenize (run once, no GPU needed):**
```bash
python scripts/tokenize_offline.py config=hfGPT/configs/gpt_125M_offline.yaml
```

**Step 2 — train (uses cached tokens):**
```bash
torchrun --nproc_per_node=4 -m hfGPT.train \
    config=hfGPT/configs/gpt_125M_offline.yaml
```

In distributed training, rank 0 runs the tokenizer and all other ranks wait at a barrier — no manual coordination needed.

---

## Model Architecture

```
GPT
├── embed          nn.Embedding(vocab_size, dim)
├── layers[0..L]   TransformerBlock
│   ├── attn_norm  RMSNorm
│   ├── attn       Attention  (RoPE + GQA + SDPA)
│   ├── ffn_norm   RMSNorm
│   └── ffn        FeedForward  (SwiGLU: silu(w1·x) ⊙ w3·x → w2)
├── norm           RMSNorm
└── head           nn.Linear(dim, vocab_size, bias=False)
```

Weight initialisation: truncated normal with `std = dim^{-0.5}`.  
Optional weight tying between `embed` and `head`.

### Reference model sizes

| Config | dim | layers | heads | kv-heads | ~params |
|---|---|---|---|---|---|
| Tiny (debug) | 256 | 4 | 4 | 4 | ~15M |
| Small | 768 | 16 | 12 | 4 | ~125M |
| Medium | 1024 | 24 | 16 | 8 | ~360M |
| Large | 2048 | 24 | 16 | 8 | ~1.3B |

> `head_dim = dim / n_heads` must be a power of 2 for efficient SDPA kernels.

---

## Checkpoints

Each checkpoint is a directory:
```
runs/gpt_125M/checkpoints/step_0001000000/
├── model.pt          model state dict
├── optimizer.pt      optimizer state dict
├── train_state.json  step + data-pipeline position
└── config.json       full run config snapshot
```

Resume automatically (picks up the latest checkpoint):
```bash
torchrun --nproc_per_node=4 -m hfGPT.train config=hfGPT/configs/gpt_125M.yaml
```

Resume from a specific checkpoint:
```bash
torchrun --nproc_per_node=4 -m hfGPT.train \
    config=hfGPT/configs/gpt_125M.yaml \
    checkpoint.resume=runs/gpt_125M/checkpoints/step_0000500000
```

---

## Project Structure

```
hfGPT/                   ← repo root
├── pyproject.toml
├── hfGPT/               ← Python package
│   ├── tokenizer.py     tokenizer abstractions (bytes / HF / SP)
│   ├── model.py         GPT model definition
│   ├── data.py          dataset loading and tokenization pipeline
│   ├── train.py         training loop, DDP/FSDP, checkpointing, logging
│   └── configs/
│       ├── gpt_125M.yaml           online streaming config
│       └── gpt_125M_offline.yaml   offline tokenization config
└── scripts/
    ├── pretrain.sh        single-node multi-GPU launch example
    └── tokenize_offline.py  standalone offline tokenization helper
```

---

## License

MIT

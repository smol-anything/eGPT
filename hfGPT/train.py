"""hfGPT pre-training.  Zero dependencies outside this package and PyTorch.

Launch:
    torchrun --nproc_per_node=<N> -m hfGPT.train config=hfGPT/configs/gpt_125M.yaml
    torchrun --nproc_per_node=<N> -m hfGPT.train config=... model.dim=512 training.lr=1e-4
"""

import contextlib
import dataclasses
import json
import logging
import math
import os
import sys
import time
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
from torch.nn.parallel import DistributedDataParallel as DDP

from hfGPT.data import DataConfig, DataLoader, offline_tokenize
from hfGPT.model import GPT, ModelConfig, TransformerBlock
from hfGPT.tokenizer import TokenizerConfig, build_tokenizer

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)


@dataclass
class TrainingConfig:
    steps: int = 100_000
    seed: int = 42
    grad_acc_steps: int = 4
    lr: float = 3e-4
    weight_decay: float = 0.1
    beta1: float = 0.9
    beta2: float = 0.95
    grad_clip: float = 1.0
    warmup_steps: int = 2_000
    lr_min_ratio: float = 0.1      # final lr = lr * lr_min_ratio
    model_dtype: str = "bf16"      # bf16 | fp32
    compile: bool = False


@dataclass
class ParallelismConfig:
    backend: str = "ddp"           # ddp | fsdp


@dataclass
class CheckpointConfig:
    every: int = 1_000
    keep: int = 3
    resume: Optional[str] = None   # explicit path; None = auto-detect latest


@dataclass
class LoggingConfig:
    every: int = 10
    wandb_project: Optional[str] = None
    wandb_entity: Optional[str] = None
    wandb_tags: List[str] = field(default_factory=list)


@dataclass
class RunConfig:
    name: str = "hfgpt"
    dump_dir: str = "runs/hfgpt"
    model: ModelConfig = field(default_factory=ModelConfig)
    data: DataConfig = field(default_factory=DataConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    parallelism: ParallelismConfig = field(default_factory=ParallelismConfig)
    checkpoint: CheckpointConfig = field(default_factory=CheckpointConfig)
    logging: LoggingConfig = field(default_factory=LoggingConfig)


def _parse_value(v: str) -> Any:
    if v.lower() in ("true", "yes"):   return True
    if v.lower() in ("false", "no"):   return False
    if v.lower() in ("null", "none"):  return None
    try:    return int(v)
    except ValueError: pass
    try:    return float(v)
    except ValueError: pass
    return v


def _set_nested(d: dict, keys: List[str], value: Any):
    for k in keys[:-1]:
        d = d.setdefault(k, {})
    d[keys[-1]] = value


def _deep_merge(base: dict, override: dict) -> dict:
    out = dict(base)
    for k, v in override.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _deep_merge(out[k], v)
        else:
            out[k] = v
    return out


def _from_dict(cls, data: dict):
    """Recursively instantiate a dataclass from a nested dict."""
    if not dataclasses.is_dataclass(cls):
        return data
    import typing
    hints  = typing.get_type_hints(cls)
    flds   = {f.name: f for f in dataclasses.fields(cls)}
    kwargs = {}
    for name, fld in flds.items():
        val = data.get(name)
        if val is None:
            kwargs[name] = (
                fld.default if fld.default is not dataclasses.MISSING
                else fld.default_factory()
            )
        elif dataclasses.is_dataclass(hints.get(name)) and isinstance(val, dict):
            kwargs[name] = _from_dict(hints[name], val)
        else:
            kwargs[name] = val
    return cls(**kwargs)


def load_config(argv: List[str]) -> RunConfig:
    import yaml
    config_path: Optional[str] = None
    overrides: dict = {}
    for arg in argv:
        if "=" in arg:
            k, v = arg.split("=", 1)
            if k == "config":
                config_path = v
            else:
                _set_nested(overrides, k.split("."), _parse_value(v))

    cfg_dict: dict = {}
    if config_path:
        with open(config_path) as f:
            cfg_dict = yaml.safe_load(f) or {}

    return _from_dict(RunConfig, _deep_merge(cfg_dict, overrides))


def setup_distributed():
    """Returns (rank, local_rank, world_size).  Falls back to single-GPU when not using torchrun."""
    if "RANK" not in os.environ:
        return 0, 0, 1
    dist.init_process_group(backend="nccl")
    rank       = dist.get_rank()
    local_rank = int(os.environ["LOCAL_RANK"])
    world_size = dist.get_world_size()
    torch.cuda.set_device(local_rank)
    return rank, local_rank, world_size


def is_master(rank: int) -> bool:
    return rank == 0


def barrier():
    if dist.is_initialized():
        dist.barrier()


def get_lr(step: int, cfg: TrainingConfig) -> float:
    if step < cfg.warmup_steps:
        return cfg.lr * max(step, 1) / cfg.warmup_steps
    progress = (step - cfg.warmup_steps) / max(1, cfg.steps - cfg.warmup_steps)
    cosine   = 0.5 * (1.0 + math.cos(math.pi * progress))
    min_lr   = cfg.lr * cfg.lr_min_ratio
    return min_lr + cosine * (cfg.lr - min_lr)


def build_model(cfg: RunConfig, local_rank: int) -> tuple[nn.Module, nn.Module]:
    """Returns (wrapped_model, raw_model).  raw_model is needed for state_dict with DDP."""
    dtype  = torch.bfloat16 if cfg.training.model_dtype == "bf16" else torch.float32
    device = torch.device(f"cuda:{local_rank}")
    raw    = GPT(cfg.model).to(device=device, dtype=dtype)

    if cfg.training.compile:
        raw = torch.compile(raw)

    if cfg.parallelism.backend == "fsdp":
        from torch.distributed.fsdp import (
            FullyShardedDataParallel as FSDP,
            MixedPrecision,
            ShardingStrategy,
        )
        from torch.distributed.fsdp.wrap import transformer_auto_wrap_policy
        import functools

        mp = MixedPrecision(param_dtype=dtype, reduce_dtype=dtype, buffer_dtype=dtype)
        wrap_policy = functools.partial(
            transformer_auto_wrap_policy,
            transformer_layer_cls={TransformerBlock},
        )
        model = FSDP(
            raw,
            auto_wrap_policy=wrap_policy,
            mixed_precision=mp,
            sharding_strategy=ShardingStrategy.FULL_SHARD,
            device_id=local_rank,
        )
    else:
        model = DDP(raw, device_ids=[local_rank]) if dist.is_initialized() else raw

    return model, raw


def build_optimizer(model: nn.Module, cfg: TrainingConfig) -> torch.optim.Optimizer:
    decay    = [p for n, p in model.named_parameters() if p.requires_grad and p.dim() >= 2]
    no_decay = [p for n, p in model.named_parameters() if p.requires_grad and p.dim() < 2]
    return torch.optim.AdamW(
        [
            {"params": decay,    "weight_decay": cfg.weight_decay},
            {"params": no_decay, "weight_decay": 0.0},
        ],
        lr=cfg.lr,
        betas=(cfg.beta1, cfg.beta2),
        fused=True,
    )


def _ckpt_dir(dump_dir: str, step: int) -> Path:
    return Path(dump_dir) / "checkpoints" / f"step_{step:010d}"


def save_checkpoint(
    cfg: RunConfig,
    step: int,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    dataloader: DataLoader,
    rank: int,
    is_fsdp: bool,
):
    out = _ckpt_dir(cfg.dump_dir, step)
    out.mkdir(parents=True, exist_ok=True)

    if is_fsdp:
        from torch.distributed.fsdp import (
            FullStateDictConfig,
            StateDictType,
            FullyShardedDataParallel as FSDP,
        )
        sdcfg = FullStateDictConfig(offload_to_cpu=True, rank0_only=True)
        with FSDP.state_dict_type(model, StateDictType.FULL_STATE_DICT, sdcfg):
            model_sd = model.state_dict()
        optim_sd = FSDP.full_optim_state_dict(model, optimizer, rank0_only=True)
    else:
        raw = model.module if hasattr(model, "module") else model
        model_sd = raw.state_dict()
        optim_sd = optimizer.state_dict()

    if is_master(rank):
        torch.save(model_sd, out / "model.pt")
        torch.save(optim_sd, out / "optimizer.pt")
        (out / "train_state.json").write_text(
            json.dumps({"step": step, "dataloader": dataloader.state_dict()})
        )
        (out / "config.json").write_text(json.dumps(asdict(cfg), indent=2))
        logger.info(f"checkpoint → {out}")

    barrier()

    if is_master(rank):
        ckpt_root = Path(cfg.dump_dir) / "checkpoints"
        saved = sorted(ckpt_root.iterdir(), key=lambda p: p.stat().st_mtime)
        for old in saved[: -cfg.checkpoint.keep]:
            import shutil
            shutil.rmtree(old, ignore_errors=True)


def load_checkpoint(
    ckpt_dir: str,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    dataloader: DataLoader,
    is_fsdp: bool,
    rank: int,
) -> int:
    ckpt = Path(ckpt_dir)
    logger.info(f"resuming from {ckpt}")

    if is_fsdp:
        from torch.distributed.fsdp import (
            FullStateDictConfig,
            StateDictType,
            FullyShardedDataParallel as FSDP,
        )
        with FSDP.state_dict_type(
            model, StateDictType.FULL_STATE_DICT,
            FullStateDictConfig(rank0_only=False),
        ):
            model.load_state_dict(torch.load(ckpt / "model.pt", map_location="cpu"))
        full_osd    = torch.load(ckpt / "optimizer.pt", map_location="cpu")
        sharded_osd = FSDP.scatter_full_optim_state_dict(full_osd, model)
        optimizer.load_state_dict(sharded_osd)
    else:
        raw = model.module if hasattr(model, "module") else model
        raw.load_state_dict(torch.load(ckpt / "model.pt", map_location="cpu"))
        optimizer.load_state_dict(torch.load(ckpt / "optimizer.pt", map_location="cpu"))

    state = json.loads((ckpt / "train_state.json").read_text())
    dataloader.load_state_dict(state["dataloader"])
    return int(state["step"])


def find_latest_checkpoint(dump_dir: str) -> Optional[str]:
    ckpt_root = Path(dump_dir) / "checkpoints"
    if not ckpt_root.exists():
        return None
    saved = sorted(ckpt_root.iterdir(), key=lambda p: p.stat().st_mtime)
    return str(saved[-1]) if saved else None


def train(cfg: RunConfig):
    rank, local_rank, world_size = setup_distributed()
    device  = torch.device(f"cuda:{local_rank}")
    is_fsdp = cfg.parallelism.backend == "fsdp"

    torch.manual_seed(cfg.training.seed + rank)
    torch.cuda.manual_seed(cfg.training.seed + rank)

    if is_master(rank):
        Path(cfg.dump_dir).mkdir(parents=True, exist_ok=True)
        (Path(cfg.dump_dir) / "config.json").write_text(json.dumps(asdict(cfg), indent=2))

    tokenizer = build_tokenizer(cfg.data.tokenizer)
    cfg.model.vocab_size = tokenizer.vocab_size
    cfg.model.max_seq_len = cfg.data.seq_len

    logger.info(
        f"model: {cfg.model.n_layers}L × {cfg.model.dim}d × {cfg.model.n_heads}H  "
        f"(~{GPT(cfg.model).num_params() / 1e6:.1f}M params)  vocab={tokenizer.vocab_size}"
    )

    if cfg.data.offline:
        if is_master(rank):
            offline_tokenize(cfg.data)
        barrier()

    model, raw_model = build_model(cfg, local_rank)
    optimizer  = build_optimizer(model, cfg.training)
    dataloader = DataLoader(cfg.data, rank=rank, world_size=world_size)

    resume_dir = cfg.checkpoint.resume or find_latest_checkpoint(cfg.dump_dir)
    start_step = 0
    if resume_dir and Path(resume_dir).exists():
        start_step = load_checkpoint(resume_dir, model, optimizer, dataloader, is_fsdp, rank)
        logger.info(f"resumed from step {start_step}")

    use_wandb = bool(cfg.logging.wandb_project) and is_master(rank)
    if use_wandb:
        import wandb
        wandb.init(
            project=cfg.logging.wandb_project,
            entity=cfg.logging.wandb_entity,
            name=cfg.name,
            tags=cfg.logging.wandb_tags,
            config=asdict(cfg),
            resume="allow",
        )

    data_iter        = iter(dataloader)
    step             = start_step
    t0               = time.perf_counter()
    tokens_since_log = 0

    logger.info(f"training from step {start_step} to {cfg.training.steps}")
    model.train()

    while step < cfg.training.steps:
        lr = get_lr(step, cfg.training)
        for pg in optimizer.param_groups:
            pg["lr"] = lr

        optimizer.zero_grad(set_to_none=True)
        step_loss = 0.0

        for micro_step in range(cfg.training.grad_acc_steps):
            x, y = next(data_iter)
            x, y = x.to(device), y.to(device)

            # skip gradient sync for all but the last micro-step
            sync_ctx = (
                model.no_sync()
                if micro_step < cfg.training.grad_acc_steps - 1 and dist.is_initialized()
                else contextlib.nullcontext()
            )
            with sync_ctx:
                loss = model(x, y) / cfg.training.grad_acc_steps
                loss.backward()

            step_loss += loss.item()

        tokens_since_log += (
            cfg.data.batch_size * cfg.data.seq_len * cfg.training.grad_acc_steps * world_size
        )

        grad_norm = nn.utils.clip_grad_norm_(model.parameters(), cfg.training.grad_clip)
        optimizer.step()
        step += 1

        if step % cfg.logging.every == 0 and is_master(rank):
            dt    = time.perf_counter() - t0
            tok_s = tokens_since_log / dt
            flops = GPT.flops_per_token(cfg.model) * tok_s
            log = {
                "step": step,
                "loss": round(step_loss, 4),
                "lr": lr,
                "grad_norm": round(float(grad_norm), 4),
                "tok/s": round(tok_s),
                "TFLOPS": round(flops / 1e12, 2),
            }
            logger.info(
                f"step {step:>7d}  loss {log['loss']:>7.4f}  lr {lr:.2e}  "
                f"grad {log['grad_norm']:.2e}  tok/s {tok_s:.2e}  TFLOPS {log['TFLOPS']:.1f}"
            )
            if use_wandb:
                import wandb
                wandb.log(log, step=step)
            tokens_since_log = 0
            t0 = time.perf_counter()

        if step % cfg.checkpoint.every == 0:
            save_checkpoint(cfg, step, model, optimizer, dataloader, rank, is_fsdp)

    save_checkpoint(cfg, step, model, optimizer, dataloader, rank, is_fsdp)
    if use_wandb:
        import wandb
        wandb.finish()


def main():
    cfg = load_config(sys.argv[1:])
    train(cfg)


if __name__ == "__main__":
    main()

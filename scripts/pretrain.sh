#!/usr/bin/env bash
# ─────────────────────────────────────────────────────────────────────────────
# pretrain.sh — example multi-GPU pre-training launch script for hfGPT
#
# Usage:
#   bash scripts/pretrain.sh                          # defaults below
#   N_GPUS=2 CONFIG=hfGPT/configs/gpt_125M.yaml bash scripts/pretrain.sh
#   N_GPUS=8 BACKEND=fsdp bash scripts/pretrain.sh
# ─────────────────────────────────────────────────────────────────────────────
set -euo pipefail

# ── Defaults (override via environment variables) ─────────────────────────────
N_GPUS=${N_GPUS:-4}
CONFIG=${CONFIG:-hfGPT/configs/gpt_125M.yaml}
NAME=${NAME:-gpt_125M}
DUMP_DIR=${DUMP_DIR:-runs/${NAME}}
BACKEND=${BACKEND:-ddp}          # ddp | fsdp

# Per-GPU micro-batch size. Effective batch = BATCH_SIZE * GRAD_ACC * N_GPUS
BATCH_SIZE=${BATCH_SIZE:-4}
GRAD_ACC=${GRAD_ACC:-4}

LR=${LR:-3e-4}
STEPS=${STEPS:-100000}
WARMUP=${WARMUP:-2000}
COMPILE=${COMPILE:-false}
MODEL_DTYPE=${MODEL_DTYPE:-bf16}

WANDB_PROJECT=${WANDB_PROJECT:-}   # leave empty to disable W&B

# ── Derived values ────────────────────────────────────────────────────────────
EFFECTIVE_BATCH=$(( BATCH_SIZE * GRAD_ACC * N_GPUS ))
echo "=========================================================="
echo "  hfGPT pre-training"
echo "=========================================================="
echo "  Config      : ${CONFIG}"
echo "  Name        : ${NAME}"
echo "  Dump dir    : ${DUMP_DIR}"
echo "  GPUs        : ${N_GPUS}"
echo "  Backend     : ${BACKEND}"
echo "  Batch/GPU   : ${BATCH_SIZE}"
echo "  Grad acc    : ${GRAD_ACC}"
echo "  Eff. batch  : ${EFFECTIVE_BATCH} tokens per step (× seq_len)"
echo "  LR          : ${LR}"
echo "  Steps       : ${STEPS}"
echo "  Warmup      : ${WARMUP}"
echo "  Compile     : ${COMPILE}"
echo "  dtype       : ${MODEL_DTYPE}"
echo "  W&B project : ${WANDB_PROJECT:-disabled}"
echo "=========================================================="

# ── Build override args ───────────────────────────────────────────────────────
OVERRIDES=(
    "name=${NAME}"
    "dump_dir=${DUMP_DIR}"
    "training.batch_size=${BATCH_SIZE}"
    "training.grad_acc_steps=${GRAD_ACC}"
    "training.lr=${LR}"
    "training.steps=${STEPS}"
    "training.warmup_steps=${WARMUP}"
    "training.compile=${COMPILE}"
    "training.model_dtype=${MODEL_DTYPE}"
    "parallelism.backend=${BACKEND}"
)

if [[ -n "${WANDB_PROJECT}" ]]; then
    OVERRIDES+=("logging.wandb_project=${WANDB_PROJECT}")
fi

# ── Launch ────────────────────────────────────────────────────────────────────
torchrun \
    --standalone \
    --nproc_per_node="${N_GPUS}" \
    -m hfGPT.train \
    "config=${CONFIG}" \
    "${OVERRIDES[@]}"

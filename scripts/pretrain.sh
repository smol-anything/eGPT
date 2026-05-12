#!/usr/bin/env bash
# pretrain.sh — single-node multi-GPU training launch
#
# Usage:
#   bash scripts/pretrain.sh
#   N_GPUS=8 BACKEND=fsdp bash scripts/pretrain.sh
#   CONFIG=hfGPT/configs/gpt_125M.yaml N_GPUS=2 bash scripts/pretrain.sh
set -euo pipefail

N_GPUS=${N_GPUS:-4}
CONFIG=${CONFIG:-hfGPT/configs/gpt_125M.yaml}
NAME=${NAME:-gpt_125M}
DUMP_DIR=${DUMP_DIR:-runs/${NAME}}
BACKEND=${BACKEND:-ddp}

BATCH_SIZE=${BATCH_SIZE:-4}
GRAD_ACC=${GRAD_ACC:-4}
LR=${LR:-3e-4}
STEPS=${STEPS:-100000}
WARMUP=${WARMUP:-2000}
COMPILE=${COMPILE:-false}
MODEL_DTYPE=${MODEL_DTYPE:-bf16}
WANDB_PROJECT=${WANDB_PROJECT:-}

EFFECTIVE_BATCH=$(( BATCH_SIZE * GRAD_ACC * N_GPUS ))
echo "hfGPT  config=${CONFIG}  gpus=${N_GPUS}  backend=${BACKEND}  eff_batch=${EFFECTIVE_BATCH}"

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
[[ -n "${WANDB_PROJECT}" ]] && OVERRIDES+=("logging.wandb_project=${WANDB_PROJECT}")

torchrun \
    --standalone \
    --nproc_per_node="${N_GPUS}" \
    -m hfGPT.train \
    "config=${CONFIG}" \
    "${OVERRIDES[@]}"

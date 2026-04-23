#!/usr/bin/env bash
# Multi-GPU MolForge training launcher (torchrun-based).
#
# Usage:
#   ./launchers/run_ddp.sh <NGPUS> <TAG> <TRAIN_DATA> [CKPT_DIR] [BATCH_SIZE] [MAX_STEPS]
#
# Example (4 GPUs):
#   ./launchers/run_ddp.sh 4 10M_exclude_exact \
#       /nfs/ccoleylab001/liuhx25/MolForge/data/ds_10M_exclude_exact.morgan4096.smiles.train
#
# The backend is NCCL (the pre-refactor train.py incorrectly used gloo).
# batch_size is *global*; it is divided evenly across DDP ranks.

set -euo pipefail

NGPUS=${1:?usage: run_ddp.sh NGPUS TAG TRAIN_DATA [CKPT_DIR] [BATCH_SIZE] [MAX_STEPS]}
TAG=${2:?missing TAG}
TRAIN=${3:?missing train_data}
CKPT_DIR=${4:-./saved_models}
BATCH=${5:-512}
STEPS=${6:-300000}

VAL=${VAL:-/nfs/ccoleylab001/liuhx25/MolForge/data/massspecgym_val_unique_smiles.morgan4096.smiles.val}

export OMP_NUM_THREADS=${OMP_NUM_THREADS:-4}
export NCCL_ASYNC_ERROR_HANDLING=${NCCL_ASYNC_ERROR_HANDLING:-1}
# Silence NCCL warnings about missing CUDA-aware ncclIB on hosts w/o IB:
export NCCL_IB_DISABLE=${NCCL_IB_DISABLE:-0}
# Auto-pick a free master port to avoid collisions across concurrent jobs:
MASTER_PORT=${MASTER_PORT:-$(python -c 'import socket,contextlib
with contextlib.closing(socket.socket()) as s:
    s.bind(("",0))
    print(s.getsockname()[1])')}

torchrun \
    --standalone \
    --nproc_per_node "$NGPUS" \
    --rdzv_backend c10d \
    --master_port "$MASTER_PORT" \
    -m molforge.cli.main train \
    --fp morgan4096 --model_type smiles \
    --train_data "$TRAIN" \
    --valid_data "$VAL" \
    --batch_size "$BATCH" \
    --max_steps "$STEPS" \
    --validate_every_steps 50000 \
    --save_every_steps 50000 \
    --keep_last_n 3 \
    --checkpoint_tag "$TAG" \
    --ckpt_dir "$CKPT_DIR"

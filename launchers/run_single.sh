#!/usr/bin/env bash
# Single-GPU MolForge training launcher.
#
# Usage:
#   ./launchers/run_single.sh \
#       <TAG> <TRAIN_DATA> [CKPT_DIR=./saved_models] [BATCH_SIZE=128] [MAX_STEPS=500000]
#
# Example:
#   ./launchers/run_single.sh 3M_include_all \
#       /nfs/ccoleylab001/liuhx25/MolForge/data/3M_include_all.morgan4096.smiles.train
#
# Run this on a compute node (conda activate genms), NOT the login node.

set -euo pipefail

TAG=${1:?usage: run_single.sh TAG TRAIN_DATA [CKPT_DIR] [BATCH_SIZE] [MAX_STEPS]}
TRAIN=${2:?missing train_data path}
CKPT_DIR=${3:-./saved_models}
BATCH=${4:-128}
STEPS=${5:-500000}

VAL_DEFAULT=/nfs/ccoleylab001/liuhx25/MolForge/data/massspecgym_val_unique_smiles.morgan4096.smiles.val
VAL=${VAL:-$VAL_DEFAULT}

export OMP_NUM_THREADS=${OMP_NUM_THREADS:-4}

molforge train \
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

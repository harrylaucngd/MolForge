#!/usr/bin/env bash
# Multi-shard MolForge training launcher.
#
# Replaces the old `run_10M.sh` "7 concurrent single-GPU runs" approach with
# an explicit CUDA_VISIBLE_DEVICES-sharded launcher:
#
#   - Reads a text file of `<TAG>\t<TRAIN_DATA>` pairs.
#   - Assigns one GPU per pair (or groups of GPUs via NGPUS_PER_JOB).
#   - Uses `torchrun --rdzv_backend c10d` so each job gets its own port.
#   - Logs each job to `logs/array_<TAG>_<hostname>.log`.
#
# Typical usage:
#   ./launchers/run_array.sh jobs.tsv ./saved_models 1
#
# where jobs.tsv is:
#   3M_exclude_exact<TAB>/nfs/.../3M_exclude_exact.morgan4096.smiles.train
#   3M_exclude_tani040<TAB>/nfs/.../3M_exclude_tani040.morgan4096.smiles.train
#   ...
#
# Run this on a compute node with several GPUs. For very large shards,
# NGPUS_PER_JOB > 1 uses DDP within a single job.

set -euo pipefail

JOBS_FILE=${1:?usage: run_array.sh JOBS_FILE [CKPT_DIR=./saved_models] [NGPUS_PER_JOB=1] [BATCH_SIZE=128]}
CKPT_DIR=${2:-./saved_models}
NGPUS_PER_JOB=${3:-1}
BATCH=${4:-128}

[[ -f "$JOBS_FILE" ]] || { echo "jobs file not found: $JOBS_FILE" >&2; exit 1; }

mkdir -p logs

# Detect visible GPUs.
if [[ -n "${CUDA_VISIBLE_DEVICES:-}" ]]; then
    ALL_GPUS=(${CUDA_VISIBLE_DEVICES//,/ })
else
    MAPFILE=$(nvidia-smi -L | awk '{print NR-1}')
    ALL_GPUS=($MAPFILE)
fi
NGPUS=${#ALL_GPUS[@]}
if (( NGPUS == 0 )); then
    echo "no GPUs visible" >&2; exit 1
fi

echo "[array] visible GPUs: ${ALL_GPUS[*]}  NGPUS_PER_JOB=$NGPUS_PER_JOB  BATCH=$BATCH  CKPT_DIR=$CKPT_DIR"

VAL=${VAL:-/nfs/ccoleylab001/liuhx25/MolForge/data/massspecgym_val_unique_smiles.morgan4096.smiles.val}
HOST=$(hostname -s)

i=0
pids=()
while IFS=$'\t' read -r TAG TRAIN; do
    [[ -z "$TAG" || "$TAG" = \#* ]] && continue
    start=$((i * NGPUS_PER_JOB))
    end=$((start + NGPUS_PER_JOB - 1))
    if (( end >= NGPUS )); then
        echo "[array] waiting for pool before scheduling $TAG"
        wait "${pids[0]}"
        pids=("${pids[@]:1}")
        # start / end now reference a fresh batch; recompute from remaining.
    fi
    gpu_list=$(IFS=,; echo "${ALL_GPUS[*]:start:NGPUS_PER_JOB}")
    PORT=$((29500 + start))
    LOG="logs/array_${TAG}_${HOST}_gpu${gpu_list//,/_}.log"
    echo "[array] launching TAG=$TAG GPUS=$gpu_list -> $LOG"
    (
        export CUDA_VISIBLE_DEVICES="$gpu_list"
        export OMP_NUM_THREADS=4
        if (( NGPUS_PER_JOB == 1 )); then
            molforge train --fp morgan4096 --model_type smiles \
                --train_data "$TRAIN" --valid_data "$VAL" \
                --batch_size "$BATCH" \
                --checkpoint_tag "$TAG" --ckpt_dir "$CKPT_DIR" \
                --validate_every_steps 50000 --save_every_steps 50000 --keep_last_n 3 \
                > "$LOG" 2>&1
        else
            torchrun --standalone --nproc_per_node "$NGPUS_PER_JOB" \
                --rdzv_backend c10d --master_port "$PORT" \
                -m molforge.cli.main train \
                --fp morgan4096 --model_type smiles \
                --train_data "$TRAIN" --valid_data "$VAL" \
                --batch_size "$BATCH" \
                --checkpoint_tag "$TAG" --ckpt_dir "$CKPT_DIR" \
                --validate_every_steps 50000 --save_every_steps 50000 --keep_last_n 3 \
                > "$LOG" 2>&1
        fi
    ) &
    pids+=("$!")
    i=$((i + 1))
done < "$JOBS_FILE"

echo "[array] waiting for ${#pids[@]} jobs"
for pid in "${pids[@]}"; do wait "$pid"; done
echo "[array] all jobs complete"

#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export PYTHONPATH="$PWD/..${PYTHONPATH:+:$PYTHONPATH}"
DATASET_DIR=$(cd "${DATASET_DIR:-$PWD/../dataset}" && pwd -P)
export DATASET_DIR
# The reference single-node launch uses ring collectives. Site settings take precedence.
export NCCL_ALGO="${NCCL_ALGO:-Ring}" NCCL_SHM_DISABLE="${NCCL_SHM_DISABLE:-1}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-2}"
gpus="${GPUS:-8}"
args=("batch_size=${BATCH_SIZE:-24}" "gradient_accumulation_steps=${GRADIENT_ACCUMULATION_STEPS:-1}"
      "data.ego_fraction=${EGO_FRACTION:-1}" "data.scale_unit=${SCALE_UNIT:-duration}" "$@")
python -m kpvla.train --prepare-stats "${args[@]}"
if [[ "$gpus" == 1 ]]; then
    exec python -m kpvla.train "${args[@]}"
fi
exec accelerate launch --config_file accelerate.yaml --num_processes "$gpus" -m kpvla.train "${args[@]}"

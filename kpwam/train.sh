#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export PYTHONPATH="$PWD/src:$PWD/..${PYTHONPATH:+:$PYTHONPATH}"
DATASET_DIR=$(cd "${DATASET_DIR:-$PWD/../dataset}" && pwd -P)
export DATASET_DIR
# The reference single-node launch uses ring collectives. Site settings take precedence.
export NCCL_ALGO="${NCCL_ALGO:-Ring}" NCCL_SHM_DISABLE="${NCCL_SHM_DISABLE:-1}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-2}"
backbone="${BACKBONE:-wan21}"
case "$backbone" in
    wan21)
        init=ActionDiT_linear_interp_Wan21_alphascale_512hdim.pt
        # Large ZeRO model broadcasts must finish before optimizer buffers are repartitioned.
        export TORCH_NCCL_BLOCKING_WAIT="${TORCH_NCCL_BLOCKING_WAIT:-1}"
        export NCCL_NET="${NCCL_NET:-Socket}"
        if [[ "$NCCL_NET" == Socket ]]; then
            export NCCL_IB_DISABLE="${NCCL_IB_DISABLE:-1}"
        fi
        ;;
    wan22)
        init=ActionDiT_linear_interp_Wan22_alphascale_1024hdim.pt
        export DIFFSYNTH_MODEL_BASE_PATH="${DIFFSYNTH_MODEL_BASE_PATH:-$PWD/../weights}"
        ;;
    *) echo "BACKBONE must be wan21 or wan22" >&2; exit 2 ;;
esac
export ACTION_INIT="${ACTION_INIT:-$PWD/../weights/$init}"
mkdir -p "$(dirname "$ACTION_INIT")"
(
    flock 9
    if [[ ! -f "$ACTION_INIT" ]]; then
        tmp=$(mktemp "${ACTION_INIT}.XXXXXXXX")
        trap 'rm -f "$tmp"' EXIT
        python scripts/preprocess_action_dit_backbone.py --model-config "configs/model/$backbone.yaml" \
            --output "$tmp" --device cpu --dtype bfloat16
        mv "$tmp" "$ACTION_INIT"
    fi
) 9>"${ACTION_INIT}.lock"
# Use one timestamp across all ranks, including slow weight loads and preprocessing.
run_dir="${OUTPUT_DIR:-$PWD/../runs/kpwam/$(date -u +%Y%m%dT%H%M%S)-$$}"
args=("model=$backbone" "batch_size=${BATCH_SIZE:-3}"
      "gradient_accumulation_steps=${GRADIENT_ACCUMULATION_STEPS:-8}" "output_dir=$run_dir"
      "data.ego_fraction=${EGO_FRACTION:-1}" "data.scale_unit=${SCALE_UNIT:-episodes}" "$@")
python scripts/precompute_text_embeds.py "${args[@]}" ++overwrite=false
python scripts/prepare_stats.py "${args[@]}"
exec python scripts/launch.py --gpus "${GPUS:-8}" --zero-stage "${ZERO_STAGE:-1}" "${args[@]}"

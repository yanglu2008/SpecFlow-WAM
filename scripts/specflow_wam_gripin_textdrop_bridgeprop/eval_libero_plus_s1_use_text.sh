#!/usr/bin/env bash
set -euo pipefail

# Evaluate SpecFlow-WAM (GripIn + Asymmetric TextDrop + BridgeProprio, Wan2.2) on LIBERO-Plus (10,030 tasks)
# with Stage-1 ActionDiT text ENABLED at inference (`s1_action_use_text_at_infer=true`), while Bridge & Stage 2 remain text-free.
# Usage:
#   bash eval_libero_plus_s1_use_text.sh [RUN_DIR] [CKPT_NAME=step_020000.pt] [extra hydra overrides...]
# Example:
#   bash eval_libero_plus_s1_use_text.sh
#   bash eval_libero_plus_s1_use_text.sh ./runs/.../2026-12-11_10-12-44 step_020000.pt MULTIRUN.inference_batch_size=4 MULTIRUN.env_num_per_worker=8

cd /home/ylu/world-model/SpecFlow-WAM/EasyWAM
mkdir -p logs

DEFAULT_RUN_DIR="./runs/libero_specflow_wam_gripin_textdrop_bridgeprop_mot_joint_wan22/2026-12-11_10-12-44"
RUN_DIR="${1:-${DEFAULT_RUN_DIR}}"
RUN_DIR="${RUN_DIR%/}"
if [[ $# -ge 1 ]]; then
  shift
fi
CKPT_NAME="${1:-step_020000.pt}"
if [[ $# -ge 1 ]]; then
  shift
fi

CKPT_PATH="${RUN_DIR}/checkpoints/weights/${CKPT_NAME}"
STATS_PATH="${RUN_DIR}/dataset_stats.json"
if [[ ! -f "${CKPT_PATH}" ]]; then
  echo "ERROR: checkpoint not found: ${CKPT_PATH}" >&2
  exit 1
fi
if [[ ! -f "${STATS_PATH}" ]]; then
  echo "ERROR: dataset_stats.json not found: ${STATS_PATH}" >&2
  exit 1
fi

# Isolated LIBERO-Plus environment & config (does NOT touch standard LIBERO or ~/.libero)
PYTHON_BIN="/home/ylu/miniconda3/envs/easywam_libero_plus/bin/python"
export LIBERO_CONFIG_PATH="/home/ylu/world-model/SpecFlow-WAM/libero_plus_config"
export MAGICK_HOME="/home/ylu/miniconda3/envs/easywam_libero_plus"
export PYTHONUNBUFFERED=1
# Prevent CPU thread oversubscription across 8 GPUs x OSMesa envs on 56 CPU cores
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export LP_NUM_THREADS=1

STEP_TAG="${CKPT_NAME%.pt}"
TIMESTAMP="$(date +%Y%m%d_%H%M%S)"
OUT_DIR="./evaluate_results/libero_plus/libero_specflow_wam_gripin_textdrop_bridgeprop_mot_joint_wan22_s1text/${TIMESTAMP}"
LOG_FILE="logs/eval_libero_plus_specflow_gripin_textdrop_bridgeprop_wan22_s1text_${STEP_TAG}.log"

nohup "${PYTHON_BIN}" experiments/libero_plus/run_libero_plus_manager.py \
  task=libero_specflow_wam_gripin_textdrop_bridgeprop_mot_joint_wan22 \
  model.specflow.s1_action_use_text_at_infer=true \
  model.specflow.s2_use_text_at_infer=false \
  "ckpt=${CKPT_PATH}" \
  "EVALUATION.dataset_stats_path=${STATS_PATH}" \
  "EVALUATION.output_dir=${OUT_DIR}" \
  EVALUATION.video_mode=none \
  MULTIRUN.num_gpus=8 \
  'MULTIRUN.gpu_ids=[0,1,2,3,4,5,6,7]' \
  MULTIRUN.workers_per_gpu=1 \
  MULTIRUN.env_num_per_worker=16 \
  MULTIRUN.inference_batch_size=8 \
  MULTIRUN.inference_batch_wait_ms=25 \
  MULTIRUN.prompt_cache_size=64 \
  "$@" \
  > "${LOG_FILE}" 2>&1 &

echo "Started LIBERO-Plus (s1_use_text=true) eval (PID=$!), out: ${OUT_DIR}, log: /home/ylu/world-model/SpecFlow-WAM/EasyWAM/${LOG_FILE}"
echo "Watch progress: tail -f /home/ylu/world-model/SpecFlow-WAM/EasyWAM/${LOG_FILE}"

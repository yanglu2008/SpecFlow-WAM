#!/usr/bin/env bash
set -euo pipefail

# Evaluate SpecFlow-WAM 3-Expert (6D DCT + Strong M3b + clip3, Wan2.2) on LIBERO-Plus (10,030 tasks).
# Usage:
#   bash eval_libero_plus.sh [RUN_DIR] [CKPT_NAME=step_020000.pt] [extra hydra overrides...]

cd /home/ylu/world-model/SpecFlow-WAM/EasyWAM
mkdir -p logs

RUN_ROOT="./runs/libero_specflow_wam_3expert_6d_strongm3b_clip3_mot_joint_wan22"
if [[ $# -ge 1 ]]; then
  RUN_DIR="${1%/}"
  shift
else
  RUN_DIR="$(ls -1dt "${RUN_ROOT}"/* 2>/dev/null | head -n 1 || true)"
  if [[ -z "${RUN_DIR}" ]]; then
    echo "ERROR: no run directory found under ${RUN_ROOT}; pass RUN_DIR explicitly." >&2
    exit 1
  fi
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

PYTHON_BIN="/home/ylu/miniconda3/envs/easywam_libero_plus/bin/python"
export LIBERO_CONFIG_PATH="/home/ylu/world-model/SpecFlow-WAM/libero_plus_config"
export MAGICK_HOME="/home/ylu/miniconda3/envs/easywam_libero_plus"
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export LP_NUM_THREADS=1

STEP_TAG="${CKPT_NAME%.pt}"
LOG_FILE="logs/eval_libero_plus_specflow_3expert_6d_strongm3b_clip3_wan22_${STEP_TAG}.log"

nohup "${PYTHON_BIN}" experiments/libero_plus/run_libero_plus_manager.py \
  task=libero_specflow_wam_3expert_6d_strongm3b_clip3_mot_joint_wan22 \
  "ckpt=${CKPT_PATH}" \
  "EVALUATION.dataset_stats_path=${STATS_PATH}" \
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

echo "Started LIBERO-Plus eval (PID=$!), run_dir=${RUN_DIR}, log: /home/ylu/world-model/SpecFlow-WAM/EasyWAM/${LOG_FILE}"
echo "Watch progress: tail -f /home/ylu/world-model/SpecFlow-WAM/EasyWAM/${LOG_FILE}"

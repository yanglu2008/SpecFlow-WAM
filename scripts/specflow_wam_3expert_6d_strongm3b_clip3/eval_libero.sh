#!/usr/bin/env bash
set -euo pipefail

# Evaluate SpecFlow-WAM 3-Expert (6D DCT + Strong M3b + clip3, Wan2.2) on standard LIBERO (4 suites).
# Usage:
#   bash eval_libero.sh [RUN_DIR] [CKPT_NAME=step_020000.pt] [extra hydra overrides...]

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

PYTHON_BIN="/home/ylu/miniconda3/envs/easywam/bin/python"
STEP_TAG="${CKPT_NAME%.pt}"
LOG_FILE="logs/eval_libero_specflow_3expert_6d_strongm3b_clip3_wan22_${STEP_TAG}.log"

nohup env PYTHONUNBUFFERED=1 "${PYTHON_BIN}" experiments/libero/run_libero_manager.py \
  task=libero_specflow_wam_3expert_6d_strongm3b_clip3_mot_joint_wan22 \
  "ckpt=${CKPT_PATH}" \
  "EVALUATION.dataset_stats_path=${STATS_PATH}" \
  EVALUATION.video_mode=failures \
  MULTIRUN.num_gpus=8 \
  'MULTIRUN.gpu_ids=[0,1,2,3,4,5,6,7]' \
  MULTIRUN.workers_per_gpu=1 \
  MULTIRUN.env_num_per_worker=5 \
  MULTIRUN.inference_batch_size=5 \
  MULTIRUN.inference_batch_wait_ms=10 \
  "$@" \
  > "${LOG_FILE}" 2>&1 &

echo "Started LIBERO eval (PID=$!), run_dir=${RUN_DIR}, log: /home/ylu/world-model/SpecFlow-WAM/EasyWAM/${LOG_FILE}"
echo "Watch progress: tail -f /home/ylu/world-model/SpecFlow-WAM/EasyWAM/${LOG_FILE}"

#!/usr/bin/env bash
set -euo pipefail

# Evaluate SpecFlow-WAM (GripIn + Asymmetric TextDrop + BridgeProprio, Wan2.2) on standard LIBERO (4 suites)
# with Stage-1 ActionDiT text ENABLED at inference (`s1_action_use_text_at_infer=true`), while Bridge & Stage 2 remain text-free.
# Usage:
#   bash eval_libero_s1_use_text.sh [RUN_DIR] [CKPT_NAME=step_020000.pt] [extra hydra overrides...]
# Example:
#   bash eval_libero_s1_use_text.sh
#   bash eval_libero_s1_use_text.sh ./runs/.../2026-12-11_10-12-44 step_020000.pt MULTIRUN.inference_batch_size=4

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

PYTHON_BIN="/home/ylu/miniconda3/envs/easywam/bin/python"
STEP_TAG="${CKPT_NAME%.pt}"
TIMESTAMP="$(date +%Y%m%d_%H%M%S)"
OUT_DIR="./evaluate_results/libero/libero_specflow_wam_gripin_textdrop_bridgeprop_mot_joint_wan22_s1text/${TIMESTAMP}"
LOG_FILE="logs/eval_libero_specflow_gripin_textdrop_bridgeprop_wan22_s1text_${STEP_TAG}.log"

nohup env PYTHONUNBUFFERED=1 "${PYTHON_BIN}" experiments/libero/run_libero_manager.py \
  task=libero_specflow_wam_gripin_textdrop_bridgeprop_mot_joint_wan22 \
  model.specflow.s1_action_use_text_at_infer=true \
  model.specflow.s2_use_text_at_infer=false \
  "ckpt=${CKPT_PATH}" \
  "EVALUATION.dataset_stats_path=${STATS_PATH}" \
  "EVALUATION.output_dir=${OUT_DIR}" \
  EVALUATION.video_mode=failures \
  MULTIRUN.num_gpus=8 \
  'MULTIRUN.gpu_ids=[0,1,2,3,4,5,6,7]' \
  MULTIRUN.workers_per_gpu=1 \
  MULTIRUN.env_num_per_worker=5 \
  MULTIRUN.inference_batch_size=5 \
  MULTIRUN.inference_batch_wait_ms=10 \
  "$@" \
  > "${LOG_FILE}" 2>&1 &

echo "Started LIBERO (s1_use_text=true) eval (PID=$!), out: ${OUT_DIR}, log: /home/ylu/world-model/SpecFlow-WAM/EasyWAM/${LOG_FILE}"
echo "Watch progress: tail -f /home/ylu/world-model/SpecFlow-WAM/EasyWAM/${LOG_FILE}"

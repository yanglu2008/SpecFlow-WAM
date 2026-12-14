#!/usr/bin/env bash
set -euo pipefail

# conda activate easywam
cd /home/ylu/world-model/SpecFlow-WAM/EasyWAM
mkdir -p logs

PYTHON_BIN="/home/ylu/miniconda3/envs/easywam/bin/python"

# --- Training commands (reference) ---
# NPROC_PER_NODE=8 bash scripts/train_zero2.sh task=libero_specflow_wam_mot_joint_wan22 model.backbone.use_gradient_checkpointing=true wandb.enabled=true wandb.mode=offline wandb.project=specflow-wam wandb.name=wan22_M3b > logs/libero_specflow_wam_mot_joint_wan22.log 2>&1
# NPROC_PER_NODE=8 bash scripts/train_zero2.sh task=libero_specflow_wam_mot_joint_cosmos25 model.backbone.use_gradient_checkpointing=true wandb.enabled=true wandb.mode=offline wandb.project=specflow-wam wandb.name=cosmos25_M3b > logs/libero_specflow_wam_mot_joint_cosmos25.log 2>&1

# --- LIBERO full 4-suite evaluation (step_020000) ---
LOG_FILE="logs/eval_libero_specflow_wan22_step20000.log"

nohup env PYTHONUNBUFFERED=1 "${PYTHON_BIN}" experiments/libero/run_libero_manager.py \
  task=libero_specflow_wam_mot_joint_wan22 \
  ckpt=./runs/libero_specflow_wam_mot_joint_wan22/2026-12-08_18-18-06/checkpoints/weights/step_020000.pt \
  EVALUATION.dataset_stats_path=./runs/libero_specflow_wam_mot_joint_wan22/2026-12-08_18-18-06/dataset_stats.json \
  EVALUATION.video_mode=failures \
  MULTIRUN.num_gpus=8 \
  'MULTIRUN.gpu_ids=[0,1,2,3,4,5,6,7]' \
  MULTIRUN.workers_per_gpu=1 \
  MULTIRUN.env_num_per_worker=5 \
  MULTIRUN.inference_batch_size=5 \
  MULTIRUN.inference_batch_wait_ms=10 \
  > "${LOG_FILE}" 2>&1 &

echo "Started LIBERO eval (PID=$!), log: /home/ylu/world-model/SpecFlow-WAM/EasyWAM/${LOG_FILE}"
echo "Watch progress: tail -f /home/ylu/world-model/SpecFlow-WAM/EasyWAM/${LOG_FILE}"

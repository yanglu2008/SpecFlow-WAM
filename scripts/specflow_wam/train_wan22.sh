#!/usr/bin/env bash
set -euo pipefail

export PATH="/home/ylu/miniconda3/envs/easywam/bin:${PATH}"

cd /home/ylu/world-model/SpecFlow-WAM/EasyWAM
mkdir -p logs

LOG_FILE="logs/train_libero_specflow_wam_mot_joint_wan22.log"

nohup env NPROC_PER_NODE=8 bash scripts/train_zero2.sh \
  task=libero_specflow_wam_mot_joint_wan22 \
  model.backbone.use_gradient_checkpointing=true \
  wandb.enabled=true \
  wandb.mode=offline \
  wandb.project=specflow-wam \
  wandb.name=wan22_M3b \
  > "${LOG_FILE}" 2>&1 &

echo "Started training (PID=$!), log: /home/ylu/world-model/SpecFlow-WAM/EasyWAM/${LOG_FILE}"

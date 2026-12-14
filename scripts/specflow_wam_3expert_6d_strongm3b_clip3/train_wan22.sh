#!/usr/bin/env bash
set -euo pipefail

# Train SpecFlow-WAM 3-Expert (6D DCT + Strong M3b + max_grad_norm=3.0 + lambda_coarse=2.0, Wan2.2) on LIBERO.
# Usage:
#   bash /home/ylu/world-model/SpecFlow-WAM/scripts/specflow_wam_3expert_6d_strongm3b_clip3/train_wan22.sh [extra hydra overrides...]

export PATH="/home/ylu/miniconda3/envs/easywam/bin:${PATH}"

cd /home/ylu/world-model/SpecFlow-WAM/EasyWAM
mkdir -p logs

LOG_FILE="logs/train_libero_specflow_wam_3expert_6d_strongm3b_clip3_wan22.log"

nohup env NPROC_PER_NODE="${NPROC_PER_NODE:-8}" bash scripts/train_zero2_clip3.sh \
  task=libero_specflow_wam_3expert_6d_strongm3b_clip3_mot_joint_wan22 \
  model.backbone.use_gradient_checkpointing=true \
  wandb.enabled=true \
  wandb.mode=offline \
  wandb.project=specflow-wam \
  wandb.name=wan22_3expert_6d_strongm3b_clip3 \
  "$@" \
  > "${LOG_FILE}" 2>&1 &

echo "Started training (PID=$!), log: /home/ylu/world-model/SpecFlow-WAM/EasyWAM/${LOG_FILE}"
echo "Watch progress: tail -f /home/ylu/world-model/SpecFlow-WAM/EasyWAM/${LOG_FILE}"

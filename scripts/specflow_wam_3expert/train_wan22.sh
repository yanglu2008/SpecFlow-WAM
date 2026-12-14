#!/usr/bin/env bash
set -euo pipefail

# Train SpecFlow-WAM 3-Expert MoT-Joint (Wan2.2-TI2V-5B, Video + Coarse + Fine) on LIBERO.
# Usage:
#   bash /home/ylu/world-model/SpecFlow-WAM/scripts/specflow_wam_3expert/train_wan22.sh [extra hydra overrides...]
# Example (online wandb):
#   bash /home/ylu/world-model/SpecFlow-WAM/scripts/specflow_wam_3expert/train_wan22.sh wandb.mode=online

export PATH="/home/ylu/miniconda3/envs/easywam/bin:${PATH}"

cd /home/ylu/world-model/SpecFlow-WAM/EasyWAM
mkdir -p logs

LOG_FILE="logs/train_libero_specflow_wam_3expert_wan22.log"

nohup env NPROC_PER_NODE="${NPROC_PER_NODE:-8}" bash scripts/train_zero2.sh \
  task=libero_specflow_wam_3expert_mot_joint_wan22 \
  model.backbone.use_gradient_checkpointing=true \
  wandb.enabled=true \
  wandb.mode=offline \
  wandb.project=specflow-wam \
  wandb.name=wan22_3expert_ctx_7d \
  "$@" \
  > "${LOG_FILE}" 2>&1 &

echo "Started training (PID=$!), log: /home/ylu/world-model/SpecFlow-WAM/EasyWAM/${LOG_FILE}"
echo "Watch progress: tail -f /home/ylu/world-model/SpecFlow-WAM/EasyWAM/${LOG_FILE}"

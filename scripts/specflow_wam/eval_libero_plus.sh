#!/usr/bin/env bash
set -euo pipefail

cd /home/ylu/world-model/SpecFlow-WAM/EasyWAM
mkdir -p logs

# Isolated LIBERO-Plus environment & config (does NOT touch standard LIBERO or ~/.libero)
PYTHON_BIN="/home/ylu/miniconda3/envs/easywam_libero_plus/bin/python"
export LIBERO_CONFIG_PATH="/home/ylu/world-model/SpecFlow-WAM/libero_plus_config"
export MAGICK_HOME="/home/ylu/miniconda3/envs/easywam_libero_plus"
export PYTHONUNBUFFERED=1
# Prevent CPU thread oversubscription across 8 GPUs x 16 OSMesa envs on 56 CPU cores
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export LP_NUM_THREADS=1

# --- LIBERO-Plus full 4-suite robustness evaluation (10,030 tasks, step_020000) ---
# Optimal config for this 8xA800 + 56-CPU machine (GPUs 6 & 7 currently have ~52 GB free):
#   - 8 GPUs x 1 worker/GPU (~30-35 GB VRAM/GPU, OOM-safe on all 8 GPUs)
#   - 16 envs/worker vs batch_size=8 (2:1 pipeline: ~8 in GPU, ~8 simulating on ~7 CPU cores/GPU)
#   - wait_ms=25 (<1% of ~3.5s forward pass) to pack full batches instead of premature B=1
#   - prompt_cache_size=64 to avoid T5 re-encoding across 16 concurrent envs + language perturbations
# Tip: To resume an interrupted run, add:
#   EVALUATION.output_dir=./evaluate_results/libero_plus/libero_specflow_wam_mot_joint_wan22/<timestamp>

LOG_FILE="logs/eval_libero_plus_specflow_wan22_step20000.log"

nohup "${PYTHON_BIN}" experiments/libero_plus/run_libero_plus_manager.py \
  task=libero_specflow_wam_mot_joint_wan22 \
  ckpt=./runs/libero_specflow_wam_mot_joint_wan22/2026-12-08_18-18-06/checkpoints/weights/step_020000.pt \
  EVALUATION.dataset_stats_path=./runs/libero_specflow_wam_mot_joint_wan22/2026-12-08_18-18-06/dataset_stats.json \
  EVALUATION.video_mode=none \
  MULTIRUN.num_gpus=8 \
  'MULTIRUN.gpu_ids=[0,1,2,3,4,5,6,7]' \
  MULTIRUN.workers_per_gpu=1 \
  MULTIRUN.env_num_per_worker=16 \
  MULTIRUN.inference_batch_size=8 \
  MULTIRUN.inference_batch_wait_ms=25 \
  MULTIRUN.prompt_cache_size=64 \
  > "${LOG_FILE}" 2>&1 &

echo "Started LIBERO-Plus eval (PID=$!), log: /home/ylu/world-model/SpecFlow-WAM/EasyWAM/${LOG_FILE}"
echo "Watch progress: tail -f /home/ylu/world-model/SpecFlow-WAM/EasyWAM/${LOG_FILE}"

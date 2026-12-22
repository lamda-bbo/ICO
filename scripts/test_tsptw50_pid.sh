#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT}/src/POMO-ICO"

"${PYTHON_BIN:-python}" -u test.py \
  --problem TSPTW --problem_size 50 --hardness hard \
  --checkpoint "${ROOT}/checkpoints/TSPTW50/ico_pid.pt" \
  --test_set_path "${ROOT}/data/TSPTW/tsptw50_hard.pkl" \
  --test_set_opt_sol_path "${ROOT}/data/TSPTW/lkh_tsptw50_hard.pkl" \
  --test_episodes "${EPISODES:-10000}" \
  --test_batch_size "${BATCH_SIZE:-2500}" --aug_batch_size "${BATCH_SIZE:-2500}" \
  --eval_type softmax --sample_size 1 --aug_factor 8 --iterations 16 \
  --generate_PI_mask \
  --lagrange PID --lam_init 0.1 --lr 0.5 \
  --K_P 0.01 --K_I 0.5 --K_D 1.0 \
  --seed "${SEED:-2024}" --gpu_id "${GPU_ID:-0}"

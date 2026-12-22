#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT}/src/POMO-ICO"

"${PYTHON_BIN:-python}" -u test.py \
  --problem VRPTWLV --problem_size 50 --hardness medium \
  --checkpoint "${ROOT}/checkpoints/CVRPTW50/ico_pid.pt" \
  --test_set_path "${ROOT}/data/VRPTWLV/vrptwlv50_medium.pkl" \
  --test_set_opt_sol_path "${ROOT}/data/VRPTWLV/lkh_full_vrptwlv50_medium_normalized.pkl" \
  --test_episodes "${EPISODES:-10000}" \
  --test_batch_size "${BATCH_SIZE:-150}" --aug_batch_size "${BATCH_SIZE:-150}" \
  --eval_type softmax --sample_size 1 --aug_factor 8 --iterations 16 \
  --lagrange PID --pid_form incremental --pid_scale 1 \
  --lam_init 0 --lam_max 6 \
  --K_P 0.1 --K_I 0.02 --K_D 0.12 \
  --seed "${SEED:-2024}" --gpu_id "${GPU_ID:-0}"

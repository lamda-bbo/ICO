#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT}/src/POMO-ICO"

"${PYTHON_BIN:-python}" -u test.py \
  --problem VRPTWLV --problem_size 100 --hardness medium \
  --checkpoint "${ROOT}/checkpoints/CVRPTW100/ico_pid.pt" \
  --test_set_path "${ROOT}/data/VRPTWLV/vrptwlv100_medium.pkl" \
  --test_set_opt_sol_path "${ROOT}/data/VRPTWLV/lkh_full_vrptwlv100_medium_normalized.pkl" \
  --test_episodes "${EPISODES:-10000}" \
  --test_batch_size "${BATCH_SIZE:-125}" --aug_batch_size "${BATCH_SIZE:-125}" \
  --eval_type softmax --sample_size 1 --aug_factor 8 --iterations 16 \
  --lagrange PID --pid_form positional --pid_scale 1 \
  --pid_state_adaptive --unresolved_temperature 1.7 \
  --resolved_temperature 1.0 --unresolved_temperature_late 2.0 \
  --temperature_switch_iteration 12 \
  --unresolved_temperature_aug_scales 0.85,0.85,0.90,0.90,0.95,0.95,1,1 \
  --late_temperature_aug_scales_only --resolved_pid_scale 1 \
  --lam_init 0 --lam_max 4 \
  --K_P 0.1 --K_I 0.01 --K_D 1.5 \
  --seed "${SEED:-2024}" --gpu_id "${GPU_ID:-0}"

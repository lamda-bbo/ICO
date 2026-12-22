#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT}/src/POMO-ICO"

"${PYTHON_BIN:-python}" -u test.py \
  --problem TSPTW --problem_size 100 --hardness hard \
  --checkpoint "${ROOT}/checkpoints/TSPTW100/ico_sg.pt" \
  --test_set_path "${ROOT}/data/TSPTW/tsptw100_hard.pkl" \
  --test_set_opt_sol_path "${ROOT}/data/TSPTW/lkh_tsptw100_hard.pkl" \
  --test_episodes "${EPISODES:-10000}" \
  --test_batch_size "${BATCH_SIZE:-1000}" --aug_batch_size "${BATCH_SIZE:-1000}" \
  --eval_type softmax --sample_size 1 --aug_factor 8 --iterations 16 \
  --generate_PI_mask --pip_decoder True \
  --lagrange gradient --lam_init 0.1 --lr 0.5 \
  --seed "${SEED:-2024}" --gpu_id "${GPU_ID:-0}"

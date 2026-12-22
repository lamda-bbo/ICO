#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT}/src/POMO-ICO"

"${PYTHON_BIN:-python}" -u test.py \
  --problem TSPDL --problem_size 100 --hardness hard \
  --checkpoint "${ROOT}/checkpoints/TSPDL100/ico_sg.pt" \
  --test_set_path "${ROOT}/data/TSPDL/tspdl100_hard.pkl" \
  --test_set_opt_sol_path "${ROOT}/data/TSPDL/lkh_tspdl100_hard.pkl" \
  --test_episodes "${EPISODES:-10000}" \
  --test_batch_size "${BATCH_SIZE:-512}" --aug_batch_size "${BATCH_SIZE:-512}" \
  --eval_type softmax --sample_size 1 --aug_factor 8 --iterations 16 \
  --generate_PI_mask \
  --lagrange gradient --lam_init 0.5 --lr 0.2 \
  --seed "${SEED:-2024}" --gpu_id "${GPU_ID:-0}"

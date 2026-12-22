#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

for script in \
  test_tsptw50_pid.sh \
  test_tsptw100_sg.sh \
  test_tspdl50_sg.sh \
  test_tspdl100_sg.sh \
  test_cvrptw50_pid.sh \
  test_cvrptw100_pid.sh; do
  echo "===== ${script} ====="
  "${SCRIPT_DIR}/${script}"
done

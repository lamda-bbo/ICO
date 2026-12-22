# Reproduction check

Date: 2026-08-21  
Evaluation: one complete run per configuration, seed 2024, 10,000 fixed
instances, 8-fold augmentation, one sample per rollout, and 16 iterations.

The table compares the new run from this self-contained release with the
five-run means reported in `README.md`. Inf. Rate and Avg. Gap are percentages.
The single-run HV is recomputed with the paper reference points: `(10, 5)` for
TSPTW, `(10, 20)` for TSPDL, and `(10, 40)` for CVRPTW.

| Problem | Paper method | New Inf. | Paper Inf. | New Gap | Paper Gap | New HV | Paper HV | Time |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| TSPTW50 | ICO (PID control) | 0.230 | 0.22 | 0.0863 | 0.09 | 0.960 | 0.96 | 95.10 s |
| TSPTW100 | ICO (SG) | 1.510 | 1.43 | 0.1381 | 0.14 | 0.826 | 0.83 | 542.79 s |
| TSPDL50 | ICO (SG) | 0.010 | 0.01 | 2.3221 | 2.32 | 0.883 | 0.88 | 70.16 s |
| TSPDL100 | ICO (SG) | 0.880 | 0.892 | 9.2415 | 9.236 | 0.491 | 0.490 | 340.92 s |
| CVRPTW50 | ICO (PID control) | 1.070 | 1.01 | 23.2515 | 23.23 | 0.374 | 0.38 | 177.46 s |
| CVRPTW100 | ICO (PID control) | 0.170 | 0.18 | 20.7653 | 20.77 | 0.473 | 0.47 | 401.92 s |

## Conclusion

All six retained checkpoints load successfully and complete the full test set.
The largest deviations from the five-run mean are 0.08 percentage points in
Inf. Rate (TSPTW100) and 0.0215 percentage points in Avg. Gap (CVRPTW50). 

## Logs

The raw outputs are under `results/repro_seed2024/`:

- `tsptw50_pid.log`
- `tsptw100_sg.log`
- `tspdl50_sg.log`
- `tspdl100_sg.log`
- `cvrptw50_pid.log`
- `cvrptw100_pid.log`

# Client measurements

Run one selected case with a fresh output location. Use `--help` for options.

```bash
export ROCOFED_DATA_ROOT=/path/to/data
export ROCOFED_FLOPS_ROOT=/path/to/new_measurements
python -B measurement_tools/flops/measure_clients.py --worker multi_krum --gpu 0
```

| Script | Scope |
|---|---|
| `measure_clients.py` | CIFAR10 Client FLOPs, peak memory, and energy |
| `flops_only.py` | CIFAR100/Tiny Client FLOPs only |
| `measure_serial.py` | One CIFAR100/Tiny case, all three Client metrics |
| `measure_replay.py` | FedLAW native round with separately labeled repeated-loss energy estimate |
| `measure_stage1_flops.py` | One selected Stage1 Client profile |

FLOPs count registered PyTorch operations actually executed, with multiply-add
counted as2. Unregistered operations are inventoried rather than assigned
estimated counts. Total FLOPs and resolved energy are summed across Client
calls; peak memory is the maximum absolute allocated peak.

Peak memory is in GiB and GPU-board energy in kJ. Peak/energy measurements require
observed exclusive GPU use; FLOPs-only cases may share a GPU. Logs and generated
files remain in the measurement output directory.

All scripts support `--self-test`. `verify_migration.py --numeric --report
/path/to/new_report.json` checks the counters and references without training.

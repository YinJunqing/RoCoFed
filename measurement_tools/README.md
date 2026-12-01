# Cost measurements

Run one selected case using an independent output directory. Existing run
directories are not overwritten.

```bash
export ROCOFED_DATA_ROOT=/path/to/data
export ROCOFED_STAGE2_OUTPUT_ROOT=/path/to/measurements
python -B measurement_tools/stage2_overhead.py \
  --root "$ROCOFED_STAGE2_OUTPUT_ROOT/new_run" \
  --dataset cifar10 --defense multi_krum --gpu 0
```

Configure matching Stage1 inputs when required. See `--help` and the profiles
in the measurement scripts for available settings.

Server measurements cover `Server.aggregate_updates`: runtime in seconds,
absolute PyTorch allocated peak in GiB, and GPU-board energy in J.
Energy includes board idle and excludes CPU/RAM; unresolved readings remain
unresolved. Peak and energy measurements require observed exclusive GPU use.

Logs and other generated files stay within the measurement run directory.
See `STAGE1_README.md` for Stage1 measurements and `flops/README.md` for
Client measurements.

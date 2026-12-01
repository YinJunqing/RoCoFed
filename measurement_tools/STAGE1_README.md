# Stage1 measurements

Measure one dataset through continuous rounds1-5, reporting Client and Server
costs for round5.

```bash
export ROCOFED_DATA_ROOT=/path/to/data
export ROCOFED_STAGE1_OUTPUT_ROOT=/path/to/measurements
python -B measurement_tools/stage1_overhead.py \
  --root "$ROCOFED_STAGE1_OUTPUT_ROOT/new_run" \
  --dataset cifar10 --gpu 0
```

Use `--clr-batch-size` only for an explicit batch override.
Other settings are in the script profiles; `--help` lists the command options.

Client covers synthesis and poisoning across participating clients. Server covers
`aggregate_condensed_data`, including rectification and global training.
Both include original I/O; final global evaluation is excluded.

Runtime is in seconds, absolute allocated peak in GiB, and GPU-board energy
in kJ. Measurements require observed exclusive GPU use. Outputs, including logs,
remain in the new run directory.

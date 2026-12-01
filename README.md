# RoCoFed

Code for **Robust and Communication-Efficient Federated Learning Against
Byzantine Attacks Via Iterative Distribution Matching**.

RoCoFed consists of two stages: attack-tolerant data synthesis (AT-SYN) and
trust-based update aggregation (TE-AGG). The project supports CIFAR10, CIFAR100,
and Tiny-ImageNet.

## Configuration

Set the dataset path and experiment parameters in `param_managers/`.
Dataset-specific Stage1 and Stage2 parameter presets are in `param_managers/presets/`.
Select the stage with `stage_num`, and prepare the corresponding Stage1
model and condensed data before running Stage2. Configure input and output
locations for your own experiments.

## Run

From the project root:

```bash
cd fl_recipe
python fl_recipe.py
```

Set `ROCOFED_LOG_DIR` to your chosen log directory to save a log file;
otherwise, messages are printed to the terminal.

## Project layout

- `fl_recipe/`: training entrypoint.
- `roles/`, `agr_methods/`, `attacks/`: clients, servers, defenses, and attacks.
- `data_utils/`, `models/`, `rectification/`, `utils/`: supporting modules.
- `param_managers/`: experiment settings.
- `measurement_tools/`: optional cost measurements.
- `tests/`: regression tests.

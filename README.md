# RoCoFed

Official research code accompanying the paper:

**Robust and Communication-Efficient Federated Learning Against Byzantine Attacks Via Iterative Distribution Matching**

## Overview

RoCoFed is a Byzantine-robust federated learning framework designed to improve both robustness and communication efficiency under colluding adversaries. The method is built around iterative distribution matching and contains two major stages:

- **AT-SYN**: attack-tolerant condensed data synthesis for constructing a compact and trustworthy condensed dataset.
- **TE-AGG**: robust update filtering and aggregation based on the trusted condensed data produced in Stage 1.

In the current codebase, stage selection is controlled in `param_managers/common_params.py` through `stage_num`:

- `stage_num = 1`: runs the **AT-SYN** stage.
- `stage_num = 2`: runs the **TE-AGG** stage.

Note: the second-stage aggregation logic is implemented in the code as `TE_AGG`, while the paper-level workflow is still the same two-stage RoCoFed pipeline.

## Repository Structure

- `fl_recipe/`: experiment entry point and training loop.
- `roles/`: client/server logic and FL orchestration helpers.
- `agr_methods/`: aggregation and defense methods, including `RoCoFed`.
- `attacks/`: Byzantine attack implementations.
- `models/`: model definitions, backbone builders, and model wrappers.
- `rectification/`: contrastive rectification pipeline, GMM-based assignment, and related utilities for Stage 1.
- `data_utils/`: dataset loading, splitting, and dataset preparation utilities.
- `param_managers/`: experiment configuration files.
- `utils/`: shared utilities for saving/loading trusted data and global checkpoints.

## Environment

The project targets Python with PyTorch and standard scientific computing dependencies. Install the required packages with:

```bash
pip install -r requirements.txt
```

Main dependencies declared in this repository include:

- `torch`
- `torchvision`
- `numpy`
- `scikit-learn`
- `matplotlib`
- `tqdm`
- `Pillow`
- `colorama`

## Data Preparation

Supported datasets in the current release are:

- `cifar10`
- `cifar100`
- `tinyimagenet`

Before running experiments, place the dataset files under the repository-level `data/` directory:

```text
RoCoFed/
├── data/
├── fl_recipe/
├── param_managers/
└── ...
```

Before running experiments, configure the dataset settings in `param_managers/data_related_params.py`, especially:

- `dataset`
- `num_classes`
- `dataset_path`
- `seed`
- `dirichlet_alpha`

If you launch experiments from the `fl_recipe/` directory, set `dataset_path` to `../data` so it points to `RoCoFed/data`.

If you use customized dataset subsets or reorganized dataset folders, update `dataset_path` accordingly before launching experiments.

## Configuration

The main experiment settings are defined in `param_managers/common_params.py`. Key options include:

- `defense_method`: defense or aggregation method to evaluate.
- `data_attack_method`: attack type used in Stage 1.
- `model_attack_method`: attack type used in Stage 2.
- `stage_num`: selects Stage 1 or Stage 2 of RoCoFed.
- `mal_ratio`: malicious client ratio.
- `n_clients`: total number of clients.
- `n_participants`: participating clients per round.
- `total_rounds`: total FL rounds.
- `reuse_synthetic_data`
- `reuse_global_model`
- `Ablation_type`

Additional method-specific settings are stored in:

- `param_managers/client_params.py`
- `param_managers/RoCoFed_params.py`
- `param_managers/clr_params.py`

## Running Experiments

This repository is intended to be run from the `fl_recipe/` directory:

```bash
cd fl_recipe
python fl_recipe.py
```

This is the primary execution path used in the current project setup.

## Two-Stage RoCoFed Workflow

### Stage 1: AT-SYN

Set the following in `param_managers/common_params.py`:

```python
stage_num = 1
defense_method = 'RoCoFed'
```

At this stage, the code performs attack-tolerant condensed data synthesis and saves:

- the trusted condensed data
- the corresponding global model checkpoint

These artifacts are written under `saved_results/` and are later consumed by Stage 2.

### Stage 2: TE-AGG

Set the following in `param_managers/common_params.py`:

```python
stage_num = 2
defense_method = 'RoCoFed'
```

In Stage 2, the code loads the trusted data and global model produced by Stage 1 and uses them to evaluate and aggregate client updates robustly.

Important: Stage 2 depends on Stage 1 outputs already existing in `saved_results/`.

## Outputs

During execution, the code writes several types of outputs:

- `saved_results/`: saved trusted condensed data and global model checkpoints.

For the current release, Stage-2 loading expects Stage-1 artifacts to exist at the repository's predefined save locations. Those loading paths are handled by the utility code in `utils/RoCoFed_utils.py` and `roles/role_utils.py`.

## Notes for Reproducibility

- Run Stage 1 before Stage 2 when evaluating RoCoFed.
- Keep `dataset`, `seed`, `dirichlet_alpha`, and attack settings consistent across the two stages.
- If you change save/load conventions, update the corresponding utility functions that manage Stage-1 artifacts.
- The repository also includes several baseline defenses and attack implementations for comparison studies.

## Citation

If you use this codebase in academic work, please cite the corresponding paper. A BibTeX entry can be added here once the final publication metadata is fixed.

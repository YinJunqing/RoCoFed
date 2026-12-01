"""Portable resource selection for opt-in measurement tools."""
import os
from pathlib import Path
import sys

PROJECT = Path(__file__).resolve().parents[1]
if str(PROJECT) not in sys.path:
    sys.path.insert(0, str(PROJECT))
from utils.runtime_paths import configured_path, dataset_root, require_directory


def output_root(stage):
    root = configured_path(stage + '_output_root',
        'ROCOFED_' + stage.upper() + '_OUTPUT_ROOT',
        Path.home() / 'rocofed_measurements' / stage)
    if root == PROJECT or root.is_relative_to(PROJECT) or PROJECT.is_relative_to(root):
        raise ValueError(f'Measurement output must not overlap the project: {root}')
    return root


def checkpoint_root(dataset, default):
    return configured_path(dataset + '_checkpoint_root',
        'ROCOFED_' + dataset.upper() + '_CHECKPOINT_ROOT', default)


def gpu_index(default=0):
    value = int(os.environ.get('ROCOFED_MEASUREMENT_GPU', default))
    if value < 0:
        raise ValueError('ROCOFED_MEASUREMENT_GPU must be a nonnegative physical GPU index')
    return value




def require_gpu(rows, gpu):
    for row in rows:
        if row['gpu'] == gpu:
            return row
    raise ValueError(f'Physical GPU {gpu} is unavailable; detected GPUs: '
                     f'{[row["gpu"] for row in rows]}')

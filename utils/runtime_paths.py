"""Machine-local locations; no training or algorithm settings are stored here."""
import json
import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def local_paths():
    path = PROJECT_ROOT / '.rocofed.local.json'
    if not path.exists():
        return {}
    try:
        values = json.loads(path.read_text(encoding='utf-8'))
    except (OSError, ValueError) as exc:
        raise ValueError(f'Cannot read local path configuration: {path}') from exc
    if not isinstance(values, dict):
        raise ValueError(f'Local path configuration must be a JSON object: {path}')
    return values


def configured_path(key, environment, default):
    value = os.environ.get(environment)
    if value is None:
        value = local_paths().get(key, default)
    if not isinstance(value, (str, os.PathLike)) or not str(value).strip():
        raise ValueError(f'{environment} / {key} must name a nonempty path')
    path = Path(value).expanduser()
    return (path if path.is_absolute() else PROJECT_ROOT / path).resolve()


def dataset_root():
    return configured_path('data_root', 'ROCOFED_DATA_ROOT', PROJECT_ROOT / 'data')


def require_directory(path, purpose):
    path = Path(path).expanduser().resolve()
    if not path.is_dir():
        raise FileNotFoundError(f'{purpose} directory does not exist: {path}. '
                                'Set --dataset_path or ROCOFED_DATA_ROOT for datasets; '
                                'see the repository path configuration instructions.')
    return path

"""Machine-specific locations; scientific experiment parameters live in configs/.

All defaults stay inside the checkout. Environment overrides are read when a
module is imported; export them before starting a controller or Python process.
"""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ASSETS = Path(os.environ.get('ADM_ASSETS', str(ROOT / '.runtime'))).expanduser().resolve()
MODELS = Path(os.environ.get('ADM_MODELS', str(ASSETS / 'models'))).expanduser().resolve()
QWEN35_MODEL = os.environ.get('ADM_QWEN35_MODEL', str(MODELS / 'Qwen3.5-4B'))
CONTAINER = os.environ.get('ADM_CONTAINER', str(ASSETS / 'containers/vllm-0.28.0-cu129.sif'))
REPO = ROOT.parents[1]
BIND = os.environ.get('ADM_APPTAINER_BIND', ','.join(f'{p}:{p}' for p in dict.fromkeys(map(str, (REPO, ASSETS, MODELS)))))
SLURM_PARTITION = os.environ.get('ADM_SLURM_PARTITION', '')
# Run outputs (studies, labels, checkpoints, reports); one folder per pipeline.
ARTIFACTS = Path(os.environ.get('ADM_ARTIFACTS', str(ROOT / 'artifacts'))).expanduser().resolve()
ADM_TRAINING_RUN = ARTIFACTS / 'adm-training'                  # shared ALFWorld + WebShop ADM training


def evaluation_run(scope):
    """Run folder of the shared text-environment evaluation (`pilot` or `official`)."""
    return ARTIFACTS / ('text-env-evaluation-' + scope)


def slurm_account_args():
    """`--account=...` for sbatch, or nothing (your default account) when ADM_SLURM_ACCOUNT is unset."""
    account = os.environ.get('ADM_SLURM_ACCOUNT', '').strip()
    return ['--account=' + account] if account else []


def slurm_partition_args(partition=None):
    """`--partition=...` for sbatch, or nothing (the cluster default) when no partition is configured."""
    partition = partition or SLURM_PARTITION
    return ['--partition=' + partition] if partition else []


PLACEHOLDERS = {'${ADM_ROOT}': ROOT, '${ADM_ASSETS}': ASSETS, '${ADM_ARTIFACTS}': ARTIFACTS, '${ADM_MODELS}': MODELS,
                '${ADM_QWEN35_MODEL}': QWEN35_MODEL, '${ADM_CONTAINER}': CONTAINER}


def resolve_path(value):
    """Expand a leading ${ADM_ROOT}, ${ADM_ASSETS}, ${ADM_ARTIFACTS}, ${ADM_MODELS}, ${ADM_QWEN35_MODEL} or ${ADM_CONTAINER} in a path."""
    for key, new in PLACEHOLDERS.items():
        if value == key or value.startswith(key + '/'):
            return str(new) + value[len(key):]
    return value


def configure_base(config):
    """Change only storage and model file locations in a loaded base config."""
    config['storage'] = str(ASSETS)
    for model in config.get('models', {}).values():
        if 'path' in model:
            model['path'] = resolve_path(model['path'])
    return config

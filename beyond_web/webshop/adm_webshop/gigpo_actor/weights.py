"""Pinned GiGPO weights: download (login node, one connection) and CPU checksum verification.

    python adm_webshop/gigpo_actor/weights.py download   login node; writes RUN/gigpo-download.json
    adm_webshop/gigpo_actor/job.sh verify               CPU job; writes RUN/gigpo-verified.json

`verify` checks every downloaded LFS file against its published sha256 and records the sha256 of the files without
an LFS checksum (config, tokenizer, chat template), which `../greedy_sol` re-checks before every stage.
"""
import argparse
from actor import *

KEY = 'gigpo'
PATTERNS = ['*.safetensors', '*.json', '*.txt', '*.jinja', 'README.md']


def download():
    """Sequential public model transfer; no GPU or model computation on login."""
    os.environ['HF_HUB_DISABLE_XET'] = '1'
    os.environ['HF_HUB_ENABLE_HF_TRANSFER'] = '0'
    os.environ['HF_HUB_DOWNLOAD_TIMEOUT'] = '120'
    from huggingface_hub import HfApi, snapshot_download
    model = MODELS[KEY]
    pin = RUN/(KEY+'-download.json')
    info = HfApi().model_info(model['id'], revision=model['revision'], files_metadata=True)
    assert info.sha == model['revision']
    data = {'repository': model['id'], 'revision': info.sha, 'directory': model['path'],
            'public_reacquirable_weights': True, 'started_at': time.time(),
            'files': [{'name': f.rfilename, 'bytes': f.size,
                       'lfs_sha256': f.lfs.sha256 if f.lfs else None} for f in info.siblings],
            'status': 'downloading', 'max_download_workers': 1, 'xet_disabled': True}
    save(pin, data)
    snapshot_download(model['id'], revision=info.sha, local_dir=model['path'], allow_patterns=PATTERNS, max_workers=1)
    data.update(status='complete', finished_at=time.time())
    save(pin, data)
    print(json.dumps({'model': KEY, 'status': 'complete'}), flush=True)


def verify():
    compute_only()
    info = read(RUN/(KEY+'-download.json'))
    assert info['status'] == 'complete' and info['revision'] == MODELS[KEY]['revision']
    folder = Path(MODELS[KEY]['path'])
    weights, metadata = [], {}
    for file in info['files']:
        p = folder/file['name']
        if not p.exists():  # files outside PATTERNS are not downloaded
            continue
        assert p.stat().st_size == file['bytes'], str(p)
        if file['lfs_sha256']:
            actual = digest(p)
            assert actual == file['lfs_sha256'], str(p)
            weights.append({'name': file['name'], 'sha256': actual, 'bytes': p.stat().st_size})
        else:
            metadata[file['name']] = digest(p)
    assert weights, 'No verified weight files'
    assert 'config.json' in metadata and 'generation_config.json' in metadata
    save(RUN/(KEY+'-verified.json'), {'passed': True, 'revision': info['revision'], 'files': weights,
                                      'metadata': metadata, 'job_id': os.environ['SLURM_JOB_ID'], 'at': time.time()})
    print(json.dumps({'model': KEY, 'weights': len(weights), 'metadata': sorted(metadata)}), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('stage', choices=['download', 'verify'])
    {'download': download, 'verify': verify}[parser.parse_args().stage]()

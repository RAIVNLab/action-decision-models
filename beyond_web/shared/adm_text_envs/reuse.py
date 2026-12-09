"""Reuse audited seed-42 smoke episodes without changing their raw trajectories."""
import hashlib
import json
from pathlib import Path

from .core import json_hash


def file_hash(path):
    digest=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda:stream.read(1024*1024),b''):
            digest.update(block)
    return digest.hexdigest()


def audited_source(source_run, pilot_manifest):
    source_run=Path(source_run)
    source=json.loads((source_run/'manifest.json').read_text())
    audit=json.loads((source_run/'audit.json').read_text())
    if (source.get('phase')!='smoke' or pilot_manifest.get('phase')!='pilot' or
        source.get('seed')!=42 or pilot_manifest.get('seed')!=42):
        raise ValueError('Smoke reuse requires smoke -> pilot at seed 42')
    a={k:v for k,v in source.items() if k not in ('phase','tasks')}
    b={k:v for k,v in pilot_manifest.items() if k not in ('phase','tasks')}
    if a!=b:
        raise ValueError('Smoke/pilot scientific configuration differs')
    if (not source['tasks'] or
        pilot_manifest['tasks'][:len(source['tasks'])]!=source['tasks']):
        raise ValueError('Smoke tasks are not the ordered pilot prefix')
    if (not audit.get('passed') or audit.get('manifest_hash')!=json_hash(source) or
        audit.get('tasks')!=len(source['tasks'])):
        raise ValueError('Smoke audit receipt does not match the source')
    return source,audit


def reused_summary(source_file, pilot_manifest):
    source_file=Path(source_file)
    manifest,audit=audited_source(source_file.parent.parent,pilot_manifest)
    original=json.loads(source_file.read_text())
    key=source_file.parent.name+'/'+source_file.name
    digest=json_hash(original)
    trajectory_digest=file_hash(original['trajectory'])
    if (original['status']!='completed' or original['manifest_hash']!=json_hash(manifest) or
        audit.get('summary_hashes',{}).get(key)!=digest or
        audit.get('trajectory_hashes',{}).get(key)!=trajectory_digest):
        raise ValueError('Audited smoke episode was changed or is incomplete')
    if original['task_id'] not in {r['task_id'] for r in manifest['tasks']}:
        raise ValueError('Smoke episode task is absent from its manifest')
    return {**original,'manifest_hash':json_hash(pilot_manifest),
            'incremental_charged_usd':0.0,
            'reused_from_smoke':{'source_summary':str(source_file.resolve()),
                'source_manifest_hash':json_hash(manifest),'source_summary_hash':digest,
                'trajectory_sha256':trajectory_digest}}


def validate_reused_summary(summary, pilot_manifest):
    expected=reused_summary(summary['reused_from_smoke']['source_summary'],pilot_manifest)
    if summary!=expected:
        raise ValueError('Reused episode differs from its audited original')
    return summary['reused_from_smoke']['source_manifest_hash']

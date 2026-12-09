"""Task freeze, full released-weight verification and environment, prompt and parser checks (no GPU needed)."""
import shutil
import subprocess
from paired import *


def main():
    compute_only()
    assert not os.environ.get('CUDA_VISIBLE_DEVICES'), 'Preparation requests zero GPUs'
    RUN.mkdir(parents=True,exist_ok=True)
    if (RUN/'study.json').exists():
        verify()
        assert read(RUN/'prepared.json')['passed']
        return
    verified = read(actor.RUN/'gigpo-verified.json')
    assert verified['passed'] and verified['revision']==actor.MODELS['gigpo']['revision']
    weights = []
    for item in verified['files']:
        path = Path(actor.MODELS['gigpo']['path'])/item['name']
        assert path.stat().st_size==item['bytes'] and digest(path)==item['sha256']
        weights.append(item)
    base = read(actor.OFFICIAL/'study.json')
    ordered_goals = base['task_sources']['webshop']['official_source']['ordered_goals_sha256']
    parse = actor.parse_action
    assert parse('<think>consider <action>click[bad]</action></think><action>search[hat]</action>') == ('search[hat]', True)
    assert parse('<think>unfinished <action>click[bad]</action>') == ('', False)
    assert parse('<action>click[x]</action><action>click[y]</action>') == ('', False)
    assert parse('<action>click[buy now]</action>') == ('click[buy now]', True)
    env = actor.environment()
    try:
        assert json_hash(env.env.server.goals)==ordered_goals
        tasks = env.manifest('test')
        assert [t['index'] for t in tasks]==list(range(500))
        deployment = base['deployment_tasks']['webshop'][:5]
        assert len(deployment)==5 and all(t['index']>=1500 for t in deployment)
        for task in deployment + tasks[:1]:
            obs = env.reset(task,42)
            assert obs.images==[] and obs.task and obs.actions
            text,fallback = actor.prompt(obs,[])
            assert obs.task in text and 'search[' in text and not fallback
            text,_ = actor.prompt(obs,[{'observation':obs.to_dict(),'action':'search[test]'}])
            assert "search[test]" in text
            selector = selection_messages(obs,[],[{'action':'search[test]','thought':''}]*5)
            assert len(selector)==2
    finally:
        env.close()
    # Credential presence only; no paid call and no secret logged during CPU prep.
    teacher = GPTSelector(teacher_config())
    assert teacher.key
    defaults = (HERE/'upstream/ppo_trainer.yaml').read_text()
    example = (HERE/'upstream/run_webshop.sh').read_text()
    assert 'use_small: True' in defaults and 'human_goals: False' in defaults
    assert 'env.webshop.use_small=' not in example and 'env.webshop.human_goals=' not in example
    study = {'id':RUN.name,'created_at':time.time(),'preparation_job':os.environ['SLURM_JOB_ID'],
        'source_hashes':hashes(),'models':{'gigpo':actor.MODELS['gigpo']},
        'model_metadata':verified['metadata'],
        'verified_weight_sizes':weights,'tasks':tasks,'deployment_tasks':deployment,
        'ordered_goals_sha256':ordered_goals,
        'teacher_config':teacher_config(),
        'protocol':{'split':'test','tasks':500,'world_seed':233,'execution_seed':42,
            'catalog':'full','human_goals':True,'observation':'text-only',
            'max_steps':30,'max_tokens':4096,'context_tokens':16384,'history_length':2,
            'greedy':{'candidates':1,'temperature':0,'top_p':1},
            'sol5':{'candidates':5,'temperature':.7,'top_p':.9,'selector_history_length':2},
            'skills':False,'resampling':False,'actor_finetuning':False,
            'success':'native terminal reward == 1','context_exhaustion':'failure',
            'infrastructure_errors':'unresolved coverage','bootstrap_resamples':10000},
        'paper_comparability':{'directly_comparable':False,
            'reason':'Published code defaults small catalog/synthetic goals; our study full catalog/human goals. Also split, seeds, sampling and step/token budgets differ.',
            'upstream_commit':'20bd331bdbc9026a5668e11362178e10ab7400c8',
            'actual_paper_overrides_known':False,'released_checkpoint_table_row_mapping_known':False}}
    save(RUN/'gigpo-verified.json',verified)
    save(RUN/'study.json',study)
    verify()
    save(RUN/'prepared.json',{'passed':True,'job_id':os.environ['SLURM_JOB_ID'],
        'study_sha256':digest(RUN/'study.json'),
        'model_weight_checksums_verified':True,'paid_api_calls':0})
    print(json.dumps(read(RUN/'prepared.json')),flush=True)

if __name__=='__main__':
    main()

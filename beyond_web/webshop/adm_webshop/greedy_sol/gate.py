"""Exact deployment replay (no GPU needed); success rates never determine eligibility."""
from paired import *
from worker import read_trace, replay, audit


def main():
    study=verify()
    assert not os.environ.get('CUDA_VISIBLE_DEVICES')
    study_hash=digest(RUN/'study.json')
    env=actor.environment()
    steps=0
    try:
        assert json_hash(env.env.server.goals)==study['ordered_goals_sha256']
        for method in METHODS:
            folder=RUN/'deployment-episodes'/method
            assert read(folder/'complete.json')['passed']
            for record in study['deployment_tasks']:
                stem=json_hash(record['task_id'])[:16]
                result=read(folder/(stem+'.summary.json'))
                assert result['status'] in TERMINAL and result['study_sha256']==study_hash
                assert result['steps']>0, 'Deployment must exercise native execution'
                path=folder/(stem+'.jsonl.gz')
                before=digest(path)
                rows=read_trace(path)
                replay(env,record,rows,method,study_hash)
                for row in rows:
                    audit(row,method,study_hash)
                assert digest(path)==before
                steps+=result['steps']
    finally:
        env.close()
    save(RUN/'deployment-gate.json',{'passed':True,'job_id':os.environ['SLURM_JOB_ID'],
        'study_sha256':study_hash,'methods':list(METHODS),'tasks_per_method':5,
        'native_steps_replayed':steps,'success_threshold':None,'paid_calls_replayed':0})
    print(json.dumps(read(RUN/'deployment-gate.json')),flush=True)
    from report import main as report
    report()
    from controller import launch
    for method in METHODS:
        launch(method)

if __name__=='__main__':
    main()

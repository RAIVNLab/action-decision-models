from alf_common import *
import numpy as np

def main():
    study=verify();results={};outcomes={}
    for method in METHODS:
        rows=[]
        for task in study['tasks']:
            path=RUN/'episodes'/method/(json_hash(task['task_id'])[:16]+'.summary.json')
            row=read(path) if path.exists() else None
            if row:assert row['study_sha256']==digest(RUN/'study.json')
            rows.append(row)
        done=[r for r in rows if r and r['status'] in TERMINAL];wins=sum(bool(r['success']) for r in done);total=len(rows)
        complete=len(done)==total
        results[method]={'finished':len(done),'total':total,'successes':wins,'success_rate':wins/total if complete else None}
        if complete:outcomes[method]=np.array([int(r['success']) for r in rows])
    comparisons={}
    for method,baseline in [('sol5','greedy'),('arm5','greedy'),('arm5','sol5')]:
        if method not in outcomes or baseline not in outcomes:continue
        d=outcomes[method]-outcomes[baseline];rng=np.random.default_rng(42)
        boot=np.concatenate([d[rng.integers(0,len(d),size=(100,len(d)))].mean(1) for _ in range(100)])
        comparisons[method+'-minus-'+baseline]={'delta_pp':100*float(d.mean()),'paired_bootstrap95_pp':(100*np.quantile(boot,[.025,.975])).tolist()}
    ledger=RUN/'api_usage.jsonl';spent=sum(json.loads(s)['charged_usd'] for s in ledger.read_text().splitlines()) if ledger.exists() else 0
    out={'complete':len(outcomes)==3,'updated_at':time.time(),'methods':results,'comparisons':comparisons,'known_api_configured_rate_usd':spent}
    save(RUN/'results.json',out)
    lines=['# GiGPO ALFWorld: Greedy, Sol-of-5, ADM-of-5','', '134 fixed valid_unseen tasks; native task success. Actor is the ALFWorld-specific released GiGPO checkpoint.','', '| Setup | Acc |','| --- | ---: |']
    for method,r in results.items():
        value=f"{100*r['success_rate']:.1f}%" if r['success_rate'] is not None else f"Pending ({r['finished']}/{r['total']})"
        lines.append(f'| {method} | {value} |')
    lines += ['','Paired percentage-point differences: '+json.dumps(comparisons),'', 'ADM training uses 3,531 training and 410 development states (user-approved reduced dataset); the original 5,000/500 target was not reached. The ADM is newly trained on GiGPO-generated candidates with new GPT labels; the task pool is exactly the 750 training and 84 development tasks contributing to the original Qwen dataset. No old checkpoint or candidate labels are reused. No official test tasks are used for training or checkpoint selection. Original paper sampling differs; these are controlled evaluations.',f'Known API configured-rate estimate: ${spent:.4f}.','']
    (RUN/'results.md').write_text('\n'.join(lines));print(json.dumps(out),flush=True)
if __name__=='__main__':main()

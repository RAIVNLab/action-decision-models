"""Coverage, native success, paired uncertainty and known API ledger costs."""
import fcntl
import math
from paired import *


def aggregate(rows, total):
    terminal=[r for r in rows if r and r['status'] in TERMINAL]
    wins=sum(bool(r['success']) for r in terminal)
    complete=len(terminal)==total
    p=wins/total
    z=1.959963984540054
    denominator=1+z*z/total
    center=(p+z*z/(2*total))/denominator
    margin=z*math.sqrt(p*(1-p)/total+z*z/(4*total*total))/denominator
    steps=sum(r['steps'] for r in terminal)
    return {'finished':len(terminal),'total':total,'successes':wins,'complete':complete,
        'success_rate':p if complete else None,
        'wilson95':[center-margin,center+margin] if complete else None,
        'steps':steps,'invalid_action_rate':sum(r['invalid_actions'] for r in terminal)/steps if steps else None,
        'candidate_count':sum(r['candidate_count'] for r in terminal),
        'truncated_candidates':sum(r['truncated_candidates'] for r in terminal),
        'selector_fallbacks':sum(r['selector_fallbacks'] for r in terminal),
        'actor_seconds':sum(r['actor_seconds'] for r in terminal),
        'selector_seconds':sum(r['selector_seconds'] for r in terminal),
        'unresolved_infrastructure_errors':sum(bool(r and r['status']=='infrastructure_error') for r in rows)}


def main():
    study=verify()
    study_hash=digest(RUN/'study.json')
    with (RUN/'report.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        methods,outcomes={},{}
        for method in METHODS:
            rows=[]
            for t in study['tasks']:
                path=RUN/'episodes'/method/(json_hash(t['task_id'])[:16]+'.summary.json')
                r=read(path) if path.exists() else None
                if r:
                    assert r['study_sha256']==study_hash
                rows.append(r)
            methods[method]=aggregate(rows,500)
            if methods[method]['complete']:
                outcomes[method]=[int(r['success']) for r in rows]
        comparison=None
        if len(outcomes)==2:
            import numpy as np
            differences=np.asarray(outcomes['sol5'])-np.asarray(outcomes['greedy'])
            indices=np.random.default_rng(42).integers(0,500,size=(10000,500))
            bootstrap=differences[indices].mean(axis=1)
            comparison={'paired_tasks':500,'delta':float(differences.mean()),
                        'paired_bootstrap95':[float(x) for x in np.quantile(bootstrap,[.025,.975])],
                        'resamples':10000,'seed':42}
        ledger=RUN/'api_usage.jsonl'
        known=sum(json.loads(line)['charged_usd'] for line in ledger.read_text().splitlines()) if ledger.exists() else 0
        result={'complete':all(r['complete'] for r in methods.values()),'study_sha256':study_hash,
            'updated_at':time.time(),'methods':methods,'sol_minus_greedy':comparison,
            'known_api_usd_configured_rate_estimate':known,'api_ledger_includes_deployment':True,
            'paper_directly_comparable':False}
        save(RUN/'results.json',result)
        lines=['# GiGPO WebShop: Greedy versus Sol selection','',
               'Full catalog, native human-goal test tasks 0–499, seed 42. Text-only, 30 steps,',
               '4,096 output tokens, two recent observations. Frozen released GiGPO 7B actor.','',
               '| Method | Finished | Successes | Final native SR [95% Wilson CI] |',
               '| --- | ---: | ---: | --- |']
        for method,r in methods.items():
            sr='Pending'
            if r['complete']:
                low,high=r['wilson95']
                sr=f"{100*r['success_rate']:.1f}% [{100*low:.1f}, {100*high:.1f}]"
            lines.append(f"| {method} | {r['finished']}/500 | {r['successes']} | {sr} |")
        if comparison:
            low,high=comparison['paired_bootstrap95']
            lines+=['',f"Sol minus Greedy: {100*comparison['delta']:+.1f} pp [{100*low:+.1f}, {100*high:+.1f}], paired 95% CI."]
        lines+=['','Partial success counts are progress, not final estimates. Context exhaustion is failure;',
                'infrastructure errors remain unresolved coverage. Deployment tasks are excluded.',
                f'Known API configured-rate cost estimate: ${known:.4f}, including deployment calls; GPU billing separate.',
                'Sol selects among five sampled candidates; Greedy uses one. Inference budgets differ.',
                'This is not a direct reproduction of the GiGPO paper: public code defaults use a small catalog',
                'and synthetic goals, whereas this study uses the full catalog and human goals.','']
        (RUN/'results.md').write_text('\n'.join(lines))
        print('\n'.join(lines),flush=True)

if __name__=='__main__':
    main()

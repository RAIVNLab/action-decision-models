"""Fixed 50-task coverage; never report an incomplete subset as final success."""
import time
from common import *
from adm_text_envs.core import json_hash
from adm_text_envs.report import paired_interval


def aggregate(rows,expected=50):
    assert len({r['task_id'] for r in rows})==len(rows)
    terminal=[r for r in rows if r['status'] in TERMINAL]
    n=len(terminal);successes=sum(bool(r['success']) for r in terminal)
    assert n<=expected
    complete=n==expected
    steps=sum(r['steps'] for r in terminal);candidates=sum(r['candidate_count'] for r in terminal)
    return {'expected_episodes':expected,'finished_episodes':n,'successes':successes,
        'complete':complete,'success_rate':successes/expected if complete else None,
        'interim_successes_over_finished':successes/n if n else None,
        'possible_final_success_rate_bounds':[successes/expected,(successes+expected-n)/expected],
        'context_budget_failures':sum(r['status']=='context_exhausted' for r in terminal),
        'unresolved_infrastructure_errors':sum(r['status']=='infrastructure_error' for r in rows),
        'mean_native_reward':sum(r['reward'] for r in terminal)/expected if complete else None,
        'mean_steps':steps/n if n else None,'steps':steps,'candidate_count':candidates,
        'invalid_action_rate':sum(r['invalid_actions'] for r in terminal)/steps if steps else None,
        'candidate_truncation_rate':sum(r['truncated_candidates'] for r in terminal)/candidates if candidates else None,
        'selected_truncation_rate':sum(r['selected_truncated_actions'] for r in terminal)/steps if steps else None,
        'selector_fallbacks':sum(r['selector_fallbacks'] for r in terminal),
        'image_steps':sum(r['image_steps'] for r in terminal),
        'actor_seconds':sum(r['actor_seconds'] for r in terminal),
        'selector_seconds':sum(r['selector_seconds'] for r in terminal),
        'known_attributed_api_usd':sum(r['charged_usd'] for r in rows),
        'reached_step_limit':sum(r['reached_step_limit'] for r in terminal)}


def main():
    compute_only();study=verify();groups={};results=[];signature=digest(RUN/'study.json')
    for env in ENVS:
        for method in METHODS:
            rows=[]
            for record in study['tasks'][env]:
                path=RUN/'episodes'/env/method/(json_hash(record['task_id'])[:16]+'.summary.json')
                if path.exists():
                    row=read(path);assert row['manifest_sha256']==signature and row['task_id']==record['task_id']
                    rows.append(row)
            groups[env,method]=rows
            results.append({'environment':env,'method':method,**aggregate(rows,len(study['tasks'][env]))})
    for result in results:
        env,method=result['environment'],result['method'];baseline=groups[env,'greedy']
        if result['complete'] and len([x for x in baseline if x['status'] in TERMINAL])==len(study['tasks'][env]):
            result['success_vs_greedy']=paired_interval(baseline,groups[env,method])
            result['native_reward_vs_greedy']=paired_interval(baseline,groups[env,method],'reward')
        else:result['success_vs_greedy']=None
    report={'study_id':study['id'],'seed':42,'updated_at':time.time(),'complete':all(x['complete'] for x in results),
        'results':results,
        'note':('Official ALFWorld valid_unseen (134) and WebShop test (500).' if SCOPE=='official' else 'Reserved training-pilot tasks (50 per environment).')+' Native success. Context exhaustion counts as failure. Infrastructure errors remain unresolved coverage. Paired task bootstrap uses 10,000 resamples, seed 42. No additional execution seeds.'}
    save(RUN/'results.json',report)
    lines=['# Closed-loop selector success rates','',report['note'],'',
        '| Environment | Method | Finished / total | Successes | Final success rate | Difference vs Greedy [95% CI], pp |',
        '| --- | --- | --- | --- | --- | --- |']
    for r in results:
        sr=f"{r['success_rate']:.1%}" if r['complete'] else 'Pending'
        d=r['success_vs_greedy'];delta=f"{100*d['delta']:+.1f} [{100*d['ci95'][0]:+.1f}, {100*d['ci95'][1]:+.1f}]" if d else 'Pending'
        lines.append(f"| {r['environment']} | {LABELS[r['method']]} | {r['finished_episodes']} / {r['expected_episodes']} | {r['successes']} | {sr} | {delta} |")
    lines+=['','Partial successes are progress counts, not final estimates. The first five evaluation episodes are included in the final denominator. For official evaluation, separate deployment probes use reserved training-pilot tasks and are excluded.']
    (RUN/'results.md').write_text('\n'.join(lines)+'\n')
    print(json.dumps({'finished':sum(x['finished_episodes'] for x in results),'planned':sum(x['expected_episodes'] for x in results),'complete':report['complete']}),flush=True)


if __name__=='__main__':main()

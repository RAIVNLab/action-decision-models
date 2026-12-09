import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np


def paired_interval(base, treatment, metric="success", seed=42):
    # Collapse seeds within each task before bootstrapping; seeds are not independent tasks.
    a,b=defaultdict(dict),defaultdict(dict)
    for row in base:
        a[row["task_id"]][row["seed"]] = float(row[metric])
    for row in treatment:
        b[row["task_id"]][row["seed"]] = float(row[metric])
    ids=sorted(k for k in a.keys() & b.keys() if a[k].keys() == b[k].keys())
    if not ids:
        return None
    delta=np.array([np.mean(list(b[k].values()))-np.mean(list(a[k].values())) for k in ids])
    rng=np.random.default_rng(seed)
    samples=rng.choice(delta,(10000,len(delta)),replace=True).mean(axis=1)
    return {"paired_tasks":len(ids),"delta":float(delta.mean()),
            "ci95":[float(x) for x in np.quantile(samples,[.025,.975])]}


def build_report(path, expected_tasks=None, expected_seeds=None):
    groups=defaultdict(list); errors=[]
    for file in Path(path).rglob("*.summary.json"):
        row=json.loads(file.read_text())
        if row["status"] != "completed":
            errors.append(row); continue
        groups[(row["benchmark"],row["actor"],row["split"],row["strategy"])].append(row)
    results=[]
    for key,rows in sorted(groups.items()):
        base=groups.get((*key[:3],"greedy"),[])
        steps=sum(r['steps'] for r in rows)
        candidates=sum(r.get('candidate_count',0) for r in rows)
        coverage=defaultdict(set)
        for row in rows:
            coverage[row['task_id']].add(row['seed'])
        complete=(len(coverage)==expected_tasks and all(s==set(expected_seeds) for s in coverage.values())
                  if expected_tasks is not None and expected_seeds is not None else None)
        results.append({"benchmark":key[0],"actor":key[1],"split":key[2],"strategy":key[3],
            "episodes":len(rows),"task_count":len({r["task_id"] for r in rows}),
            "success_rate":float(np.mean([r["success"] for r in rows])),
            "mean_reward":float(np.mean([r["reward"] for r in rows])),
            "mean_steps":float(np.mean([r["steps"] for r in rows])),
            "charged_usd":sum(r["charged_usd"] for r in rows),
            "incremental_charged_usd":sum(r.get('incremental_charged_usd',r['charged_usd']) for r in rows),
            "reused_smoke_episodes":sum(bool(r.get('reused_from_smoke')) for r in rows),
            "invalid_action_rate":sum(r["invalid_actions"] for r in rows)/steps if steps else None,
            "candidate_truncation_rate":sum(r.get('truncated_candidates',0) for r in rows)/candidates if candidates else None,
            "selected_action_truncation_rate":sum(r.get('selected_truncated_actions',0) for r in rows)/steps if steps else None,
            "teacher_fallback_rate":sum(r.get('teacher_fallbacks',0) for r in rows)/steps if steps else None,
            "candidate_count":candidates,"image_steps":sum(r.get('image_steps',0) for r in rows),
            "max_images":max(r.get('max_images',0) for r in rows),
            "mean_episode_seconds":float(np.mean([r['wall_seconds'] for r in rows])),
            "step_limit_rate":float(np.mean([bool(r.get('reached_step_limit')) for r in rows])),
            "per_seed":{str(seed):{
                'episodes':sum(r['seed']==seed for r in rows),
                'success_rate':float(np.mean([r['success'] for r in rows if r['seed']==seed])),
                'mean_reward':float(np.mean([r['reward'] for r in rows if r['seed']==seed]))}
                for seed in sorted({r['seed'] for r in rows})},
            "seeds":sorted({r['seed'] for r in rows}),"expected_coverage_complete":complete,
            "success_vs_greedy":paired_interval(base,rows),
            "reward_vs_greedy":paired_interval(base,rows,"reward"),
            "paired_comparisons":{strategy:{metric:paired_interval(groups.get((*key[:3],strategy),[]),rows,metric)
                                            for metric in ('success','reward')}
                                  for strategy in ('greedy','sample','random5') if strategy!=key[3]}})
    history=[]
    for file in Path(path).rglob('infrastructure_events.jsonl'):
        import fcntl
        with file.open() as stream:
            fcntl.flock(stream,fcntl.LOCK_SH)
            history.extend(json.loads(line) for line in stream)
    return {"results":results,"infrastructure_errors":errors,"infrastructure_error_history":history,
            "expected_tasks_per_group":expected_tasks,"expected_seeds":expected_seeds,
            "note":"Pilot training reserve only; seeds averaged within paired tasks before 10,000 bootstrap draws. Incomplete groups are preliminary."}


def render_text(report):
    lines=[report['note'], '',
           'benchmark | actor | strategy | episodes | reused smoke | success | reward | steps | invalid | candidate truncation | selected truncation | attributed USD | incremental USD']
    for row in report['results']:
        pct=lambda value: 'NA' if value is None else f'{100*value:.2f}%'
        lines.append(' | '.join([row['benchmark'],row['actor'],row['strategy'],str(row['episodes']),
            str(row['reused_smoke_episodes']),
            pct(row['success_rate']),f"{row['mean_reward']:.4f}",f"{row['mean_steps']:.2f}",
            pct(row['invalid_action_rate']),pct(row['candidate_truncation_rate']),
            pct(row['selected_action_truncation_rate']),f"{row['charged_usd']:.4f}",
            f"{row['incremental_charged_usd']:.4f}"]))
        if row['strategy']=='gpt5':
            for base,metrics in row['paired_comparisons'].items():
                for metric,result in metrics.items():
                    if result:
                        lines.append(f"  vs {base}, {metric}: delta={result['delta']:.4f}; "
                                     f"95% CI={result['ci95']}; paired tasks={result['paired_tasks']}")
    lines += ['',f"Current infrastructure errors: {len(report['infrastructure_errors'])}",
              f"Recorded infrastructure errors including recovered attempts: {len(report['infrastructure_error_history'])}"]
    lines += ['Audited seed-42 smoke is a subset of the pilot, not additional episodes. '
              'Attributed USD includes reused episode costs; incremental USD excludes costs already paid during smoke. '
              'Do not add smoke and pilot attributed costs; the global API ledger counts each billed call once.']
    return '\n'.join(lines)+'\n'


def main():
    p=argparse.ArgumentParser()
    p.add_argument("path", type=Path)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument('--expected-tasks',type=int)
    p.add_argument('--expected-seeds',nargs='+',type=int)
    args=p.parse_args()
    report=build_report(args.path,args.expected_tasks,args.expected_seeds)
    args.output.write_text(json.dumps(report,indent=2))
    args.output.with_suffix('.txt').write_text(render_text(report))
    print(json.dumps(report['results'],indent=2))


if __name__ == "__main__":
    main()

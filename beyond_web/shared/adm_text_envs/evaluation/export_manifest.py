"""Enumerate complete official splits on CPU; do not choose tasks by outcomes."""
import argparse
from common import *
from adm_text_envs.core import json_hash
from adm_text_envs.environments import alf_task_manifest,make_environment


def main():
    p=argparse.ArgumentParser();p.add_argument('environment',choices=ENVS);args=p.parse_args()
    compute_only();assert SCOPE=='official';check_freeze()
    if args.environment=='alfworld_text':
        rows=alf_task_manifest(ROOT,args.environment,'valid_unseen',42)
        assert len(rows)==134 and len({x['task_id'] for x in rows})==134
        source={'split':'valid_unseen','official_loader_games':len(rows)}
    else:
        env=make_environment('webshop',ROOT,ASSETS,30)
        try:
            rows=env.manifest('test')
            assert len(rows)==500 and [x['index'] for x in rows]==list(range(500))
            source={'split':'test','indices':[0,499],'full_catalog':True,'human_goals':True,
                    'ordered_goals_sha256':json_hash(env.env.server.goals)}
        finally:env.close()
    save(RUN/'preparation'/(args.environment+'-tasks.json'),rows)
    save(RUN/'preparation'/(args.environment+'-source.json'),source)
    print({'environment':args.environment,'tasks':len(rows),'source':source},flush=True)


if __name__=='__main__':main()

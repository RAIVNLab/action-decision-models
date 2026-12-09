"""Release entry points; no GPU job or paid API request is started implicitly."""
import argparse,importlib.util,json,os,subprocess,sys
from pathlib import Path
from . import runtime

def doctor(cluster=False):
    checks={};lock=json.loads((runtime.ROOT/'configs/vendor.lock.json').read_text())
    for name,record in lock.items():
        if not cluster and record['profile']!='cpu':continue
        path=runtime.ROOT/'vendor'/name
        check={'path':str(path),'present':(path/'.git').exists(),'expected_commit':record['commit']}
        if check['present']:
            check['actual_commit']=subprocess.check_output(['git','-C',str(path),'rev-parse','HEAD'],text=True).strip()
        check['ok']=check.get('actual_commit')==record['commit'];checks[name]=check
    if all(c['ok'] for c in checks.values()):
        from . import reference  # Verifies the two upstream rendering file hashes.
        checks['renderer_hashes']={'ok':True,'protocol':reference.PROTOCOL}
    for module in ('requests','yaml','PIL','numpy','bs4'):
        checks['python:'+module]={'ok':importlib.util.find_spec(module) is not None}
    if cluster:
        for name,path in {'model':Path(runtime.QWEN35_MODEL),'container':Path(runtime.CONTAINER),
                          'alfworld_data':runtime.ASSETS/'data/alfworld',
                          'webshop_data':runtime.ASSETS/'data/webshop',
                          'cpu_python':runtime.ASSETS/'env/bin/python',
                          'webshop_python':runtime.ASSETS/'webshop-env/bin/python',
                          'training_python':runtime.ASSETS/'train-env/bin/python'}.items():
            checks[name]={'path':str(path),'ok':path.exists()}
        checks['billing_account']={'ok':bool(os.environ.get('ADM_SLURM_ACCOUNT'))}
    report={'passed':all(c['ok'] for c in checks.values()),'checks':checks,
            'scope':'cluster asset existence (not native replay)' if cluster else 'CPU code and pinned dependencies',
            'historical_data_bundle':'External; see README.md. Source locks are never bypassed.'}
    print(json.dumps(report,indent=2));return 0 if report['passed'] else 1

def main():
    parser=argparse.ArgumentParser(description=__doc__);sub=parser.add_subparsers(dest='command',required=True)
    p=sub.add_parser('doctor');p.add_argument('--cluster',action='store_true')
    p=sub.add_parser('submit',help='Submit an explicit script with configured account and partition');p.add_argument('script',type=Path);p.add_argument('args',nargs=argparse.REMAINDER)
    args=parser.parse_args()
    if args.command=='doctor':raise SystemExit(doctor(args.cluster))
    if args.command=='submit':
        if not args.script.is_file():parser.error('script does not exist')
        command=['sbatch',*runtime.slurm_account_args(),*runtime.slurm_partition_args(),str(args.script.resolve()),*args.args]
        raise SystemExit(subprocess.run(command,cwd=runtime.ROOT,env=dict(os.environ,ADM_ROOT=str(runtime.ROOT))).returncode)
if __name__=='__main__':main()

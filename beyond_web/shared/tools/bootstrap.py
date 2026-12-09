"""Fetch exact upstream commits sequentially; never overwrite an existing checkout."""
import argparse,json,os,subprocess
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--profile',choices=['cpu','full'],default='cpu')
    args=parser.parse_args();lock=json.loads((ROOT/'configs/vendor.lock.json').read_text())
    env=dict(os.environ,GIT_TERMINAL_PROMPT='0')
    for name,record in lock.items():
        if args.profile=='cpu' and record['profile']!='cpu':continue
        path=ROOT/'vendor'/name
        if path.exists():
            if not (path/'.git').exists():raise RuntimeError(f'{path} is not a pinned Git checkout; move it aside explicitly')
            head=subprocess.check_output(['git','-C',str(path),'rev-parse','HEAD'],text=True).strip()
            if head!=record['commit']:raise RuntimeError(f'{name}: unexpected existing revision {head}; no overwrite performed')
            print(f'{name}: pinned checkout already present',flush=True);continue
        path.mkdir(parents=True)
        subprocess.run(['git','init','--quiet',str(path)],check=True,env=env)
        subprocess.run(['git','-C',str(path),'remote','add','origin',record['url']],check=True,env=env)
        subprocess.run(['git','-C',str(path),'-c','protocol.version=2','fetch','--quiet','--depth=1','origin',record['commit']],check=True,env=env)
        subprocess.run(['git','-C',str(path),'checkout','--quiet','--detach',record['commit']],check=True,env=env)
        print(f'{name}: {record["commit"]}',flush=True)
    print('Pinned dependencies ready. Model weights and benchmark data were not downloaded.')
if __name__=='__main__':main()

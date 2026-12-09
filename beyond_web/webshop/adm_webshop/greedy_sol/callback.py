"""CPU callback: aggregate, stop unknown errors, resume only explicit exit 75."""
import argparse
import subprocess
from paired import *
from report import main as report
from controller import launch


def main():
    p=argparse.ArgumentParser()
    p.add_argument('method',choices=METHODS)
    p.add_argument('job_id')
    p.add_argument('resumes',type=int)
    args=p.parse_args()
    verify()
    assert not os.environ.get('CUDA_VISIBLE_DEVICES')
    report()
    receipt=read(RUN/'jobs'/args.job_id/'execution.json')
    accounting=subprocess.run(['sacct','-X','-n','-P','-j',args.job_id,
                              '--format=State,ExitCode'],capture_output=True,text=True,check=True).stdout.strip()
    status={'job_id':args.job_id,'method':args.method,'at':time.time(),
            'execution':receipt,'accounting':accounting}
    if receipt.get('status')=='complete' and receipt.get('exit_code')==0:
        status['action']='complete'
    elif receipt.get('status')=='paused' and receipt.get('exit_code')==75 and args.resumes<2:
        assert 'FAILED|75:0' in accounting
        status['action']='resume'
        status['next']=launch(args.method,args.resumes+1)
    else:
        status['action']='blocked_for_review'
    save(RUN/'callbacks'/(args.job_id+'.json'),status)
    print(json.dumps(status),flush=True)

if __name__=='__main__':
    main()

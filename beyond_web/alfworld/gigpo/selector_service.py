"""Local selectors; actor history and captured generation token IDs stay intact."""
from alf_common import *
from http.server import BaseHTTPRequestHandler,HTTPServer
import argparse
import traceback

class Selector:
    def __init__(self,method):
        import torch
        from transformers import AutoTokenizer,AutoProcessor,AutoModelForCausalLM,Qwen3_5ForConditionalGeneration
        self.t=torch;self.method=method;verify()
        torch.set_num_threads(int(os.environ.get('SLURM_CPUS_PER_TASK','1')));torch.manual_seed(42)
        self.mode=os.environ.get('GIG_MODE','research');self.folder=RUN/self.mode/'alfworld_text'
        verify_prepared(self.mode)
        receipt=read(self.folder/'sft-result.json');assert receipt['passed']
        assert digest(self.folder/'sft-adapter/adapter_model.safetensors')==receipt['adapter_sha256']
        from peft import PeftModel
        self.processor=AutoProcessor.from_pretrained(MODEL)
        model=Qwen3_5ForConditionalGeneration.from_pretrained(MODEL,dtype=torch.bfloat16,attn_implementation='sdpa',device_map={'':'cuda'})
        self.model=PeftModel.from_pretrained(model,str(self.folder/'sft-adapter')).eval().requires_grad_(False)

    def adm_messages(self,messages):
        t=self.t
        encoded=self.processor.tokenizer.apply_chat_template(messages,tokenize=True,add_generation_prompt=True,enable_thinking=False,return_dict=True,return_tensors='pt')
        length=encoded['input_ids'].shape[1]
        assert length+32<=262144, 'Selector context exhausted'
        with t.inference_mode():out=self.model.generate(**{k:v.cuda() for k,v in encoded.items()},max_new_tokens=32,do_sample=False)
        text=self.processor.tokenizer.decode(out[0,length:],skip_special_tokens=True)
        try:pick=integration.parse_selection(text,5)
        except (ValueError,TypeError,KeyError):pick=None
        return pick,{'text':text,'input_tokens':length,'output_tokens':out.shape[1]-length}

    def select(self,row):
        start=time.monotonic();assert len(row['candidates'])==5 and not row['observation']['images']
        messages=selection_messages(Observation(**row['observation']),row['history'],row['candidates'])
        pick,meta=self.adm_messages(messages)
        return {'choice':pick,'meta':{**meta,'fallback':pick is None,'charged_usd':0,'latency_seconds':time.monotonic()-start,'method':self.method}}

    def parity_and_development(self):
        panels={p['id']:p for p in read(self.folder/'dataset/panels.json')}
        expected={p['id']:p for p in read(self.folder/'sft-result.json')['predictions']}
        path=RUN/self.mode/'development-arm-predictions.json'
        rows=read(path) if path.exists() else [];done={r['id'] for r in rows}
        for r in read(self.folder/'dataset/records.json'):
            if r['partition']!='development' or r['id'] in done:continue
            assert not r['sft']['images']
            pick,meta=self.adm_messages(r['sft']['messages'][:-1]);p=panels[r['id']]
            if r['id'] in expected:assert pick==expected[r['id']]['picked_index']
            rows.append({'id':r['id'],'pick':pick,'strict':pick is not None and pick+1==p['teacher_selection'],
                'equivalent':pick is not None and p['equivalence_target'][pick]>0,**meta})
            if len(rows)%10==0:save(path,rows);print('Development ADM',len(rows),flush=True)
        save(path,rows);assert len(rows)==(4 if self.mode=='validation' else 410)
        result={'passed':True,'reload_predictions_parity':True,'development_states':len(rows),
            'development':{'strict_agreement':sum(r['strict'] for r in rows)/len(rows),'equivalent_agreement':sum(r['equivalent'] for r in rows)/len(rows),'valid_index_fraction':sum(r['pick'] is not None for r in rows)/len(rows)}}
        save(RUN/self.mode/'deployment-parity.json',result);return result

def main():
    p=argparse.ArgumentParser();p.add_argument('--method',choices=['arm5'],required=True);p.add_argument('--port',type=int,required=True)
    args=p.parse_args();compute_only();selector=Selector(args.method)
    if not (RUN/selector.mode/'deployment-parity.json').exists():selector.parity_and_development()
    class Handler(BaseHTTPRequestHandler):
        def log_message(self,*a):pass
        def response(self,status,value):
            raw=json.dumps(value).encode();self.send_response(status);self.send_header('Content-Type','application/json');self.send_header('Content-Length',str(len(raw)));self.end_headers();self.wfile.write(raw)
        def do_GET(self):self.response(200,{'data':[{'id':'local-selector'}]})
        def do_POST(self):
            try:self.response(200,selector.select(json.loads(self.rfile.read(int(self.headers['Content-Length'])))))
            except Exception as exc:traceback.print_exc();self.response(500,{'error_type':type(exc).__name__})
    HTTPServer(('127.0.0.1',args.port),Handler).serve_forever()
if __name__=='__main__':main()

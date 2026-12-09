"""Loopback-only HF selector, co-located with the frozen vLLM actor."""
from adm_text_envs.runtime import resolve_path
import argparse
from http.server import BaseHTTPRequestHandler, HTTPServer
import json
import time
import traceback
from common import *


def source_row(panel):
    """The collected trajectory step a development panel was built from."""
    for line in Path(panel['source']['trajectory']).read_text().splitlines():
        row = json.loads(line)
        if row['step'] == panel['source']['step']:
            return row
    raise ValueError('Missing source step')


class Selector:
    def __init__(self,env,method):
        import torch
        from transformers import AutoProcessor,Qwen3_5ForConditionalGeneration
        from peft import PeftModel
        self.torch=torch;self.env=env;self.method=method;self.study=verify()
        torch.set_num_threads(int(os.environ.get('SLURM_CPUS_PER_TASK','1')))
        torch.manual_seed(42)
        self.processor=AutoProcessor.from_pretrained(resolve_path('${ADM_QWEN35_MODEL}'))
        model=Qwen3_5ForConditionalGeneration.from_pretrained(resolve_path('${ADM_QWEN35_MODEL}'),dtype=torch.bfloat16,
            attn_implementation='sdpa',device_map={'':'cuda'}).eval().requires_grad_(False)
        assert method=='arm5';record=self.study['checkpoints'][env]['sft']
        assert digest(record['path'])==record['sha256']
        model=PeftModel.from_pretrained(model,str(Path(record['path']).parent)).eval()
        self.model=model

    def select(self,row):
        from adm_text_envs.core import Observation,json_hash
        from adm_text_envs.reference import selection_messages,integration
        t=self.torch;started=time.monotonic();obs=Observation(**row['observation'])
        assert len(row['candidates'])==5
        messages=selection_messages(obs,row['history'],row['candidates'])
        converted=[]
        for message in messages:
            if isinstance(message['content'],str):converted.append(message);continue
            images=iter(obs.images);blocks=[]
            for block in message['content']:
                blocks.append({'type':'image','image':next(images)} if block['type']=='image_url' else block)
            converted.append({'role':message['role'],'content':blocks})
        renderer=self.processor if obs.images else self.processor.tokenizer
        encoded=renderer.apply_chat_template(converted,tokenize=True,add_generation_prompt=True,enable_thinking=False,
            return_dict=True,return_tensors='pt',**({'processor_kwargs':{'min_pixels':65536,'max_pixels':262144}} if obs.images else {}))
        length=encoded['input_ids'].shape[1]
        if length+32>262144:
            return {'context_exhausted':{'component':'selector','input_tokens':length,'requested_output_tokens':32,'max_model_len':262144}}
        with t.inference_mode():
            out=self.model.generate(**{k:v.cuda() for k,v in encoded.items()},max_new_tokens=32,do_sample=False)
        text=self.processor.tokenizer.decode(out[0,length:],skip_special_tokens=True)
        try:index=integration.parse_selection(text,5);fallback=False
        except (ValueError,TypeError,KeyError):index=0;fallback=True
        extra={'text':text,'input_tokens':length,'output_tokens':int(out.shape[1]-length),
               'native_image_count':len(obs.images),'enable_thinking':False,'max_new_tokens':32}
        valid_choice(index,row['candidates'])
        return {'choice':index,'meta':{**extra,'fallback':fallback,'charged_usd':0,
                    'latency_seconds':time.monotonic()-started,'method':self.method}}

    def parity(self):
        """Use frozen development inputs only; no pilot selection labels are read."""
        from adm_text_envs.core import Observation
        t=self.torch;folder=TRAIN/'research'/self.env
        panels=read(folder/'dataset/panels.json')
        checks=[]
        expected=read(folder/'sft-result.json')['predictions']
        for prediction in expected:
            panel=next(p for p in panels if p['id']==prediction['id']);row=source_row(panel)
            actual=self.select(row)
            assert actual['choice']==prediction['picked_index'] and not actual['meta']['fallback']
            checks.append({'id':panel['id'],'images':len(panel['images']),'selection_parity':True})
        return {'passed':True,'environment':self.env,'method':self.method,'checks':checks}


def main():
    p=argparse.ArgumentParser();p.add_argument('--environment',choices=ENVS,required=True)
    p.add_argument('--method',choices=['arm5'],required=True);p.add_argument('--port',type=int,required=True)
    p.add_argument('--logs',type=Path,required=True);p.add_argument('--parity-only',action='store_true')
    args=p.parse_args();compute_only();selector=Selector(args.environment,args.method)
    if args.parity_only:
        save(args.logs/'parity.json',selector.parity());return
    parity_path=RUN/'deployment-parity'/(args.environment+'-'+args.method+'.json')
    if not parity_path.exists():save(parity_path,selector.parity())
    assert read(parity_path)['passed']
    class Handler(BaseHTTPRequestHandler):
        def log_message(self,*_):pass
        def response(self,status,value):
            raw=json.dumps(value).encode();self.send_response(status)
            self.send_header('Content-Type','application/json');self.send_header('Content-Length',str(len(raw)))
            self.end_headers();self.wfile.write(raw)
        def do_GET(self):self.response(200,{'data':[{'id':'local-selector'}]})
        def do_POST(self):
            try:
                request=json.loads(self.rfile.read(int(self.headers['Content-Length'])))
                self.response(200,selector.select(request))
            except Exception as exc:
                traceback.print_exc();self.response(500,{'error_type':type(exc).__name__})
    HTTPServer(('127.0.0.1',args.port),Handler).serve_forever()


if __name__=='__main__':main()

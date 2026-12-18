
import argparse, os, time, json, pathlib as P, socket, subprocess as S, statistics as st, urllib.request as U, re, sys
ap=argparse.ArgumentParser()
for x in ('llama','ik','gguf','prompts','output'):ap.add_argument('--'+x,type=P.Path,required=True)
ap.add_argument('--checkpoint',default='openbmb/MiniCPM5-1B')
ap.add_argument('--revision',default=None)
ap.add_argument('--worker',choices=['native','torch'])
a=ap.parse_args()
a.output.mkdir(parents=True,exist_ok=True)
prompts=json.loads(a.prompts.read_text())
def log(*xs):print(*xs,flush=True)
def rss(pid):
 for line in P.Path(f'/proc/{pid}/status').read_text().splitlines():
  if line.startswith('VmHWM:'):return round(int(line.split()[1])/1024,2)
def req(url,body):
 h=U.Request(url,data=json.dumps(body).encode(),headers={'Content-Type':'application/json'})
 return U.urlopen(h,timeout=60)
N=48
if a.worker=='torch':
 import torch,transformers
 from transformers import AutoTokenizer,AutoModelForCausalLM
 torch.set_num_threads(2);torch.set_num_interop_threads(1)
 start=time.perf_counter()
 tok=AutoTokenizer.from_pretrained(a.checkpoint,revision=a.revision)
 model=AutoModelForCausalLM.from_pretrained(a.checkpoint,revision=a.revision,dtype=torch.float32).eval().to('cpu')
 ready=time.perf_counter()-start
 prompts_ids={k:tok.apply_chat_template([{'role':'user','content':v}],tokenize=True,add_generation_prompt=True,enable_thinking=False) for k,v in prompts.items()}
 # Chat template output types differ by Transformers version.
 for k,v in tuple(prompts_ids.items()):
  if not isinstance(v,list):prompts_ids[k]=v['input_ids']
  if prompts_ids[k] and isinstance(prompts_ids[k][0],list):prompts_ids[k]=prompts_ids[k][0]
 (a.output/'matched_token_ids.json').write_text(json.dumps(prompts_ids,indent=2))
 class Clock:
  def __init__(self):self.calls=0;self.t=None
  def put(self,val):
   self.calls+=1
   if self.calls==2:self.t=time.perf_counter()
  def end(self):pass
 @torch.inference_mode()
 def go(ids,n):
  x=torch.tensor([ids],dtype=torch.long)
  clock=Clock()
  t=time.perf_counter()
  y=model.generate(input_ids=x,attention_mask=torch.ones_like(x),do_sample=False,use_cache=True,max_new_tokens=n,streamer=clock,pad_token_id=tok.pad_token_id or tok.eos_token_id,temperature=None,top_p=None,top_k=None)
  end=time.perf_counter()
  out=y[0,len(ids):].tolist()
  assert clock.t is not None and out,(len(ids),clock.calls)
  return {'tokens':len(out),'text':tok.decode(out,skip_special_tokens=True),'wall_s':end-t,'ttft_s':clock.t-t,'generation_tps':(len(out)-1)/(end-clock.t) if len(out)>1 else None,'prompt_tokens':len(ids),'rss_hwm_mib':rss(os.getpid())}
 go(prompts_ids['email'],3)
 out={'startup_s':ready,'backend':'Transformers + PyTorch CPU','dtype':str(next(model.parameters()).dtype),'torch':torch.__version__,'transformers':transformers.__version__,'runs':{}}
 for i in range(2):
  for k in list(prompts)[::1 if i==0 else -1]:
   v=go(prompts_ids[k],N);out['runs'].setdefault(k,[]).append(v)
   log('BASE_ROW','transformers-fp32',i,k,round(v['generation_tps'] or 0,2),round(v['wall_s'],2),v['tokens'],v['rss_hwm_mib'])
   (a.output/'transformers-fp32.json').write_text(json.dumps(out,indent=2,ensure_ascii=False))
 sys.exit(0)
def native(mode,binary,ids):
 binary=binary.resolve();e={**os.environ,'LD_LIBRARY_PATH':str(binary.parent)}
 e.pop('LD_PRELOAD',None)
 h=S.run([str(binary),'--help'],capture_output=True,text=True,timeout=10,env=e)
 help_=h.stdout+h.stderr
 ver=S.run([str(binary),'--version'],capture_output=True,text=True,timeout=10,env=e)
 version=[l.strip() for l in (ver.stdout+'\n'+ver.stderr).splitlines() if 'version:' in l or 'build:' in l]
 assert help_ and binary.exists()
 with socket.socket() as sk:
  sk.bind(('127.0.0.1',0));port=sk.getsockname()[1]
 url=f'http://127.0.0.1:{port}'
 args=[str(binary),'-m',str(a.gguf.resolve()),'-ngl','0','-t','2','-tb','2','-c','512','-np','1','--host','127.0.0.1','--port',str(port)]
 if '--spec-type' in help_:args+=['--spec-type','none']
 fa=next((l for l in help_.splitlines() if '--flash-attn' in l),'')
 if 'off' in fa:args+=['-fa','off']
 elif '--no-flash-attn' in help_:args+=['--no-flash-attn']
 if mode=='ik-rtr':args+=['-rtr']
 lp=a.output/(mode+'.log')
 with lp.open('w') as fd:
  t0=time.perf_counter();p=S.Popen(args,env=e,stdout=fd,stderr=S.STDOUT)
  try:
   for _ in range(400):
    try:
     with U.urlopen(url+'/health',timeout=.5) as z:
      if z.status==200 and json.load(z).get('status')=='ok':break
    except Exception:
     if p.poll() is not None:raise RuntimeError(lp.read_text(errors='replace')[-3000:])
     time.sleep(.05)
   else:raise RuntimeError('health timeout')
   ready=time.perf_counter()-t0
   def go(ids,n):
    body={'prompt':ids,'n_predict':n,'temperature':0,'top_k':1,'seed':7,'cache_prompt':False,'ignore_eos':False,'repeat_penalty':1.0,'stream':True}
    t=time.perf_counter();first=None;m=None;txt=[]
    with req(url+'/completion',body) as f:
     for line in f:
      if not line.startswith(b'data:'):continue
      x=line[5:].strip()
      if x==b'[DONE]':break
      z=json.loads(x)
      if not z.get('stop'):
       if first is None:first=time.perf_counter()
       txt.append(z.get('content',''))
      if z.get('timings'):m=z['timings']
    end=time.perf_counter()
    assert m is not None,m
    cnt=m['predicted_n'];assert cnt>0
    return {'tokens':cnt,'text':''.join(txt),'wall_s':end-t,'ttft_s':first-t if first is not None else None,'generation_tps':(cnt-1)*1000/m['predicted_ms'] if cnt>1 and m['predicted_ms'] else None,'prompt_tokens':m['prompt_n'],'rss_hwm_mib':rss(p.pid),'timings':m}
   go(ids['email'],3)
   out={'startup_s':ready,'backend':mode,'dtype':'Q4_K_M GGUF','version':version,'flags':[x for x in args[3:] if x not in (str(port),'127.0.0.1')],'runs':{}}
   for i in range(2):
    for k in list(prompts)[::1 if i==0 else -1]:
     v=go(ids[k],N);out['runs'].setdefault(k,[]).append(v)
     log('BASE_ROW',mode,i,k,round(v['generation_tps'] or 0,2),round(v['wall_s'],2),v['tokens'],v['rss_hwm_mib'])
  finally:
   if p.poll() is None:
    p.send_signal(2)
    try:p.wait(timeout=5)
    except S.TimeoutExpired:p.kill();p.wait()
 (a.output/(mode+'.json')).write_text(json.dumps(out,indent=2,ensure_ascii=False))
 return out
if a.worker=='native':
 ids=json.loads((a.output/'matched_token_ids.json').read_text())
 native('upstream-llama',a.llama,ids); native('ik-rtr',a.ik,ids);sys.exit(0)
opts=[]
for k in ('llama','ik','gguf','prompts','output','checkpoint','revision'):
 if getattr(a,k) is not None:opts+=['--'+k,str(getattr(a,k))]
e={**os.environ,'CUDA_VISIBLE_DEVICES':'','OMP_NUM_THREADS':'2','MKL_NUM_THREADS':'2','OMP_WAIT_POLICY':'passive','OPENBLAS_NUM_THREADS':'1'}
for worker in ('torch','native'):
 S.run([sys.executable,__file__,'--worker',worker,*opts],env=e,check=True,stderr=S.STDOUT)
v={m:json.loads((a.output/(m+'.json')).read_text()) for m in ('transformers-fp32','upstream-llama','ik-rtr')}
def median(vals):
 good=[n for n in vals if n is not None]
 return round(st.median(good),3) if good else None
out={}
for k,x in v.items():
 rr=x['runs']
 cases={p:{'decode_tps':median([r['generation_tps'] for r in z]),'wall_s':median([r['wall_s'] for r in z]),'new_tokens':[r['tokens'] for r in z]} for p,z in rr.items()}
 out[k]={'version':x.get('version',{'torch':x.get('torch'),'transformers':x.get('transformers')}),'dtype':x['dtype'],'median_decode_tps':median([z['decode_tps'] for z in cases.values()]),'median_wall_s':median([z['wall_s'] for z in cases.values()]),'peak_rss_mib':max(r['rss_hwm_mib'] for z in rr.values() for r in z),'cases':cases}
(a.output/'summary.json').write_text(json.dumps(out,indent=2))
log('BASELINE_DONE',json.dumps(out))

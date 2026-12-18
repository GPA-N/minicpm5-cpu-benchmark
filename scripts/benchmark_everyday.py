
import pathlib as P, subprocess as S, time, os, json, socket, urllib.request as U, urllib.error as E, statistics as st
import argparse
ap=argparse.ArgumentParser()
ap.add_argument('--binary',type=P.Path,required=True)
ap.add_argument('--model',type=P.Path,required=True)
ap.add_argument('--output',type=P.Path,default=P.Path('benchmark-results'))
opts=ap.parse_args()
binary=opts.binary.resolve(); w=opts.output.resolve(); w.mkdir(parents=True,exist_ok=True)
model=opts.model.resolve()
prompts={
 'email':'Write a short email asking my professor for a two-day extension. I underestimated the work, and the deadline is tomorrow. Be honest and do not invent an excuse.',
 'explain':'Why does a metal spoon feel colder than a wooden spoon if both have been on the same kitchen counter for hours? Explain in four plain sentences.',
 'plan':'I have three hours before guests arrive. I need to tidy the apartment, shop for snacks, and make a simple dessert. Give me a realistic plan with 20 minutes of buffer.',
 'summary':'Summarize this team note in two bullets: The Thursday demo moved to Friday at 2 p.m. because search indexing is delayed. Priya will rerun the index tonight. No new features go in before the demo.',
 'indo':'Jelaskan dengan bahasa sederhana bedanya BFS dan DFS untuk mahasiswa semester satu. Pakai satu analogi dan jangan tulis kode.',
 'rewrite':'Rewrite this feedback so it is direct without being harsh: You sent the report late and the numbers do not match. I need the corrected figures before the next meeting.',
 'code':'Give me a short Python function that returns the first duplicate in a list, or None if all values are unique. Preserve the original order.',
 'tradeoff':'I study better in the morning but my group can only meet at night. Suggest a fair compromise I can bring to them, and one way to try it for a week.'
}
configs={'stock':'none','qkv':'none','ngram4':'ngram-simple:n_max=4,n_min=1,ngram_size_n=4,ngram_size_m=4'}
env={**os.environ,'LD_LIBRARY_PATH':str(binary.parent),'CUDA_VISIBLE_DEVICES':'','OMP_WAIT_POLICY':'passive'}
env.pop('LD_PRELOAD',None)
def send(url,body):
 q=U.Request(url,data=json.dumps(body).encode(),headers={'Content-Type':'application/json'})
 with U.urlopen(q,timeout=55) as f:return json.load(f)
def sample(url,ids,n):
 body={'prompt':ids,'n_predict':n,'temperature':0,'top_k':1,'seed':7,'return_tokens':True,'cache_prompt':False,'ignore_eos':False,'repeat_penalty':1.0}
 t=time.perf_counter();y=send(url+'/completion',body); wall=time.perf_counter()-t
 ts=y['timings']
 count=ts['predicted_n']; assert count>=1,(ts,y.get('content'))
 return {'text':y['content'],'decode':(count-1)*1000/ts['predicted_ms'] if count>1 else None,'wall':wall,'timings':ts,'token_ids':y.get('tokens')}
def boot(mode,rep):
 with socket.socket() as q:
  q.bind(('127.0.0.1',0));port=q.getsockname()[1]
 url=f'http://127.0.0.1:{port}'
 args=[str(binary),'-m',str(model),'-ngl','0','-t','2','-tb','2','-c','512','-np','1','--host','127.0.0.1','--port',str(port),'-rtr','-fa','off','--spec-type',configs[mode]]
 if mode=='qkv':args+=['--merge-qkv']
 lp=w/f'daily_{mode}_{rep}.log'; rows={}
 with lp.open('w') as f:
  p=S.Popen(args,env=env,stdout=f,stderr=S.STDOUT)
  try:
   for _ in range(500):
    try:
     with U.urlopen(url+'/health',timeout=.5) as h:
      if h.status==200 and json.load(h).get('status')=='ok':break
    except Exception:
     if p.poll() is not None:raise RuntimeError(lp.read_text(errors='replace')[-2000:])
     time.sleep(.04)
   else:raise RuntimeError('health timeout')
   renderer='native chat template'
   def prepare(s):
    nonlocal renderer
    if renderer=='native chat template':
     try:
      out=send(url+'/apply-template',{'messages':[{'role':'user','content':s}],'add_generation_prompt':True,'chat_template_kwargs':{'enable_thinking':False}})
      if not out.get('prompt'):raise ValueError(repr(out)[:200])
      return out['prompt']
     except (E.HTTPError,ValueError) as ex:
      if isinstance(ex,E.HTTPError) and ex.code not in (400,404,405,500,501):raise
      renderer='plain user and assistant labels'
    return 'User: '+s+'\nAssistant:'
   sample(url,prepare('Say hello in a single word.'),4)
   for k in list(prompts)[::1 if rep==0 else -1]:
    x=sample(url,prepare(prompts[k]),48);rows[k]=x
    print('DAILY_ROW',mode,rep,k,round(x['decode'] or 0,2),round(x['wall'],2),x['timings']['predicted_n'],x['timings'].get('draft_n',0),x['timings'].get('draft_n_accepted',0),flush=True)
  finally:
   if p.poll() is None:
    p.send_signal(2)
    try:p.wait(timeout=6)
    except S.TimeoutExpired:p.kill();p.wait()
 return {'mode':mode,'rep':rep,'renderer':renderer,'rows':rows}
report={'prompts':prompts,'orders':[('stock',0),('ngram4',0),('ngram4',1),('stock',1),('qkv',0),('qkv',1)],'runs':[]}
for mode,rep in report['orders']:
 report['runs'].append(boot(mode,rep))
 (w/'everyday_verify_runs.json').write_text(json.dumps(report,indent=2,ensure_ascii=False))
out={'renderer':list({x['renderer'] for x in report['runs']}),'results':{}}
for mode in configs:
 rr=[x['rows'] for x in report['runs'] if x['mode']==mode]
 bb=[x['rows'] for x in report['runs'] if x['mode']=='stock']
 pairs={}
 for k in prompts:
  v=[x[k] for x in rr]
  pairs[k]={'decode':round(st.median([x['decode'] for x in v if x['decode'] is not None]),3) if any(x['decode'] is not None for x in v) else None,'wall':round(st.median(x['wall'] for x in v),3),'draft':sum(x['timings'].get('draft_n',0) for x in v),'accepted':sum(x['timings'].get('draft_n_accepted',0) for x in v),'matches':sum(x['text']==z[k]['text'] for x,z in zip(v,bb)),'tokens':[x['timings']['predicted_n'] for x in v]}
 out['results'][mode]={'cases':pairs,'median_decode':round(st.median(x['decode'] for x in pairs.values() if x['decode'] is not None),3),'median_wall':round(st.median(x['wall'] for x in pairs.values()),3),'match_text':sum(x['matches'] for x in pairs.values()),'active_requests':sum(x['timings'].get('draft_n',0)>0 for rows in rr for x in rows.values())}
(w/'everyday_verify_summary.json').write_text(json.dumps(out,indent=2))
print('DAILY_DONE',json.dumps(out),flush=True)

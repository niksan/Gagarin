import os,subprocess,sys,json,time,urllib.request,urllib.error,socket,tempfile
from pathlib import Path
if len(sys.argv)!=4:
    sys.exit("Usage: benchmark.py <Strata-Niksan folder> <capacity> <folder with target and draft GGUF>")
work=Path(tempfile.mkdtemp(prefix='strata-bench-'))
print('Logs:',work)
s=Path(sys.argv[1]).resolve()
c=s/'control'
w=Path(sys.argv[3]).resolve()
sys.path.insert(0,str(c))
from strata_control import shape_engine, engine_component
packages=shape_engine.installed('glimmer')
package=next(p for p in reversed(packages) if (p.root/'strata-glimmer.exe').exists() and p.backend=='cuda')
engine_component.verify(package,full=True)
exe=package.root/'strata-glimmer.exe'
(work/'tok').mkdir()
subprocess.run([str(exe),'--export-tokenizer',str(w/'Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_S.gguf'),str(work/'tok')],check=True)
os.environ.update({'STRATA_HOME':str(work/'dryrun'), 'STRATA_DATA_DIR':str(work/'dryrun'), 'STRATA_MODELS_DIR':str(w),'STRATA_COMPONENTS_DIR':str(work/'dryrun/components'),'PYTHONUTF8':'1','PYTHONDONTWRITEBYTECODE':'1'})
(work/'dryrun').mkdir(exist_ok=True)
sys.path.insert(0,str(c))
from strata_control import glimmer_fit as fit, glimmer_family as fam
from serve import niksan_sm86 as ns
args=fit.launch_plan(w/ns.MODEL,24.0,32.0,build='GSQ-RCO-IQ3_S',context=int(sys.argv[2]),sm_major=8,vision=False,draft=True,draft_path=w/ns.DRAFT)
print('Catalog:',fam.TITLE, fam.offered(), 'backend:',ns.RUNNER.name,flush=True)
assert fam.offered() and ns.command(args,None)
cfg=dict(exe=str(exe),args=args,cwd=str(c),tokenizer=str(work/'tok'),model_name='glimmer-gsq-rco-iq3_s',arch='muse-glimmer',family='glimmer',drafting='auto',glimmer_draft=str(w/ns.DRAFT),sampling=fam.SAMPLING_DEFAULTS,reasoning_effort='low',log=str(work/'dryrun/engine.log'),ui_vision_enabled=False)
(work/'dryrun/config.json').write_text(json.dumps(cfg))
with socket.socket() as sock:
 sock.bind(('127.0.0.1',0))
 port=sock.getsockname()[1]
url='http://127.0.0.1:'+str(port)
def api(path,body=None):
 r=urllib.request.Request(url+path, data=json.dumps(body).encode() if body else None,headers={'Content-Type':'application/json'})
 with urllib.request.urlopen(r,timeout=140 if body else 4) as res:return json.load(res)
t=time.monotonic()
with (work/'dryrun/service.log').open('wb') as log:
 p=subprocess.Popen([str(c/'python/python.exe'),'-Bu',str(c/'serve/server.py'),'--engine','strata','--config',str(work/'dryrun/config.json'),'--host','127.0.0.1','--port',str(port),'--offline'],cwd=c,stdout=log,stderr=log,stdin=subprocess.PIPE)
 try:
  for i in range(500):
   if p.poll() is not None: raise RuntimeError('exit '+str(p.returncode))
   try:
    info=api('/v1/models')
    print('ready after',time.monotonic()-t,'sec',str(info)[:420],flush=True);break
   except OSError:time.sleep(1)
  else:raise RuntimeError('timeout')
  status=api('/v1/status')
  print('status:',str(status)[:550],flush=True)
  assert 'niksan-sm86' in json.dumps(status)
  runs=[]
  jobs=[
    'Implement a Python parser for this table and check all columns for monotonicity.',
    'Write a C++17 function that parses the table and finds a maximum-weight path using dynamic programming.',
    'Write a Python function to compute min, max and median in each column, add tests.',
    'In Rust, parse the data and sort the rows by sum, breaking ties by row index.',
    'Implement a JavaScript routine that returns the 3 columns with largest standard deviation.',
    'Write Python code that transposes the matrix and reports repeated values in every row.'
  ]
  import random
  for i,job in enumerate(jobs):
   rng=random.Random(i+731)
   prompt=job+' Include type annotations, complexity analysis, edge cases and test cases.\n'+ '\n'.join(' '.join(str(rng.randint(10,99)) for _ in range(10)) for j in range(41))
   start=time.perf_counter()
   r=api('/v1/chat/completions',dict(model=info['data'][0]['id'],messages=[dict(role='user',content=prompt)],temperature=1.0,max_tokens=512,reasoning_effort='high',top_p=0.95,top_k=64,seed=19+i))
   tm=r['timings']
   row=dict(index=i,warmup=i==0,task=job,wall_s=round(time.perf_counter()-start,3),**{k:tm[k] for k in ('cache_n','prompt_n','prompt_ms','prompt_per_second','predicted_n','predicted_ms','predicted_per_second','rounds')})
   runs.append(row)
   print(row,flush=True)
   assert row['predicted_n']>0 and row['cache_n']==0
  avg=lambda p:round(1000*sum(r[p+'_n'] for r in runs[1:])/sum(r[p+'_ms'] for r in runs[1:]),2)
  results=dict(gpu='RTX 3090',engine='niksan-sm86',model=ns.MODEL,assistant=ns.DRAFT,capacity=int(sys.argv[2]),effort='high',temperature=1.0,top_p=0.95,top_k=64,max_tokens=512,seed='19 + index',prefill_tok_s=avg('prompt'),decode_tok_s=avg('predicted'),runs=runs)
  print('prefill',avg('prompt'),'decode',avg('predicted'))
  # Speed alone cannot detect an unrelated or looping continuation. Exercise
  # a long, tool-bearing request as well as a follow-up with a shared prefix.
  tools=[dict(type='function',function=dict(name='get_info_'+str(i),
      description='Fetch information about one record in the local catalog by its ID. Only use this function when the user explicitly requests a catalog search. Do not call for greetings or arithmetic.',
      parameters=dict(type='object',properties=dict(query=dict(type='string',description='Record ID')),required=['query']))) for i in range(63)]
  adaptive='--adaptive-prefill' in ns.command(args,None)
  results.update(prefill_mode='adaptive' if adaptive else 'standard-256-unpadded',quality_checks=[])
  # Match the table277 fixture from engine/src/glimmer15/tests/check_prefill.py
  # through the Desktop server with its own chat template and tokenizer.
  rng=random.Random(19)
  table=('You are a helpful multilingual assistant. The following table is for reference only.\n'
         +'\n'.join(' '.join(str(rng.randint(10,99)) for _ in range(10)) for _ in range(277))
         +'\nAnswer the user directly, in their language. No need to mention the table.')
  plus='Привет! Сколько будет 17 + 25? Ответь только числом.'
  for case,question,expected in [('table277',plus,'42'),('tools-plus',plus,'42'),
                                 ('tools-minus','Сколько будет 36 минус 9? Ответь только числом.','27')]:
   messages=[dict(role='user',content=question)]
   params=dict(model=info['data'][0]['id'],messages=messages,temperature=0,max_tokens=1536,
               reasoning_effort='medium',seed=19)
   if case=='table277':
    messages.insert(0,dict(role='system',content=table))
   else:
    params['tools']=tools
   check=api('/v1/chat/completions',params)
   ch=check['choices'][0]
   answer=(ch['message'].get('content') or '').strip()
   ok=ch['finish_reason']=='stop' and answer.strip('. ') == expected and not ch['message'].get('tool_calls')
   cached=check['timings']['cache_n']
   ok=ok and (case!='table277' or cached==0)
   results['quality_checks'].append(dict(case=case,question=question,expected=expected,answer=answer[:100],
         passed=ok,finish_reason=ch['finish_reason'],cache_n=cached,input_tokens=check['timings']['prompt_n']+cached))
   print('long prompt check',case,expected,ok,flush=True)
  (work/'benchmark.json').write_text(json.dumps(results,indent=2))
  print('Results:',work/'benchmark.json')
  if not all(row['passed'] for row in results['quality_checks']):
   raise RuntimeError("The model failed a chat quality check. Check the answers in benchmark.json.")
 except urllib.error.HTTPError as e:
  print(e.read()[:500]);raise
 finally:
  if p.poll() is None:p.terminate()
  p.wait(timeout=20)

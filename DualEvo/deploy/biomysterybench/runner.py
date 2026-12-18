#!/usr/bin/python3
import threading
import concurrent.futures as cf,contextlib,copy,csv,dataclasses,fcntl,gzip,hashlib,json,os,shutil,subprocess,sys,tempfile,time
from pathlib import Path
H=Path(__file__).resolve().parent
B=Path.home()/'datasets-private/BioMysteryBench';D=H/'dsh_complex';R=Path.home()/'appworld-dsh-dualevo'
os.umask(0o077);os.environ.update(PATH=str(R/'runtime/node/bin')+':'+os.environ['PATH'],OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')
URL='http://127.0.0.1:38469/v1';KEY=(H/'.access').read_text().strip()
os.environ.update(DSH_SUMMARY_BASE_URL='http://127.0.0.1:38469/v1',DSH_SUMMARY_MODEL='gpt-6.2-sol',DSH_SUMMARY_API='responses',DSH_SUMMARY_API_KEY=KEY,DSH_SUMMARY_CONCURRENCY='4')
sys.path.insert(0,str(H/'DualEvo'))
from dual_evo import dsh_backend as de
from dual_evo.stream_memory import StreamMemory
from dual_evo.stream_prefetch import prefetch_stream
from dual_evo.proposer import OpenAICompatibleClusterProposer
from dual_evo.types import TaskEvalResult,BundleEvalSummary,OrthogonalRepairDirection
from dual_evo.trajectory_bank import ingest_lines
from dual_evo.pareto import MonotonicHoldoutGate
from dual_evo.dsh_screening import (confirm_accuracy, paired_results, proposal_slots,
                                    retry_infrastructure, screen_candidate, UpstreamFailure)
smoke=sys.argv[1] in ('smoke','smoke-clean');O=H/(sys.argv[1] if smoke else 'experiment');O.mkdir(exist_ok=True)
guard=(O/'runner.lock').open('a');fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
P=json.loads((H/'protocol.json').read_text())
MODEL=P['executor'];paths=B/'task-inputs'
def put(path,data):
 path.parent.mkdir(exist_ok=True,parents=True);partial=path.with_name(path.name+'.writing');partial.write_bytes(data);partial.replace(path)
def save(path,x):put(path,(json.dumps(x,indent=2)+'\n').encode())
progress_lock=threading.Lock()
def state(**kw):
 with progress_lock:
  if kw.get('phase')=='pareto' and kw.get('round',0)>0:
   folder=O/'screening-progress'/('r'+str(kw['round']))
   save(folder/(kw['candidate']+'.json'),dict(at=time.time(),**kw))
   gates={p.stem:json.loads(p.read_text()) for p in sorted(folder.glob('*.json'))}
   save(O/'status.json',dict(at=time.time(),phase='screening',round=kw['round'],candidates=gates))
  else:save(O/'status.json',dict(at=time.time(),**kw))
  print(kw,flush=True)
def cfg():
 return [{'id':'agent-default-model','config':{'provider':'bio','model':MODEL}},{'id':'llm-pi-ai','config':{'providers':{'bio':{'displayName':'GPT 6.2 Sol','apiKeyEnv':'BMB_MODEL_KEY','api':'openai-responses','baseURL':URL,'models':[{'id':MODEL,'name':'GPT 6.2 Sol','contextWindow':262144,'maxTokens':4096}]}}}},{'id':'compaction-basic','disabled':True},{'insert':[{'id':'bio-budget-compaction','name':str(D/'budget_compaction.mjs'),'config':{'auto':True,'thresholdRatio':0.55,'retainRatio':0.12,'summarizationProvider':'bio','summarizationModel':MODEL,'maxTokens':768}}]},{'id':'session-title-llm','disabled':True},{'id':'agent-instructions','disabled':True},{'insert':[{'id':'bio-task-tools','name':str(D/'bio_plugin.mjs'),'config':{'helper':str(H/'bio_tool.py')}}]}]
save(O/'executor.json',cfg())
with (B/'v11-b5a889c47572/problems.csv').open() as f:
 tasks={r['id']:{'task_id':r['id'],'prompt':r['question'],'group_key':r['id'],'domains':r['allowed_domains'].split(', ')} for r in csv.DictReader(f)}
tasks['smoke-probe']={'task_id':'smoke-probe','group_key':'smoke','prompt':'Read /data/numbers.txt using bio_shell. What is the sum of the two integers in the file? Return only the sum.','domains':['uniprot.org']}
class Bio(de.DshRuntime):
 def command(self,*args):
  raw=super().command(*args)
  if args[0]=='trajectory':
   for line in raw.splitlines():
    event=json.loads(line).get('event') or {}
    if event.get('type')!='turn/end':continue
    reason=event.get('data',{}).get('reason',{})
    if reason.get('kind')!='error':continue
    message=json.dumps(reason).lower()
    if any(k in message for k in ('context length','context_length','context window','context_window','maximum input length')):
     raise RuntimeError('Executor context overflow in '+str(args[1])+'; receipt withheld')
  return raw
 def execute(self,task,phase,rnd,cand,domain,work):
  tid=task['task_id'];local=copy.copy(self);local.env=dict(self.env,BMB_MODEL_KEY=KEY,BMB_BANK='training' if phase=='stream' or (phase=='pareto' and rnd>0) or cand.candidate_id=='final-selected' else 'initial')
  data=paths/tid
  if tid=='smoke-probe':
   data=H/'smoke-input';data.mkdir(exist_ok=True)
   if not (data/'numbers.txt').exists():(data/'numbers.txt').write_text('12 25\n');(data/'numbers.txt').chmod(0o444)
  for _ in range(3600):
   if data.is_dir():break
   time.sleep(2)
  if not data.is_dir():raise IOError('Data not prepared')
  jail=work/'jail'
  subprocess.run(['cp','-al',str(H/'tools-build/rootfs'),str(jail)],check=True)
  shutil.copyfile(H/'isolate.py',jail/'bio-isolate.py');(jail/'bio-isolate.py').chmod(0o444)
  for n in ['tmp','work']:(jail/n).mkdir(exist_ok=True);(jail/n).chmod(0o1777)
  subprocess.run(['cp','-al',str(data)+'/.',str(jail/'data')],check=True)
  (jail/'data').chmod(0o555)
  for device,minor in [('null',3),('zero',5),('random',8),('urandom',9)]:
   path=jail/'dev'/device
   if not path.exists():subprocess.run(['sudo','-n','mknod','-m','666',str(path),'c','1',str(minor)],check=True)

  (work/'domains.json').write_text(json.dumps(task['domains']))
  if phase!='stream':
   store=work/'memory';store.mkdir()
   shutil.copytree(O/'revisions/revisions',store/'revisions')
   if local.env['BMB_BANK']=='training' and (O/'revisions/banks').is_dir():shutil.copytree(O/'revisions/banks',store/'banks')
   local.env.update(DSH_RESOURCE_HOME=str(store))
  try:
   row,ev=super(Bio,local).execute(task,phase,rnd,cand,domain,work)
   row['task']['split']='test' if phase=='test' else 'train'
   return row,ev
  finally:
   # Only this episode's sandbox is removed. The shared tools and input files are hardlinks.
   subprocess.run(['sudo','-n','rm','-rf','--one-file-system','--',str(jail)],check=True)
rt=Bio(D,O,O/'executor.json',1800,H/'grader.py')
from planning_reviews import install as install_planning_review_cache
install_planning_review_cache(O/'stream_memory/planning-reviews')
proposer=OpenAICompatibleClusterProposer(base_url='http://127.0.0.1:38469/v1',api_key=KEY,model='gpt-6.2-sol');memory=StreamMemory(O,proposer,dsh_repo=D);gate=MonotonicHoldoutGate()
seed=de.Revision('H0',rt.publish(H/'seed-h0'),de.NativeResources.load(H/'seed-h0'),'empty H0')
def rev(label,digest):
 dest=O/'candidates'/label
 if not dest.exists():rt.command('checkout',digest,dest)
 return de.Revision(label,digest,de.NativeResources.load(dest),'restored')
def sweep(ids,phase,rnd,c):
 name=f'r{rnd}-{phase}-{c.candidate_id}';episodes=O/'episodes'/name;episodes.mkdir(exist_ok=True,parents=True)
 archive=O/'trajectories'/(name+'.jsonl');archive.parent.mkdir(exist_ok=True)
 summary=O/'summaries'/(name+'.json')
 def restore(summary):
  assert summary['tasks']==ids and summary['revision']==c.bundle_digest
  if phase=='pareto':
   c.pareto_summary=BundleEvalSummary(c.bundle_digest,c.candidate_id,'C0+C1',[TaskEvalResult(**v) for v in summary['results']]);c.known_usage=summary['known']
 if summary.exists() and archive.exists():restore(json.loads(summary.read_text()));return archive
 def one(t):
  path=episodes/(t+'.json.gz')
  if path.exists():
   with gzip.open(path,'rt') as f:row=json.load(f)
   assert row['task']['task_id']==t and row['bundle_digest']==c.bundle_digest
   return row
  def attempt():
   with tempfile.TemporaryDirectory(dir=O/'sessions') as work:
    row,_=rt.execute(tasks[t],phase,rnd,c,'biomysterybench',Path(work))
    return row
  try:
   row=retry_infrastructure(attempt)
  except UpstreamFailure as exc:
   save(O/'missing'/name/(t+'.json'),{'task':t,'candidate':c.candidate_id,'reason':str(exc)})
   return None
  (O/'missing'/name/(t+'.json')).unlink(missing_ok=True)
  put(path,gzip.compress(json.dumps(row).encode(),compresslevel=1));return row
 state(phase=phase,round=rnd,candidate=c.candidate_id,completed=0,total=len(ids));res={};known=True
 with cf.ThreadPoolExecutor(max_workers=4) as pool,archive.open('wb') as f:
  futures={pool.submit(one,t):t for t in ids}
  for fut in cf.as_completed(futures):
   row=fut.result()
   if row is None:continue
   e=dict(row['eval_result']);known &= e.pop('usage_known');res[futures[fut]]=e
   line=json.dumps(row).encode()+b'\n';f.write(line);f.flush()
   if phase=='stream':ingest_lines(memory.home/'trajectories.sqlite',[line],archive)
   state(phase=phase,round=rnd,candidate=c.candidate_id,completed=len(res),total=len(ids),passed=sum(v['passed'] for v in res.values()))
 if set(res)!=set(ids):
  state(phase='incomplete',round=rnd,candidate=c.candidate_id,coverage=len(res),total=len(ids),missing=sorted(set(ids)-set(res)))
  raise RuntimeError('Incomplete sweep; check missing receipts before resuming')
 obj={'tasks':ids,'revision':c.bundle_digest,'results':[res[t] for t in ids],'known':known};save(summary,obj);restore(obj);return archive
for n in ('sessions','candidates','checkpoints','trajectories'):(O/n).mkdir(exist_ok=True)
if smoke:
 sweep(['smoke-probe'],'pareto',0,seed)
 assert seed.pareto_summary.task_results[0].passed if hasattr(seed.pareto_summary,'task_results') else json.loads(next((O/'summaries').glob('*.json')).read_text())['results'][0]['passed']
 with gzip.open(next((O/'episodes').rglob('*.gz')),'rt') as f:z=json.load(f)
 assert any(s['tool']=='bio_shell' and '[exit 0]' in s['output_excerpt'] and ('12 25' in s['output_excerpt'] or '37' in s['output_excerpt']) for s in z['parsed']['steps'])
 assert z['parsed']['final_assistant_text'].strip()=='37';state(phase='smoke-passed');sys.exit()
sweep(P['pareto'],'pareto',0,seed);parent=copy.deepcopy(seed);report={'initial':seed.bundle_digest,'rounds':[]}
for rnd in range(1,P['rounds']+1):
 ck=O/'checkpoints'/f'round-{rnd}.json';archive=O/'trajectories'/f'r{rnd}-stream-{parent.candidate_id}.jsonl'
 if ck.is_file():
  rr=json.loads(ck.read_text());memory.files.append(str(archive));parent=rev(rr['selected_label'],rr['selected']);report['rounds'].append(rr);continue
 with prefetch_stream(memory,archive):sweep(P['stream'],'stream',rnd,parent)
 state(phase='induction',round=rnd)
 plan=O/'checkpoints'/f'directions-{rnd}.json';snapfile=memory.home/f'round_{rnd:02d}.json'
 if plan.exists():
  ds=[OrthogonalRepairDirection(**x) for x in json.loads(plan.read_text())];snap=json.loads(snapfile.read_text());memory.files.append(str(archive))
 else:
  ds,snap=memory.plan(archive,proposer,parent,'biomysterybench',P['proposals_per_round'],native_home=rt.env['DSH_RESOURCE_HOME']);save(plan,[dataclasses.asdict(x) for x in ds])
 for group in snap['groups']:
  summary=group.get('llm_summary') or {}
  if summary.get('summary'):
   key=hashlib.sha256(json.dumps([rnd,group['dimension'],group['value']]).encode()).hexdigest()
   save(O/'revisions/banks/training'/('lesson-'+key+'.json'),{'domain':'biomysterybench','text':summary['summary'],'tasks':[group['value']] if group['dimension']=='task_id' else []})
 best=parent;audits=[];proposed=[]
 previous=[]
 for direction,suffix in proposal_slots(ds,P['proposals_per_round']):
  label=f'r{rnd}_{direction.direction_id}{suffix}';dest=O/'candidates'/label;audit_file=O/'checkpoints'/(label+'.json')
  if audit_file.exists():
   audit=json.loads(audit_file.read_text());child=rev(label,audit['revision']) if audit.get('revision') else None
  else:
   if dest.exists():dest.rename(dest.with_name(label+'-partial-'+str(time.time_ns())))
   audit={'direction':direction.direction_id}
   try:
    child,ans=de.propose(rt,proposer,parent,direction,snap['directions'][direction.direction_id],dest,previous=previous);audit['proposal']=ans
    if child:audit['revision']=child.bundle_digest
   except (KeyError,ValueError) as err:child=None;audit['rejected']=str(err)[:600]
   save(audit_file,audit)
  if child:previous.append(audit['proposal'])
  proposed.append((child,audit))
 # Each gate episode uses its own read-only copy of the round's trained memory.
 # Publish every candidate before copying revisions and compare in proposal order.
 screened=[parent]+[child for child,_ in proposed if child]
 with cf.ThreadPoolExecutor(max_workers=1) as gates:
  checks=[gates.submit(sweep,P['pareto'],'pareto',rnd,version) for version in screened]
  for check in checks:check.result()
 for child,audit in proposed:
  if child:
   decision=screen_candidate(gate,child,best,seed)
   decision['vs_round_parent']=paired_results(child,parent)
   if decision['needs_confirmation']:
    pairs=[decision['vs_h0']]
    for repetition in (2,3):
     control=copy.copy(seed)
     control.candidate_id=f'H0-confirm-{repetition}'
     # Round zero selects the initial memory bank and caches a distinct replicate.
     sweep(P['pareto'],'pareto',0,control)
     replicate=copy.copy(child)
     replicate.candidate_id=f'{child.candidate_id}-confirm-{repetition}'
     sweep(P['pareto'],'pareto',rnd,replicate)
     pairs.append(paired_results(replicate,control))
    decision['accuracy_gain_vs_h0']=confirm_accuracy(pairs)
    decision['confirmation_pairs']=pairs
    decision['needs_confirmation']=False
   ok=decision['advance_to_next_round']
   audit.update(accepted=ok,reason=decision['reason'],decision=decision,score=child.pareto_summary.mean_instance_score)
   if ok:best=child
  audits.append(audit)
 rr={'round':rnd,'parent':parent.bundle_digest,'candidates':audits,'selected_label':best.candidate_id,'selected':best.bundle_digest};save(ck,rr);report['rounds'].append(rr);parent=best;save(O/'report.json',report)
if P.get('screen_only'):
 state(phase='complete',rounds=P['rounds'],selected=parent.candidate_id)
 sys.exit(0)
final=de.Revision('final-selected',parent.bundle_digest,parent.draft,'frozen')
for c in [seed,final]:sweep(P['test_scored'],'test',4,c)
def result(c):return {x['task_id']:x for x in json.loads((O/'summaries'/('r4-test-'+c.candidate_id+'.json')).read_text())['results']}
a=result(seed);b=result(final)
pairs=[{'task_id':t,'h0':a[t],'final':b[t]} for t in P['test_scored']]
assert all(x['h0']['run_id']!=x['final']['run_id'] for x in pairs)
report['test']={'n':len(pairs),'original':len(P['test_original']),'excluded':P['excluded'],'h0_pass':sum(x['passed'] for x in a.values()),'final_pass':sum(x['passed'] for x in b.values()),'pairs':pairs};save(O/'report.json',report);state(phase='complete',rounds=P['rounds'])

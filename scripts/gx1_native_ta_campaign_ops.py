"""Finite campaign operator actions. Metadata only; NN starts through capped CLI."""
from pathlib import Path
import argparse,copy,datetime,hashlib,io,json,os,re,signal,subprocess,sys,tarfile
from gx1.audit import native_future_state_m5_side_mean_campaign_v1 as r
from gx1.audit import native_future_state_m5_side_mean_campaign_engine_v1 as engine
from gx1.contracts.gx1_capped_execution_v1 import require_capped_cpu_audit_execution,require_capped_lock_ancestry
o=r.o;E=r.E;R=r.REPO
def ref(p):return r.ref(Path(p))
def read(b):return r.read(b)
def put(p,value):
 p=Path(p).absolute();raw=value if type(value)is bytes else (json.dumps(value,indent=2,sort_keys=True,allow_nan=False)+'\n').encode()
 assert not p.is_symlink()and p.resolve()==p,'NONCANONICAL_IMMUTABLE_PATH'
 if p.suffix.lower()=='.json':
  from gx1.contracts.immutable_event_authority_v1 import _unique_json_object,_reject_json_constant,_finite_json_float
  json.loads(raw.decode('utf-8'),object_pairs_hook=_unique_json_object,parse_constant=_reject_json_constant,parse_float=_finite_json_float)
 expected={'path':str(p),'sha256':hashlib.sha256(raw).hexdigest()}
 if p.exists():
  assert p.is_file()and p.read_bytes()==raw
  binding=ref(p)
 else:
  p.parent.mkdir(parents=True,exist_ok=True)
  binding=o.development_publish(p.parent,p.name,raw)
 assert not p.is_symlink()and p.resolve()==p and binding==expected,'IMMUTABLE_PHYSICAL_REFERENCE'
 return binding
def policy():return json.loads(Path(o.POLICY).read_text())
def replace(p):
 path=Path(o.POLICY);raw=(json.dumps(p,indent=2,ensure_ascii=False,allow_nan=False)+'\n').encode();tmp=path.with_name('.'+path.name+'.campaign.tmp');assert not tmp.exists()
 with tmp.open('xb')as f:f.write(raw);f.flush();os.fsync(f.fileno())
 os.replace(tmp,path);fd=os.open(path.parent,os.O_RDONLY);os.fsync(fd);os.close(fd)
 return raw
def closed(p):assert all(p[k]is False for k in r.GLOBAL_FLAGS)
def close(p,g,status):
 for k in r.GLOBAL_FLAGS:p[k]=False
 g.update(status=status,execution_authorized=False,training_authorized=False,optimizer_authorized=False,
  main_fit_authorized=False,development_VAL_authorized=False,remaining_invocations=0,relaunch_allowed=False)
def logs(path,runid):
 lines=Path(path).read_text().splitlines();result={}
 for k,prefix in [('guard','[capped_run_trainer_guard_log] path='),('stdio','[capped_run_trainer_stdio_log] path=')]:
  found=[Path(x[len(prefix):])for x in lines if x.startswith(prefix)];assert len(found)==1
  f=found[0];assert f.parent==Path('/home/andre2/GX1_RUNS')and f.name.startswith('.'+runid+'.')and f.is_file()and not f.is_symlink();result[k]=f
 return result
def hardware(path):
 raw=Path(path).read_text();exits=[s for s in raw.splitlines()if re.search(r'\bevent=exit\b',s)];stopped='event=stop'in raw or'event=fatal'in raw
 result={'accepted':False,'stop_or_fatal':stopped}
 if len(exits)==1:
  m=re.search(r'\bchild_status=(-?\d+)\b',exits[0]);assert m;result.update(child_exit_code=int(m[1]),accepted=int(m[1])==0 and not stopped,exit_line=exits[0])
 return result
def inspect(binding):return r.require_current_ta_campaign_metadata(plan_path=binding['path'],plan_sha256=binding['sha256'],admitted=False)
def require_preflight(g,binding):
 v=read(g['preflight']);x=v['preflight'];assert v['status']=='PASS_METADATA_ONLY'and v['canonical_outer_exit0']is True
 assert x['status']=='PREFLIGHT_CURRENT_TA_CAMPAIGN_METADATA_ONLY'and x['plan']==binding and all(type(x[k])is int and x[k]==0 for k in('models','optimizers','payloads_decoded'))
 assert x['CUDA_initialized']is x['CLAIM_created']is False and hardware(v['hardware_guard_log']['path'])['accepted']
 for k in('hardware_guard_log','stdio_log','launch_log'):assert ref(v[k]['path'])==v[k]
 return v
def main():
 a=argparse.ArgumentParser();a.add_argument('action',choices=['status','prepare','record_preflight','admit','close','pack','register','signal']);a.add_argument('--run-id',required=True);a.add_argument('--role',choices=r.ROLES);a.add_argument('--parent');a.add_argument('--launch-log');a.add_argument('--exit-code',type=int);a.add_argument('--label',choices=['SOURCE','FINAL']);a.add_argument('--registration');v=a.parse_args()
 assert Path.cwd()==R and re.fullmatch(r'NATIVE_V3_M5_TECHNICAL_ONLY_CAMPAIGN_[A-Z_]+_20261129_[0-9]{3}',v.run_id)
 p=policy();stage=v.run_id.lower();root=Path('/home/andre2/GX1_RUNS')/v.run_id
 if v.action=='signal':
  g=p[stage];plan=read(g['plan']);assert plan['role']=='qualification_interrupted'
  ready=read(ref(root/'INTERRUPTION_READY.json'));claim=read(ref(root/'CLAIM.json'));assert ready['plan']==g['plan']and ready['claim']==ref(root/'CLAIM.json')and ready['process_identity']==claim['process_identity']
  envelope=engine.require_campaign_checkpoint_envelope(ready['checkpoint'],initial_score=plan['initial_score']);assert envelope['state']['global_optimizer_updates']==1
  expected=claim['process_identity'];assert set(expected)=={'pid','start_ticks','boot_id'}and type(expected['pid'])is int and type(expected['start_ticks'])is int
  assert expected['boot_id']==Path('/proc/sys/kernel/random/boot_id').read_text().strip()
  pid=expected['pid'];fd=os.pidfd_open(pid,0)
  try:
   fields=(Path('/proc')/str(pid)/'stat').read_text().rsplit(')',1)[1].split();assert int(fields[19])==expected['start_ticks']and os.getpgid(pid)==pid
   argv=(Path('/proc')/str(pid)/'cmdline').read_bytes().split(b'\0');assert g['plan']['path'].encode()in argv and g['plan']['sha256'].encode()in argv and b'gx1.audit.native_future_state_m5_side_mean_campaign_v1'in argv
   signal.pidfd_send_signal(fd,signal.SIGTERM)
  finally:os.close(fd)
  record=put(E/(v.run_id+'_ROOT_SIGTERM.json'),{'actual_pidfd_SIGTERM':True,'ready':ref(root/'INTERRUPTION_READY.json'),'checkpoint':ready['checkpoint'],'claim':ref(root/'CLAIM.json'),'process_identity':expected,'observed_utc':datetime.datetime.now(datetime.timezone.utc).isoformat()});print(json.dumps({'signal':record}));return
 require_capped_cpu_audit_execution();require_capped_lock_ancestry()
 if v.action!='close':closed(p)
 if v.action=='status':
  seq=[int(k.rsplit('_',1)[-1])for k,g in p.items()if k.startswith('native_v3_m5_technical_only_campaign_')and type(g)is dict and g.get('role')in('epoch','resume')]
  print(json.dumps({'registry':r.campaign_registry(p),'next_sequence':max(seq,default=0)+1}));return
 if v.action=='prepare':
  assert v.role and stage not in p and not root.exists();parent=ref(v.parent)if v.parent else None
  plan=r.build_campaign_plan(v.role,r.core.collect_future_cuda_runtime_metadata(),ref(E/'SOURCE_QUALIFICATION_005.json'),read(r.DESIGN)['development_VAL']['manifest'],run_id=v.run_id,parent_checkpoint=parent)
  binding=put(R/'configs/research'/(v.run_id+'.json'),plan);p[stage]=r.gate_campaign(binding)
  p['status']='CURRENT_TA_CAMPAIGN_PREPARED_CLOSED';p['current_work']['current_execution_mode']='current_ta_campaign_prepared_closed';replace(p);inspect(binding);print(json.dumps({'plan':binding,'role':v.role}));return
 g=p[stage];binding=g['plan'];plan=read(binding);assert plan['run_id']==v.run_id
 if v.action=='record_preflight':
  assert v.exit_code==0;inspect(binding);x=logs(v.launch_log,v.run_id);hw=hardware(x['guard']);assert hw['accepted']
  records=[]
  for line in x['stdio'].read_text().splitlines():
   try:value=json.loads(line)
   except json.JSONDecodeError:continue
   if type(value)is dict and value.get('status')=='PREFLIGHT_CURRENT_TA_CAMPAIGN_METADATA_ONLY':records.append(value)
  assert len(records)==1 and records[0]['plan']==binding
  g['preflight']=put(E/(v.run_id+'_PREFLIGHT.json'),{'status':'PASS_METADATA_ONLY','canonical_outer_exit0':True,'preflight':records[0],'hardware':hw,'hardware_guard_log':ref(x['guard']),'stdio_log':ref(x['stdio']),'launch_log':ref(v.launch_log)})
  replace(p);require_preflight(g,binding);print(json.dumps({'preflight':g['preflight']}));return
 if v.action=='admit':
  inspect(binding);require_preflight(g,binding)
  required=[binding,r.DESIGN,plan['source_qualification'],g['preflight']]+[plan['inputs'][k]for k in plan['metadata_input_roles']]
  backup=r.cold.require_backup(g['source_backup'],required,plan['source_owners']);assert backup['run_id']==v.run_id and backup['label']=='SOURCE'
  old=Path(o.POLICY).read_bytes();g.update(r.gate_campaign(binding,True));production=plan['role']in('epoch','resume')
  for j,k in enumerate(r.GLOBAL_FLAGS):p[k]=j<3 or j<5 and production
  candidate=(json.dumps(p,indent=2,ensure_ascii=False,allow_nan=False)+'\n').encode();snap=put(E/(v.run_id+'_ADMITTED_POLICY.json'),candidate);assert Path(o.POLICY).read_bytes()==old
  replace(p)
  try:r.require_current_ta_campaign_metadata(plan_path=binding['path'],plan_sha256=binding['sha256'],admitted=True)
  except BaseException:close(p,g,'CLOSED_REJECTED_ADMISSION_NO_NN');replace(p);raise
  print(json.dumps({'admitted':binding,'snapshot':snap}));return
 if v.action=='close':
  close(p,g,'CLOSED_PENDING_VERIFICATION');replace(p)
  if not(root/'CLAIM.json').exists():
   g['status']='CLOSED_REJECTED_UNUSED_ADMISSION';replace(p);raise RuntimeError('No CLAIM; NN not consumed. Preserve rejection, do not auto-retry.')
  claim=read(ref(root/'CLAIM.json'));r.core.future_cpu_parent_stopped(claim['process_identity']);x=logs(v.launch_log,v.run_id);hw=hardware(x['guard']);result=read(ref(root/'RESULT.json'));terminal=read(ref(root/'TERMINAL.json'))
  assert result['plan']==terminal['plan']==binding and terminal['result']==ref(root/'RESULT.json')and result['claim']==terminal['claim']==ref(root/'CLAIM.json')
  assert all(result['bookends'].values())and result['firewall_denied_attempts']==0 and result['test_data_used']is False
  invariants=ref(root/'CAMPAIGN_STATE_INVARIANTS.json');iv=read(invariants);resource_evidence=None
  if hw['stop_or_fatal']is True:
   assert iv['checkpoint_receipts'];latest=iv['checkpoint_receipts'][-1]
   value=r.power_guard_checkpoint_evidence(binding,ref(root/'RESULT.json'),ref(root/'TERMINAL.json'),ref(x['guard']),latest)
   resource_evidence=put(E/(v.run_id+('_TELEMETRY_GUARD_RECOVERY.json'if value['raw_stop_reason']=='telemetry_unavailable'else'_POWER_GUARD_RECOVERY.json')),value)
  else:assert hw['stop_or_fatal']is False
  expected=plan['role']=='qualification_interrupted'
  recoverable=not expected and plan['role']in('epoch','resume')and terminal['status']=='FAILED_CONSUMED'and result['error']in tuple('InterruptedError: CURRENT_TA_CAMPAIGN_SIGNAL_'+str(s)for s in(2,14,15))
  if expected:
   assert v.exit_code!=0 and terminal['exit_code']==1 and terminal['status']==result['status']=='FAILED_CONSUMED'and read(ref(E/(v.run_id+'_ROOT_SIGTERM.json')))['actual_pidfd_SIGTERM']is True
  elif recoverable:
   assert v.exit_code!=0 and terminal['exit_code']==1 and result['status']=='FAILED_CONSUMED'
   if resource_evidence is None:assert hw['child_exit_code']!=0
  else:assert v.exit_code==0 and terminal['exit_code']==0 and terminal['status']=='COMPLETE'and hw['accepted']and result['error']is None
  invariants=ref(root/'CAMPAIGN_STATE_INVARIANTS.json');iv=read(invariants);assert iv['firewall_denied_attempts']==0
  acceptance={'status':'EXPECTED_INTERRUPTED'if expected else'FAILED_STOPPED_RECOVERABLE_CHECKPOINT'if recoverable else'PASS','plan':binding,'claim':ref(root/'CLAIM.json'),'result':ref(root/'RESULT.json'),'terminal':ref(root/'TERMINAL.json'),'invariants':invariants,'counts':iv['counts'],'hardware':hw,'hardware_guard_log':ref(x['guard']),'stdio_log':ref(x['stdio']),'launch_log':ref(v.launch_log),'raw_failure_preserved':expected or recoverable,'source_backup':g['source_backup']}
  if resource_evidence is not None:acceptance['resource_guard_checkpoint_evidence']=resource_evidence
  g['acceptance']=put(E/(v.run_id+'_ACCEPTANCE.json'),acceptance);g['status']='CLOSED_CONSUMED_EXPECTED_INTERRUPTED'if expected else'CLOSED_CONSUMED_FAILED_INTERRUPTED'if recoverable else'CLOSED_CONSUMED_COMPLETE';p['status']='CURRENT_TA_CAMPAIGN_SEGMENT_CLOSED'
  if plan['role']in('epoch','resume')and result['report']is not None:
   state=result['report']['state'];p['current_work'].update(training_started=state['global_optimizer_updates']>0,current_function_main_started=True,current_execution_mode='current_ta_campaign_segment_closed',campaign_epoch=state['completed_epochs'],campaign_state=state)
  if plan['role']in('epoch','resume'):
   refs=iv['checkpoint_receipts'];latest=refs[-1]if refs else plan['parent_campaign_checkpoint'];assert latest is not None
   checkpoint=engine.require_campaign_checkpoint_envelope(latest,initial_score=plan['initial_score']);saved=checkpoint['state']
   prior=r.campaign_registry(p)
   if prior is None:assert plan['role']=='epoch'
   else:assert prior['latest_checkpoint']==plan['parent_campaign_checkpoint']and prior['origin_plan']==checkpoint['envelope']['original_plan']
   registry={'origin_plan':checkpoint['envelope']['original_plan'],'latest_segment':binding,'latest_checkpoint':latest,
    'phase':saved['phase'],'completed_epochs':saved['completed_epochs'],'global_optimizer_updates':saved['global_optimizer_updates'],
    'last_sequence':int(v.run_id.rsplit('_',1)[1]),'best_checkpoint':saved['best_checkpoint']}
   p[read(r.DESIGN)['stage']]['campaign_registry']=registry;r.campaign_registry(p)
  replace(p);report=result['report'];summary=None if report is None else {k:report[k]for k in('status','state','last_checkpoint','counts','checkpoint_receipts')if k in report}
  print(json.dumps({'acceptance':g['acceptance'],'report':summary,'registry':r.campaign_registry(p)}));return
 if v.action=='register':
  value=json.loads(Path(v.registration).read_text());rr=value['receipt'];mm=value['manifest'];assert rr['run_id']==v.run_id and rr['label']==v.label and rr['F_FULLFSYNC']is rr['independent_member_readback']is rr['separate_mac_disk']is True
  assert hashlib.sha256((json.dumps(mm,indent=2,sort_keys=True)+'\n').encode()).hexdigest()==rr['manifest_sha256']
  manifest_ref=put(E/(v.run_id+'_'+v.label+'_BACKUP_MANIFEST.json'),mm);assert manifest_ref['sha256']==rr['manifest_sha256']
  mac_receipt=put(E/(v.run_id+'_'+v.label+'_MAC_RECEIPT.json'),rr);registered=dict(rr,manifest=manifest_ref,original_mac_receipt=mac_receipt)
  b=put(E/(v.run_id+'_'+v.label+'_BACKUP.json'),registered);g[v.label.lower()+'_backup']=b;replace(p);print(json.dumps({'backup':b}));return
 assert v.action=='pack'and v.label
 if v.label=='SOURCE':inspect(binding);require_preflight(g,binding)
 else:assert g['status']in('CLOSED_CONSUMED_COMPLETE','CLOSED_CONSUMED_EXPECTED_INTERRUPTED','CLOSED_CONSUMED_FAILED_INTERRUPTED')
 files={};binary={'.pt','.npz','.npy','.parquet','.safetensors','.pth','.pyc'}
 def add(path,own=False,expected_sha=None):
  path=Path(path);logical=path
  if expected_sha is not None and ref(path)['sha256']!=expected_sha:
   relative=str(path.relative_to(R));before=None
   for witness in(r.POWER_RECOVERY_WITNESS,getattr(r,'TELEMETRY_RECOVERY_WITNESS',None),getattr(r,'REPORTING_WITNESS',None)):
    if witness is None:continue
    candidate=read(witness)['before_source'].get(relative)
    if candidate is not None and candidate['sha256']==expected_sha:
     assert ref(candidate['path'])==candidate;before=candidate;break
   assert before is not None
   path=Path(before['path'])
  assert path.is_file()and not path.is_symlink()and path.resolve()==path
  if path.suffix in binary:assert own and path.parent==root and path.name in engine.checkpoint_names(plan)
  files[str(logical)]=path
 for n in plan['source_owners']:add(R/n,expected_sha=plan['source_owners'][n])
 for b in [binding,r.DESIGN,plan['source_qualification'],g['preflight']]+[plan['inputs'][k]for k in plan['metadata_input_roles']]:add(b['path'])
 for n in ['AGENTS.md','GX1_RULES.md','CURRENT_HANDOVER.md','NEXT_RUN_POLICY.json']:add(R/n)
 for f in E.iterdir():
  if f.is_file()and f.suffix in('.json','.xml','.log'):add(f)
 for f in (E/'SOURCE_BEFORE').rglob('*'):
  if f.is_file():add(f)
 if v.label=='FINAL':
  acceptance=read(g['acceptance'])
  for key in('hardware_guard_log','stdio_log','launch_log','resource_guard_checkpoint_evidence'):
   if key in acceptance:
    b=acceptance[key];assert ref(b['path'])==b;add(b['path'])
  for f in root.iterdir():
   if f.is_file()and f.suffix in('.json','.pt'):add(f,own=f.suffix=='.pt')
  add(E/(v.run_id+'_ADMITTED_POLICY.json'))
 items=[{'path':n,'member':n.lstrip('/'),'bytes':f.stat().st_size,'sha256':ref(f)['sha256']}for n,f in sorted(files.items())]
 manifest={'schema_version':'gx1_native_ta_campaign_backup_manifest_v1','run_id':v.run_id,'label':v.label,'files':items,'raw_input_payloads_copied':False,'weights_only_own_outputs':True}
 raw=(json.dumps(manifest,indent=2,sort_keys=True)+'\n').encode();prefix=Path('/tmp')/('gx1_'+v.run_id+'_'+v.label);archive=Path(str(prefix)+'.tar.gz');assert not archive.exists()
 with tarfile.open(archive,'x:gz',compresslevel=1)as t:
  h=tarfile.TarInfo('MANIFEST.json');h.size=len(raw);h.mode=0o444;t.addfile(h,io.BytesIO(raw))
  for item in items:t.add(files[item['path']],arcname=item['member'],recursive=False)
 fd=os.open(archive,os.O_RDONLY);os.fsync(fd);os.close(fd)
 pack=put(Path(str(prefix)+'_PACK.json'),{'archive':str(archive),'run_id':v.run_id,'label':v.label,'files':len(items),'archive_bytes':archive.stat().st_size,'sha256':ref(archive)['sha256'],'manifest_sha256':hashlib.sha256(raw).hexdigest()});print(json.dumps({'pack':pack}))
if __name__=='__main__':main()

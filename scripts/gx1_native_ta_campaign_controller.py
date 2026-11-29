"""Mac-side finite campaign supervisor. One capped WSL segment at a time."""
from pathlib import Path
import argparse,base64,datetime,fcntl,hashlib,json,os,re,shlex,shutil,subprocess,sys,tarfile,time
R='/home/andre2/src/GX1_CURRENT';E='/home/andre2/GX1_RUNS/GX1_NATIVE_TA_30EPOCH_PREPARATION_20261129_001'
B=Path('/Users/andrekildalbakke/GX1_BACKUP');MODULE='gx1.audit.native_future_state_m5_side_mean_campaign_v1'
FLAGS=['--v3-m5-technical-only-campaign-plan-json','--v3-m5-technical-only-campaign-plan-sha256']
def remote(script,*,check=True):
 path='/tmp/gx1_campaign_remote_'+str(os.getpid())+'_'+str(time.time_ns())+'.sh'
 cmd='wsl -- bash -lc "base64 -d > '+path+'; bash '+path+' < /dev/null"'
 p=subprocess.run(['ssh','gx1-3090',cmd],input=base64.b64encode(script.encode()),capture_output=True)
 if check and p.returncode:raise RuntimeError('REMOTE_EXIT_'+str(p.returncode)+':'+p.stderr.decode(errors='replace')[-3000:]+p.stdout.decode(errors='replace')[-3000:])
 return p
def last_json(p):
 records=[]
 for line in p.stdout.decode().splitlines():
  try:x=json.loads(line)
  except json.JSONDecodeError:continue
  if type(x)is dict:records.append(x)
 assert records;return records[-1]
def ops(action,name,*args):
 command=['bash','scripts/gx1_capped_run.sh','--class','audit','--mem','4G','--swap','512M','--',R+'/.venv/bin/python','-m','scripts.gx1_native_ta_campaign_ops',action,'--run-id',name,*args]
 return last_json(remote('set -e\ncd '+shlex.quote(R)+'\n'+shlex.join(command)+'\n'))
def fetch(path):
 assert re.fullmatch(r'/[A-Za-z0-9_./-]+',path)
 p=remote('set -e\nbase64 '+shlex.quote(path)+'\n');return base64.b64decode(b''.join(p.stdout.split()),validate=True)
def sha(path):
 h=hashlib.sha256()
 with Path(path).open('rb')as f:
  for x in iter(lambda:f.read(1024*1024),b''):h.update(x)
 return h.hexdigest()
def durable(path,raw):
 if path.exists():assert path.read_bytes()==raw;return
 with path.open('xb')as f:f.write(raw);f.flush();os.fsync(f.fileno());fcntl.fcntl(f.fileno(),51)
def backup(name,label):
 record=ops('pack',name,'--label',label);pack=json.loads(fetch(record['pack']['path']));assert pack['run_id']==name and pack['label']==label
 assert re.fullmatch('/tmp/gx1_'+re.escape(name)+'_'+label+r'[.]tar[.]gz',pack['archive'])
 folder=B/(name+'_'+label);folder.mkdir(exist_ok=False);archive=folder/'EVIDENCE.tar.gz';assert shutil.disk_usage(folder).free>=pack['archive_bytes']+8*1024**3
 p=subprocess.Popen(['ssh','gx1-3090','wsl -- bash -lc "base64 '+pack['archive']+'"'],stdout=subprocess.PIPE);carry=b''
 try:
  with archive.open('xb')as f:
   while True:
    chunk=p.stdout.read(1024*1024)
    if not chunk:break
    encoded=carry+b''.join(chunk.split());n=len(encoded)//4*4
    if n:f.write(base64.b64decode(encoded[:n],validate=True))
    carry=encoded[n:]
   assert not carry and p.wait()==0;f.flush();os.fsync(f.fileno());fcntl.fcntl(f.fileno(),51)
 finally:
  if p.poll()is None:p.terminate();p.wait()
 assert archive.stat().st_size==pack['archive_bytes']and sha(archive)==pack['sha256']
 seen=set()
 with tarfile.open(archive,'r:gz')as t:
  first=t.next();assert first.name=='MANIFEST.json'and first.isfile();raw=t.extractfile(first).read();assert hashlib.sha256(raw).hexdigest()==pack['manifest_sha256'];manifest=json.loads(raw);expected={v['member']:v for v in manifest['files']};assert len(expected)==pack['files']
  for member in t:
   if member.name=='MANIFEST.json':continue
   assert member.isfile()and member.name in expected and member.name not in seen;seen.add(member.name);v=expected[member.name];h=hashlib.sha256();size=0
   stream=t.extractfile(member)
   for data in iter(lambda:stream.read(1024*1024),b''):h.update(data);size+=len(data)
   assert size==member.size==v['bytes']and h.hexdigest()==v['sha256']
   if Path(v['path']).suffix in('.pt','.npz','.npy','.parquet','.safetensors'):
    assert label=='FINAL'and Path(v['path']).parent==Path('/home/andre2/GX1_RUNS')/name and re.fullmatch(r'(INITIAL|CURSOR[0-9]{6}|UPDATE[0-9]{6}|EPOCH[0-9]{3}_(PRE_VAL|COMPLETE))[.]pt',Path(v['path']).name)
 assert seen==set(expected)
 receipt={'schema_version':'gx1_native_ta_campaign_separate_disk_receipt_v1','run_id':name,'label':label,
  'observed_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'archive_path':str(archive),'archive_bytes':pack['archive_bytes'],'archive_sha256':pack['sha256'],
  'manifest_sha256':pack['manifest_sha256'],'members_verified':len(seen),'separate_mac_disk':True,'F_FULLFSYNC':True,'independent_member_readback':True,'raw_input_payloads_copied':False,'candidate_checkpoint_produced':label=='FINAL'}
 durable(folder/'MANIFEST.json',raw);durable(folder/'RECEIPT.json',(json.dumps(receipt,indent=2,sort_keys=True)+'\n').encode());fd=os.open(folder,os.O_RDONLY);os.fsync(fd);os.close(fd)
 registration=base64.b64encode(json.dumps({'receipt':receipt,'manifest':manifest}).encode()).decode();path='/tmp/gx1_'+name+'_'+label+'_REGISTRATION.json'
 remote("set -e\npython3 - <<'GX1_REG'\nfrom pathlib import Path\nimport base64\np=Path("+repr(path)+");assert not p.exists();p.write_bytes(base64.b64decode("+repr(registration)+"))\nGX1_REG\n")
 return ops('register',name,'--label',label,'--registration',path)
def launch(name,binding,preflight):
 log=E+'/'+name+('_PREFLIGHT_LAUNCH.log'if preflight else'_ACTUAL_LAUNCH.log')
 command=['bash','scripts/gx1_capped_run.sh','--class','trainer','--mem','20G','--swap','512M','--',R+'/.venv/bin/python','-m',MODULE,FLAGS[0],binding['path'],FLAGS[1],binding['sha256']]+(['--preflight']if preflight else[])
 script='cd '+shlex.quote(R)+'\n'+shlex.join(command)+' >'+shlex.quote(log)+' 2>&1\nrc=$?\nprintf \'{"exit_code":%s}\\n\' "$rc"\nexit 0\n'
 p=remote(script);return last_json(p)['exit_code'],log
def one(role,name,parent=None):
 assert re.fullmatch(r'NATIVE_V3_M5_TECHNICAL_ONLY_CAMPAIGN_[A-Z_]+_20261129_[0-9]{3}',name)
 args=['--role',role]+(['--parent',parent]if parent else[]);prepared=ops('prepare',name,*args);binding=prepared['plan']
 code,log=launch(name,binding,True);assert code==0,'PREFLIGHT_REJECTED_'+name
 ops('record_preflight',name,'--launch-log',log,'--exit-code',str(code));backup(name,'SOURCE');ops('admit',name)
 code,log=launch(name,binding,False)
 closed=ops('close',name,'--launch-log',log,'--exit-code',str(code));backup(name,'FINAL')
 return closed
def main():
 a=argparse.ArgumentParser();a.add_argument('--role',choices=['epoch','resume','qualification_reference','qualification_interrupted','qualification_cold']);a.add_argument('--run-id');a.add_argument('--parent');a.add_argument('--campaign',action='store_true');v=a.parse_args()
 assert sys.platform=='darwin'and B.is_dir()
 lock=B/'NATIVE_TA_30EPOCH_CONTROLLER.lock'
 with lock.open('a+')as handle:
  fcntl.flock(handle,fcntl.LOCK_EX|fcntl.LOCK_NB)
  if not v.campaign:
   assert v.role and v.run_id;print(json.dumps(one(v.role,v.run_id,v.parent)));return
  assert not any([v.role,v.run_id])
  # Every new segment is independently preflighted, backed up and admitted.
  status=ops('status','NATIVE_V3_M5_TECHNICAL_ONLY_CAMPAIGN_EPOCH_20261129_000');registry=status['registry'];sequence=status['next_sequence']
  if registry is None:assert v.parent is None;parent=None;completed=0
  else:
   if registry['phase']in('EARLY_STOP','MAX_EPOCHS'):print(json.dumps({'already_terminal':registry}));return
   parent=registry['latest_checkpoint']['path'];assert v.parent is None or v.parent==parent;completed=registry['completed_epochs']
  required=max(13*1024**3,(128*1024**3*(30-completed)+29)//30)
  assert shutil.disk_usage(B).free>=required,'Insufficient separate-disk capacity for remaining campaign checkpoints'
  for number in range(completed+1,31):
   role='epoch'if parent is None else'resume';token='EPOCH'if parent is None else'RESUME'
   name='NATIVE_V3_M5_TECHNICAL_ONLY_CAMPAIGN_'+token+'_20261129_%03d'%sequence;sequence+=1
   result=one(role,name,parent);report=result['report']
   if report is None:
    print(json.dumps({'stopped_failed_segment':name,'registry':result['registry']}),flush=True)
    raise RuntimeError('Interrupted segment preserved and FINAL-backed; resume only from registered LAST with a new exact plan')
   state=report['state'];assert state['completed_epochs']==number
   print(json.dumps({'segment':name,'completed_epochs':number,'phase':state['phase'],'best_epoch':state['best_epoch'],'best_metric':state['best_metric'],'bad_epochs':state['bad_epochs']}),flush=True)
   if state['phase']in('EARLY_STOP','MAX_EPOCHS'):return
   assert state['phase']=='EPOCH_COMPLETE';parent=report['last_checkpoint']['path']
  raise AssertionError('Campaign failed to close at maximum')
if __name__=='__main__':main()

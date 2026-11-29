"""Scope/CLI file regressions; process and hardware admission are separate tests."""
from copy import deepcopy
from datetime import datetime, timezone
from hashlib import sha256
import io
import json
from pathlib import Path
import tempfile
import unittest
from contextlib import redirect_stdout, redirect_stderr
from unittest.mock import patch

from gx1.contracts import local_power_benchmark_v1 as owner


class PowerScopeLifecycleTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.now = datetime(2026, 9, 9, 0, 1, tzinfo=timezone.utc)
        self.repo = Path(owner.__file__).resolve().parents[2]

    def write(self, path, value):
        raw = (json.dumps(value, sort_keys=True) + '\n').encode()
        path.write_bytes(raw)
        return sha256(raw).hexdigest()

    def fixture(self, target=200, kind="smoke_comparison"):
        candidate = kind == "candidate_continuation"
        geometry = owner._SCOPE_KINDS[kind]
        recipe = {'profile': geometry['profile'], 'run_id': 'SYNTHETIC_POWER_TEST',
            'source_commit': 'a' * 40, 'out_bundle_dir': str(self.root / 'bundle'),
            'trainer_cli': {'execution_tier': 'canonical', 'device': 'cuda',
                'precision_policy': owner.FIXED['precision_policy'],
                'subsample_rows': geometry['subsample_rows'],
                'batch_size': 8, 'grad_accum_steps': 1,
                'epochs': geometry['epochs'],
                'num_workers': 0, 'train_time_window': None}}
        recipe_path = self.root / 'recipe.json'
        recipe_hash = self.write(recipe_path, recipe)
        candidate_gate_hash = None
        candidate_budget_hash = None
        if candidate:
            candidate_gate_hash = self.write(self.root / 'gate.json', {'kind': 'gate'})
            candidate_budget_hash = self.write(self.root / 'budget.json', {'kind': 'budget'})
        scope = {**deepcopy(owner._scope_fixed(kind, target)),
            'scope_id': '12345678-1111-2222-3333-123456789abc',
            'operator_action_id': '87654321-1111-2222-3333-123456789abc',
            'created_utc': '2026-09-09T00:00:00Z',
            'expires_utc': ('2026-09-09T01:40:00Z' if candidate
                            else '2026-09-09T00:30:00Z'),
            'source_commit': recipe['source_commit'], 'recipe_sha256': recipe_hash,
            'baseline_reference_report_sha256': 'c' * 64, 'run_id': recipe['run_id'],
            'candidate_gate_sha256': candidate_gate_hash,
            'candidate_execution_budget_sha256': candidate_budget_hash}
        directory = self.root / scope['scope_id']; directory.mkdir()
        scope_path = directory / 'scope.json'; scope_hash = self.write(scope_path, scope)
        receipt = {'schema_version': owner.RECEIPT_SCHEMA, 'scope_id': scope['scope_id'],
            'operator_action_id': scope['operator_action_id'], 'scope_sha256': scope_hash,
            'gpu_uuid': scope['gpu_uuid'], 'source_commit': scope['source_commit'],
            'recipe_sha256': recipe_hash, 'run_id': scope['run_id'], 'phase': 'active', 'reason': '',
            'expires_utc': scope['expires_utc'], 'observed_utc': '2026-09-09T00:01:00.0000000Z',
            'keeper_pid': 42, 'requested_power_limit_w': target,
            'baseline_restoration': None, 'training_launch_authority': False}
        self.write(directory / 'receipt.json', receipt)
        token = {'schema_version': 'gx1_power_benchmark_consumed_operator_token_draft_v1',
            'scope_id': scope['scope_id'], 'operator_action_id': scope['operator_action_id'],
            'scope_sha256': scope_hash, 'keeper_pid': 42, 'reusable': False,
            'consumed_utc': receipt['observed_utc']}
        self.write(directory / 'consumed.json', token)
        self.write(self.root / ('operator-' + scope['operator_action_id'] + '.consumed.json'), token)
        return scope_path, scope_hash, recipe_path, recipe_hash, recipe, receipt

    def read(self, f):
        return owner.read_active_benchmark(f[0], f[1], recipe_path=f[2], recipe_sha256=f[3],
            now_utc=self.now, scope_root=self.root, expected_keeper_pid=42)

    def test_active_reference_and_treatment_use_exact_same_geometry(self):
        f = self.fixture(160)
        self.assertEqual(self.read(f)[0]['target_power_limit_w'], 160)
        f[5]['requested_power_limit_w'] = 200
        self.write(f[0].parent / 'receipt.json', f[5])
        with self.assertRaises(ValueError): self.read(f)


    def test_candidate_continuation_binds_gate_budget_and_longer_scope(self):
        f = self.fixture(kind="candidate_continuation")
        self.assertEqual(self.read(f)[0]["authority"]["candidate_continuation"], True)
        command = [str(self.repo / ".venv/bin/python"), "-m",
                   "gx1.models.entry_v10.entry_v10_ctx_train_v3", "--train"]
        values = {
            "--profile": "candidate", "--execution-tier": "canonical",
            "--device": "cuda", "--precision-policy": owner.FIXED["precision_policy"],
            "--batch_size": "8", "--epochs": "30", "--grad-accum-steps": "1",
            "--subsample-rows": "0", "--run-id": f[4]["run_id"],
            "--recipe-audit-json": str(f[2]), "--recipe-audit-sha256": f[3],
            "--out_bundle_dir": f[4]["out_bundle_dir"],
            "--candidate-gate-json": str(self.root / "gate.json"),
            "--candidate-gate-sha256": self.read(f)[0]["candidate_gate_sha256"],
            "--candidate-execution-budget-json": str(self.root / "budget.json"),
            "--candidate-execution-budget-sha256": self.read(f)[0]["candidate_execution_budget_sha256"],
        }
        for key, value in values.items():
            command.extend((key, value))
        owner.require_benchmark_command(
            command, scope=self.read(f)[0], recipe_path=f[2], recipe_sha256=f[3],
            recipe=f[4], repo=self.repo,
        )
        changed = list(command)
        changed[changed.index("--candidate-execution-budget-sha256") + 1] = "f" * 64
        with self.assertRaises(ValueError):
            owner.require_benchmark_command(
                changed, scope=self.read(f)[0], recipe_path=f[2],
                recipe_sha256=f[3], recipe=f[4], repo=self.repo,
            )

    def test_stale_or_restarted_keeper_rejected(self):
        f = self.fixture()
        for key, value in [('keeper_pid', 43), ('observed_utc', '2026-09-09T00:00:44.0000000Z')]:
            changed = {**f[5], key: value}
            self.write(f[0].parent / 'receipt.json', changed)
            with self.assertRaises(ValueError): self.read(f)

    def test_close_intent_rejects_an_otherwise_fresh_receipt(self):
        f = self.fixture(); self.read(f)
        owner._write_once(f[0].parent / 'close.json', {'reason': 'test'})
        with self.assertRaises(ValueError): self.read(f)

    def test_duplicate_json_and_atomic_token_replacement_rejected(self):
        path = self.root / 'token.json'
        owner._write_once(path, {'value': 1})
        with self.assertRaises(FileExistsError): owner._write_once(path, {'value': 2})
        self.assertEqual(owner._read_json(path), {'value': 1})
        path.write_text('{"value":1,"value":2}')
        with self.assertRaises(ValueError): owner._read_json(path)

    def test_installed_owner_bytes_must_match_recipe(self):
        bindings = {}
        for key, filename in [('windows_power_keeper', 'GX1-ApplyGpuPowerLimit.ps1'),
                              ('windows_power_benchmark_scope', 'GX1-PowerBenchmarkScope.ps1')]:
            raw = ('# synthetic ' + key).encode()
            (self.root / filename).write_bytes(raw)
            bindings[key] = {'sha256': sha256(raw).hexdigest()}
        recipe = {'source_bindings': bindings}
        owner.require_installed_benchmark_sources(recipe, install_root=self.root)
        (self.root / 'GX1-ApplyGpuPowerLimit.ps1').write_text('# changed')
        with self.assertRaises(ValueError):
            owner.require_installed_benchmark_sources(recipe, install_root=self.root)

    def test_claim_heartbeat_close_and_single_use(self):
        f = self.fixture()
        real_active = owner.read_active_benchmark
        real_path = owner._require_scope_path
        fixed_now = self.now
        class Frozen(datetime):
            @classmethod
            def now(cls, tz=None): return cls.fromisoformat(fixed_now.isoformat())
        command = [str(self.repo / '.venv/bin/python'), '-m',
                   'gx1.models.entry_v10.entry_v10_ctx_train_v3', '--train']
        values = {'--profile':f[4]['profile'], '--execution-tier':'canonical', '--device':'cuda',
            '--precision-policy':owner.FIXED['precision_policy'], '--batch_size':'8',
            '--epochs':str(f[4]['trainer_cli']['epochs']), '--grad-accum-steps':'1',
            '--subsample-rows':str(f[4]['trainer_cli']['subsample_rows']),
            '--run-id':f[4]['run_id'], '--recipe-audit-json':str(f[2]),
            '--recipe-audit-sha256':f[3], '--out_bundle_dir':f[4]['out_bundle_dir']}
        for k, v in values.items(): command.extend((k, v))
        identity = {'guard_pid': 123, 'guard_start_ticks': 456}
        def active(p, h, **kw): return real_active(p, h, **{**kw, 'scope_root': self.root})
        def scope_path(p, s, **kw): return real_path(p, s, scope_root=self.root)
        def run(action):
            args = [action, '--scope-json', str(f[0]), '--scope-sha256', f[1]]
            if action in ('inspect', 'claim'): args += ['--', *command]
            with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
                return owner.benchmark_cli(args)
        with patch.object(owner, 'datetime', Frozen), patch.object(owner, '_uptime', return_value=100), \
             patch.object(owner, '_parent_identity', return_value=identity), \
             patch.object(owner, '_require_guard_admission', return_value=identity), \
             patch.object(owner, 'require_clean_benchmark_source'), \
             patch.object(owner, 'require_installed_benchmark_sources'), \
             patch.object(owner, '_require_scope_path', side_effect=scope_path), \
             patch.object(owner, 'read_active_benchmark', side_effect=active):
            for action, status in [('inspect', 0), ('claim', 0), ('heartbeat', 0),
                                   ('claim', 75), ('close', 0), ('heartbeat', 75), ('claim', 75)]:
                self.assertEqual(run(action), status, action)



class NativeTaPowerScopeTests(unittest.TestCase):
    write=PowerScopeLifecycleTests.write

    def setUp(self):
        PowerScopeLifecycleTests.setUp(self)
        self.now=datetime(2026,11,29,0,1,tzinfo=timezone.utc)

    def native_fixture(self,power=200):
        scope=owner.native_ta_scope_fixed(power)
        scope.update(scope_id='12345678-1111-2222-3333-123456789abc',
            operator_action_id='87654321-1111-2222-3333-123456789abc',
            created_utc='2026-11-29T00:00:00Z',expires_utc='2026-11-29T00:30:00Z',
            source_commit='a'*40,recipe_sha256='b'*64,
            plan={'path':str(self.repo/'configs/research'/(owner.NATIVE_TA_RUNS[power]+'.json')),'sha256':'b'*64})
        execution={'outer_seconds':1800,'internal_seconds':1770,'GPU_power_limit_W':250,
            'GPU_draw_stop_W':250,'GPU_core_stop_C':75,'GPU_memory_stop_C':80,
            'cuda_peak_reserved_bytes_max':12884901888,'CPU_stop_C':80,'CPU_package_stop_W':125,
            'host_min_available_bytes':8589934592,'host_min_commit_headroom_bytes':8589934592}
        plan={'schema_version':'gx1_native_ta_performance_benchmark_v1',
            'run_id':scope['run_id'],'stage':scope['run_id'].lower(),'lane':'performance',
            'power_w':power,'source_commit':scope['source_commit'],'protocol':deepcopy(owner.NATIVE_TA_PROTOCOL),
            'parent_MAIN_plan':deepcopy(owner.NATIVE_TA_PARENT),
            'output_root':'/home/andre2/GX1_RUNS/'+scope['run_id'],'execution':execution}
        return scope,plan

    def validate(self,scope):
        return owner.validate_native_ta_scope(scope,now_utc=self.now,
            expected_source_commit='a'*40,expected_plan_sha256='b'*64)

    def test_native_scope_keeps_exact_current_guards_and_separate_legacy_policy(self):
        for power in (200,250):
            scope,plan=self.native_fixture(power)
            self.assertEqual(self.validate(scope)['scope']['target_power_limit_w'],power)
            owner.require_native_ta_plan_geometry(scope,plan)
            self.assertEqual(scope['baseline_power_limit_w'],200)
            self.assertEqual(scope['draw_stop_w'],250)
        self.assertEqual(owner._scope_fixed('smoke_comparison',200)['baseline_power_limit_w'],160)
        with self.assertRaises(ValueError):
            owner.validate_scope(scope,now_utc=self.now,expected_source_commit='a'*40,
                expected_recipe_sha256='f'*64,expected_baseline_report_sha256='c'*64)

    def test_native_scope_rejects_changed_fields_binding_boolean_and_authority(self):
        scope,_=self.native_fixture()
        for key,value in [('target_power_limit_w',True),('target_power_limit_w',300),
            ('baseline_power_limit_w',160),('draw_stop_w',260),('core_stop_c',80),
            ('optimizer_updates',10),('model_forwards',17),('checkpoint_samples',16),
            ('outer_seconds',1801),('recipe_sha256','f'*64),('source_commit','f'*40),
            ('authority',{**scope['authority'],'test_access':True}),
            ('authority',{**scope['authority'],'short_power_comparison':1}),
            ('protocol',{**scope['protocol'],'sha256':'f'*64}),
            ('plan',{**scope['plan'],'path':'/tmp/rebound.json'}),
            ('expires_utc','2026-11-29T00:30:01Z'),('expires_utc','2026-11-29T00:00:00Z')]:
            with self.subTest(key=key,value=value),self.assertRaises(ValueError):
                self.validate({**scope,key:value})
        with self.assertRaises(ValueError):self.validate({**scope,'extra':True})

    def test_native_plan_rejects_other_arm_or_weakened_hardware(self):
        scope,plan=self.native_fixture()
        for change in ({'power_w':250},{'run_id':owner.NATIVE_TA_RUNS[250]},
                       {'protocol':{**plan['protocol'],'sha256':'f'*64}},
                       {'execution':{**plan['execution'],'GPU_core_stop_C':80}}):
            with self.assertRaises(ValueError):owner.require_native_ta_plan_geometry(scope,{**plan,**change})

    def test_native_command_is_exact_and_preflight_is_explicit(self):
        scope,plan=self.native_fixture();command=[str(self.repo/'.venv/bin/python'),'-m',
            owner.NATIVE_TA_MODULE,owner.NATIVE_TA_FLAG,'b'*64]
        for args in (command,command+['--preflight']):
            owner.require_native_ta_command(args,scope=scope,plan_path=scope['plan']['path'],
                plan_sha256='b'*64,plan=plan,repo=self.repo)
        for args in (command+['--preflight','--preflight'],command+['--mode','main'],
                     [*command[:-1],'f'*64],command[:-1]):
            with self.assertRaises(ValueError):
                owner.require_native_ta_command(args,scope=scope,plan_path=scope['plan']['path'],
                    plan_sha256='b'*64,plan=plan,repo=self.repo)

    def test_native_source_check_uses_actual_inspection_dict_without_guard_recursion(self):
        from gx1.audit import measure_native_future_state_throughput_v1 as native
        scope,plan=self.native_fixture()
        binding={'path':str(owner.WINDOWS_SCOPE_ROOT/scope['scope_id']/'scope.json'),'sha256':'c'*64}
        for preflight in (True,False):
            result={'plan':scope['plan'],'plan_value':plan,'preflight':preflight,'power_scope':binding}
            with patch.object(native,'current_ta_performance_inspect',return_value=result,create=True)as inspect, \
                    patch.object(owner,'_read_json',return_value=scope):
                owner.require_clean_benchmark_source(self.repo,scope,preflight=preflight)
                inspect.assert_called_once_with(scope['plan']['sha256'],admitted=not preflight)
        with patch.object(native,'current_ta_performance_inspect',return_value=(plan,scope['plan']),create=True):
            with self.assertRaises(ValueError):owner.require_clean_benchmark_source(self.repo,scope)

    def test_native_keeper_receipt_reuses_exact_freshness_pid_and_closed_rejection(self):
        scope,plan=self.native_fixture(250)
        # A synthetic metadata-only plan path is substituted in this isolated
        # fixture; the production validator still requires its canonical path.
        plan_path=self.root/'plan.json';plan_sha=self.write(plan_path,plan)
        scope['recipe_sha256']=plan_sha;scope['plan']={'path':str(plan_path),'sha256':plan_sha}
        directory=self.root/scope['scope_id'];directory.mkdir();scope_path=directory/'scope.json'
        scope_sha=self.write(scope_path,scope)
        receipt={'schema_version':owner.RECEIPT_SCHEMA,'scope_id':scope['scope_id'],
            'operator_action_id':scope['operator_action_id'],'scope_sha256':scope_sha,
            'gpu_uuid':scope['gpu_uuid'],'source_commit':scope['source_commit'],
            'recipe_sha256':plan_sha,'run_id':scope['run_id'],'phase':'active','reason':'',
            'expires_utc':scope['expires_utc'],'observed_utc':'2026-11-29T00:01:00.0000000Z',
            'keeper_pid':42,'requested_power_limit_w':250,'baseline_restoration':None,
            'training_launch_authority':False}
        token={'schema_version':'gx1_power_benchmark_consumed_operator_token_draft_v1',
            'scope_id':scope['scope_id'],'operator_action_id':scope['operator_action_id'],
            'scope_sha256':scope_sha,'keeper_pid':42,'reusable':False,'consumed_utc':receipt['observed_utc']}
        self.write(directory/'receipt.json',receipt);self.write(directory/'consumed.json',token)
        self.write(self.root/('operator-'+scope['operator_action_id']+'.consumed.json'),token)
        with patch.object(owner,'validate_native_ta_scope',return_value={'scope':scope}):
            call=lambda:owner.read_active_native_ta_benchmark(scope_path,scope_sha,
                plan_path=plan_path,plan_sha256=plan_sha,now_utc=self.now,
                scope_root=self.root,expected_keeper_pid=42)
            self.assertEqual(call()[2]['keeper_pid'],42)
            self.write(directory/'receipt.json',{**receipt,'keeper_pid':43})
            with self.assertRaises(ValueError):call()
            self.write(directory/'receipt.json',{**receipt,'observed_utc':'2026-11-29T00:00:44.0000000Z'})
            with self.assertRaises(ValueError):call()
            self.write(directory/'receipt.json',receipt);self.write(directory/'close.json',{'reason':'test'})
            with self.assertRaises(ValueError):call()

    def test_native_cli_inspect_claim_heartbeat_close_is_one_use(self):
        scope,plan=self.native_fixture(250);directory=self.root/scope['scope_id'];directory.mkdir()
        path=directory/'scope.json';digest=self.write(path,scope)
        receipt={'keeper_pid':42}
        command=[str(self.repo/'.venv/bin/python'),'-m',owner.NATIVE_TA_MODULE,
            owner.NATIVE_TA_FLAG,scope['plan']['sha256']]
        now=self.now
        class Frozen(datetime):
            @classmethod
            def now(cls,tz=None):return cls.fromisoformat(now.isoformat())
        identity={'guard_pid':123,'guard_start_ticks':456};real_path=owner._require_scope_path
        def active(*args,**kwargs):
            if (directory/'close.json').exists():raise ValueError('Closed native TA scope')
            return scope,plan,receipt
        def scope_path(p,s,**kwargs):return real_path(p,s,scope_root=self.root)
        def run(action):
            args=[action,'--scope-json',str(path),'--scope-sha256',digest]
            if action in ('inspect','claim'):args+=['--',*command]
            with redirect_stdout(io.StringIO()),redirect_stderr(io.StringIO()):return owner.benchmark_cli(args)
        with patch.object(owner,'datetime',Frozen),patch.object(owner,'_uptime',return_value=100), \
                patch.object(owner,'_parent_identity',return_value=identity), \
                patch.object(owner,'_require_guard_admission',return_value=identity), \
                patch.object(owner,'require_clean_benchmark_source'), \
                patch.object(owner,'require_installed_benchmark_sources'), \
                patch.object(owner,'_require_scope_path',side_effect=scope_path), \
                patch.object(owner,'read_active_benchmark',side_effect=active):
            for action,status in [('inspect',0),('claim',0),('heartbeat',0),
                    ('claim',75),('close',0),('heartbeat',75),('claim',75)]:
                self.assertEqual(run(action),status,action)
        claim=owner._read_json(directory/'linux-claim.json')
        self.assertEqual(claim['recipe_sha256'],scope['plan']['sha256'])
        self.assertEqual(claim['deadline_uptime'],1840)

    def test_native_inspect_cli_bootstraps_only_its_owner_repo_under_isolated_python(self):
        import subprocess
        scope,plan=self.native_fixture(200)
        # Exercise the actual CLI dispatcher in a genuinely isolated process.
        # The native model inspector alone is replaced with a metadata fixture:
        # importing the real gx1 package must still resolve via the owner root.
        script=r'''import importlib.abc,importlib.util,json,sys
from pathlib import Path
fixture=json.load(sys.stdin);repo=Path(fixture['repo']);owner_path=Path(fixture['owner'])
assert sys.flags.isolated==1 and str(repo)not in sys.path
spec=importlib.util.spec_from_file_location('isolated_power_owner',owner_path)
power=importlib.util.module_from_spec(spec);spec.loader.exec_module(power)
scope,plan=fixture['scope'],fixture['plan'];calls=[]
binding={'path':str(power.WINDOWS_SCOPE_ROOT/scope['scope_id']/'scope.json'),'sha256':'c'*64}
class NativeLoader(importlib.abc.Loader):
 def create_module(self,spec):return None
 def exec_module(self,module):
  def inspect(digest,admitted=False):
   calls.append((digest,admitted))
   return {'plan':scope['plan'],'plan_value':plan,'power_scope':binding,'preflight':not admitted}
  module.current_ta_performance_inspect=inspect
class NativeFinder(importlib.abc.MetaPathFinder):
 def find_spec(self,fullname,path=None,target=None):
  if fullname==power.NATIVE_TA_MODULE:return importlib.util.spec_from_loader(fullname,NativeLoader())
sys.meta_path.insert(0,NativeFinder())
power._read_json=lambda *args,**kwargs:scope
power.read_active_benchmark=lambda *args,**kwargs:(scope,plan,{'keeper_pid':42})
power.require_installed_benchmark_sources=lambda plan:None
command=[str(repo/'.venv/bin/python'),'-m',power.NATIVE_TA_MODULE,power.NATIVE_TA_FLAG,scope['plan']['sha256'],'--preflight']
status=power.benchmark_cli(['inspect','--scope-json',binding['path'],'--scope-sha256',binding['sha256'],'--',*command])
assert status==0 and calls==[(scope['plan']['sha256'],False)]
import gx1
assert Path(gx1.__file__).resolve()==repo/'gx1/__init__.py'
assert 'torch'not in sys.modules
print(json.dumps({'isolated':True,'owner_package_origin_verified':True,'metadata_inspect_only':True,'torch_imported':False}))
'''
        payload={'repo':str(self.repo),'owner':str(Path(owner.__file__).resolve()),'scope':scope,'plan':plan}
        result=subprocess.run([str(self.repo/'.venv/bin/python'),'-I','-B','-c',script],
            input=json.dumps(payload),text=True,capture_output=True)
        self.assertEqual(result.returncode,0,result.stdout+result.stderr)
        self.assertEqual(json.loads(result.stdout.splitlines()[-1]),{
            'isolated':True,'owner_package_origin_verified':True,'metadata_inspect_only':True,'torch_imported':False})

    def test_native_windows_parser_loop_and_exact_200w_restore_are_metadata_only(self):
        import base64,subprocess
        executable=Path('/mnt/c/Windows/System32/WindowsPowerShell/v1.0/powershell.exe')
        if not executable.exists():self.skipTest('Windows PowerShell unavailable')
        scope,_=self.native_fixture(250)
        # Dot sourcing only defines functions. Hardware setters/telemetry/logging
        # are replaced before exercising restoration and no keeper is armed.
        encoded=json.dumps(scope)
        helper=r'\\wsl.localhost\Ubuntu-22.04\home\andre2\src\GX1_CURRENT\scripts\windows\GX1-PowerBenchmarkScope.ps1'
        script=r'''$ErrorActionPreference='Stop'
. '__HELPER__'
$v='__JSON__'|ConvertFrom-Json
$n=[datetime]::Parse('2026-11-29T00:01:00Z').ToUniversalTime()
$r=ConvertFrom-Gx1PowerBenchmarkScope -Value $v -NowUtc $n -ExpectedSourceCommit $v.source_commit -ExpectedRecipeSha256 $v.recipe_sha256 -ExpectedBaselineReportSha256 $v.protocol.sha256
if($r.scope.target_power_limit_w -ne 250 -or $r.physical_power_changed){throw 'native metadata parser mismatch'}
$d=Get-Gx1BenchmarkLoopDecision -Phase active -TargetPowerLimit 250 -BaselinePowerLimit 200 -ScopeValidated $true -FreshOperatorTokenConsumed $true -Expired $true
if($d.next_phase -cne 'closing' -or $d.requested_power_limit_w -ne 200){throw 'native expiry baseline mismatch'}
$bad=$v|ConvertTo-Json -Depth 8|ConvertFrom-Json;$bad.target_power_limit_w=300;$rejected=$false
try{ConvertFrom-Gx1PowerBenchmarkScope -Value $bad -NowUtc $n -ExpectedSourceCommit $v.source_commit -ExpectedRecipeSha256 $v.recipe_sha256 -ExpectedBaselineReportSha256 $v.protocol.sha256|Out-Null}catch{$rejected=$true}
if(-not $rejected){throw 'native invalid power accepted'}
function Set-Gx1PowerLimit{param($Config);return [pscustomobject]@{gpu_uuid=$Config.expected_gpu_uuid;power_limit_w=[double]$Config.power_limit_w;observed_utc='2026-11-29T00:01:00.0000000Z'}}
function Write-Gx1GuardLog{param($Message)}
function Stop-Gx1TelemetryBridge{param($Config);throw 'unexpected telemetry stop in synthetic success'}
$b=[pscustomobject]@{power_limit_w=200;expected_gpu_uuid=$v.gpu_uuid}
$restored=Restore-Gx1BenchmarkBaseline -BaselineConfig $b -ScopeId $v.scope_id -Reason completed -ExpectedBaselinePowerLimitW 200
if($restored.observed_power_limit_w -ne 200 -or $restored.learning_resume_authorized){throw 'native restore mismatch'}
$legacy=Get-Gx1BenchmarkLoopDecision -Phase active -TargetPowerLimit 200 -ScopeValidated $true -FreshOperatorTokenConsumed $true -Expired $true
if($legacy.requested_power_limit_w -ne 160){throw 'legacy baseline changed'}
@{native_parse=$true;expiry_restore_w=200;restore_w=$restored.observed_power_limit_w;legacy_restore_w=$legacy.requested_power_limit_w;physical_hardware_changed=$false}|ConvertTo-Json -Compress
'''.replace('__HELPER__',helper).replace('__JSON__',encoded)
        result=subprocess.run([str(executable),'-NoProfile','-NonInteractive','-ExecutionPolicy','Bypass','-EncodedCommand',
            base64.b64encode(script.encode('utf-16-le')).decode()],capture_output=True,text=True)
        self.assertEqual(result.returncode,0,result.stderr)
        self.assertEqual(json.loads(result.stdout)['restore_w'],200)


if __name__ == '__main__':
    unittest.main()

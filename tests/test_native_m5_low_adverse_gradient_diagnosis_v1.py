"""Focused metadata/guard/one-shot tests; synthetic payloads only."""
import copy
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest
import torch

from gx1.audit import native_m5_low_adverse_gradient_diagnosis_v1 as owner


def test_metadata_only_rejects_payload_model_and_CUDA():
    with owner.metadata_only():
        for call in (lambda: np.load("forbidden.npz"),
                     lambda: torch.load("forbidden.pt"),
                     lambda: torch.nn.Linear(1, 1),
                     lambda: torch.cuda._lazy_init()):
            with pytest.raises(RuntimeError, match="FORBIDDEN"):
                call()


def synthetic_source(monkeypatch, tmp_path):
    shell = "scripts/gx1_capped_run.sh"
    (tmp_path / "scripts").mkdir()
    before = "original source\n"
    fragments = [{"label": str(i), "exact_text": "addition" + str(i) + "\n"} for i in range(5)]
    after = before + "".join(v["exact_text"] for v in fragments)
    (tmp_path / shell).write_text(after)
    parent = {f"owner{i}.py": "a"*64 for i in range(259)}
    parent[shell] = hashlib.sha256(before.encode()).hexdigest()
    current = {**parent, **dict.fromkeys(owner.NEW_SOURCES, "b"*64)}
    current[shell] = hashlib.sha256(after.encode()).hexdigest()
    delta = {"schema_version": "gx1_M5_gradient_exact_launch_only_source_delta_v1",
             "before_sha256": parent[shell], "after_sha256": current[shell], "fragments": fragments}
    monkeypatch.setattr(owner.base, "REPO", tmp_path)
    monkeypatch.setattr(owner, "_read", lambda ref: copy.deepcopy(delta))
    return parent, current, delta


def test_exact_source_projection_preserves_all_old_bytes(monkeypatch, tmp_path):
    parent, current, _ = synthetic_source(monkeypatch, tmp_path)
    result = owner.source_compatibility(parent, current)
    assert result["previous_owners"] == 260
    assert result["unchanged_nonlauncher_sources"] == 259
    assert result["exact_additive_launch_fragments"] == 5


@pytest.mark.parametrize("change", ["old_owner", "missing_new", "extra_owner", "duplicate_fragment", "before_hash", "after_hash"])
def test_source_projection_rejects_tamper(monkeypatch, tmp_path, change):
    parent, current, delta = synthetic_source(monkeypatch, tmp_path)
    if change == "old_owner": current["owner0.py"] = "c"*64
    elif change == "missing_new": current.pop(next(iter(owner.NEW_SOURCES)))
    elif change == "extra_owner": current["unbound.py"] = "c"*64
    elif change == "duplicate_fragment": delta["fragments"][1] = copy.deepcopy(delta["fragments"][0])
    elif change == "before_hash": delta["before_sha256"] = "c"*64
    elif change == "after_hash": delta["after_sha256"] = "c"*64
    with pytest.raises(RuntimeError):
        owner.source_compatibility(parent, current)


def gate_fixture(monkeypatch):
    binding = {"path": str(owner.EVIDENCE / (owner.NAME+"_PLAN.json")), "sha256": "a"*64}
    qref = {"path": "/synthetic/sourceq.json", "sha256": "b"*64}
    plan = {"name": owner.NAME, "stage": owner.NAME.lower(), "source_owners": {"source.py": "c"*64}}
    gate = {"status": "PREPARED_NOT_ADMITTED", "execution_authorized": False, "plan": binding,
        "training_authorized": False, "scientific_fit_authorized": False,
        "relaunch_authorized": False, "TEST_authorized": False,
        "max_invocations": 1, "claimed_invocations": 0, "completed_invocations": 0,
        "remaining_invocations": 0, "source_qualification": qref}
    node = {"jobs": {owner.ROLE: {"stage": plan["stage"], "plan": binding}},
            "source_qualification": {owner.SCHEMA: qref}}
    policy = {**dict.fromkeys(owner.base.CLOSED_FLAGS, False), plan["stage"]: gate}
    q = {"status": "PASS_SCOPED_SOURCE_AND_FOCUSED_TESTS",
         "source_owner_scopes": {owner.SCHEMA: plan["source_owners"]}}
    monkeypatch.setattr(owner, "_scope", lambda policy, name=owner.NAME: node)
    monkeypatch.setattr(owner, "_read", lambda ref: copy.deepcopy(q))
    return policy, plan, binding, q


def test_prepared_gate_has_no_execution_authority(monkeypatch):
    policy, plan, binding, _ = gate_fixture(monkeypatch)
    owner.validate_gate(policy, plan, binding, admitted=False)
    with pytest.raises(RuntimeError, match="ONE_USE"):
        owner.validate_gate(policy, plan, binding, admitted=True)


@pytest.mark.parametrize("key,value", [("claimed_invocations",1),("completed_invocations",1),
    ("remaining_invocations",1),("max_invocations",2),("training_authorized",True),
    ("scientific_fit_authorized",True),("TEST_authorized",True),("relaunch_authorized",True),
    ("status","CLOSED_CONSUMED_COMPLETE")])
def test_gate_rejects_consumed_or_extra_authority(monkeypatch,key,value):
    policy, plan, binding, _ = gate_fixture(monkeypatch)
    policy[plan["stage"]][key] = value
    with pytest.raises(RuntimeError):
        owner.validate_gate(policy, plan, binding, admitted=False)


def test_gate_rejects_source_qualification_mismatch(monkeypatch):
    policy, plan, binding, q = gate_fixture(monkeypatch)
    q["source_owner_scopes"][owner.SCHEMA] = {}
    with pytest.raises(RuntimeError, match="SOURCE_QUALIFICATION"):
        owner.validate_gate(policy, plan, binding, admitted=False)


def captured_guard(monkeypatch, tmp_path):
    callbacks = []
    monkeypatch.setattr(owner.sys, "addaudithook", callbacks.append)
    refs = {key: {"path": str(tmp_path / (key + (".pt" if key=="checkpoint" else ".npz"))),
                  "sha256": "a"*64} for key in owner.PAYLOAD_KEYS}
    state = owner.payload_guard({"inputs": refs})
    return refs, callbacks[0], state


def test_payload_guard_allows_only_read_bound_four_containers(monkeypatch,tmp_path):
    refs, check, state = captured_guard(monkeypatch,tmp_path)
    for ref in refs.values():
        check("open",(ref["path"],"r",0))
    assert len(state["allowed_payload_paths"]) == 4
    assert state["physical_payload_opens"] == {v["path"]:1 for v in refs.values()}
    assert state["denied_attempts"] == 0


@pytest.mark.parametrize("mode,flags", [("w",0),("a",0),("r+",0),(None,os.O_RDWR),(None,os.O_WRONLY|os.O_CREAT)])
def test_bound_input_write_is_forbidden(monkeypatch,tmp_path,mode,flags):
    refs, check, state = captured_guard(monkeypatch,tmp_path)
    with pytest.raises(PermissionError):
        check("open",(refs["fit_arrays"]["path"],mode,flags))
    assert state["denied_attempts"] == 1


@pytest.mark.parametrize("name", ["SCORE2023.npz", "output.npz", ".output.npz.staging."+"a"*32,
                                 "unbound.pt", "raw.parquet"])
def test_unbound_or_output_binary_is_forbidden(monkeypatch,tmp_path,name):
    _, check, state = captured_guard(monkeypatch,tmp_path)
    with pytest.raises(PermissionError):
        check("open",(str(tmp_path/name),"r",0))
    assert state["denied_attempts"] == 1


def test_real_own_fit_decoder_afterhash_and_job_bookend_are_exactly_four_opens(tmp_path):
    path = tmp_path / "FIT_TARGETS.npz"
    array = np.arange(6,dtype=np.float64).reshape(3,2)
    np.savez_compressed(path, synthetic=array)
    script = """
import json
from pathlib import Path
from gx1.audit import native_m5_low_adverse_gradient_diagnosis_v1 as owner
from gx1.audit import native_m5_full_direction_study_v1 as old
from gx1.audit import native_m5_price_path_research_v1 as base
import numpy as np
p=Path(PATH)
a=np.arange(6,dtype=np.float64).reshape(3,2)
ref=base.ref(p)
plan={'inputs':{k:{'path':str(p.parent/(k+'.pt' if k=='checkpoint' else k+'.npz')),'sha256':'a'*64}
                for k in owner.PAYLOAD_KEYS}}
plan['inputs']['fit_arrays']=ref
guard=owner.payload_guard(plan)
value=old.decode_npz(ref,{'synthetic':{'dtype':a.dtype.str,'shape':list(a.shape),'sha256':base.digest(a)}})
assert base.ref(p)==ref  # explicit new post-decode bookend
assert base.ref(p)==ref  # whole-job final bookend
assert guard['physical_payload_opens']=={str(p):4},guard
assert np.array_equal(value['synthetic'],a)
print(json.dumps(guard))
""".replace("PATH",repr(str(path)))
    result = subprocess.run([sys.executable,"-c",script],capture_output=True,text=True)
    assert result.returncode == 0,result.stderr
    assert json.loads(result.stdout)["physical_payload_opens"] == {str(path):4}


def test_no_training_allows_only_bounded_grad_and_load(monkeypatch):
    counts = dict.fromkeys(("autograd_grad_calls","checkpoint_loads"),0)
    monkeypatch.setattr(torch,"load",lambda *a,**k:"synthetic-checkpoint")
    x=torch.tensor([2.],requires_grad=True)
    with owner.no_training(counts):
        assert torch.load("synthetic.pt")=="synthetic-checkpoint"
        with pytest.raises(RuntimeError,match="LOAD_LIMIT"):
            torch.load("second.pt")
        for _ in range(6):
            assert torch.autograd.grad(x.square().sum(),x)[0].item()==4
        with pytest.raises(RuntimeError,match="AUTOGRAD_LIMIT"):
            torch.autograd.grad(x.square().sum(),x)
        for call in (lambda:torch.save({},"forbidden.pt"),
                     lambda:x.sum().backward(),
                     lambda:torch.autograd.backward(x.sum()),
                     lambda:torch.optim.SGD([x],lr=1.),
                     lambda:owner.targets.fit_statistics()):
            with pytest.raises(RuntimeError,match="FORBIDDEN"):
                call()
    assert x.grad is None


def fake_run(monkeypatch,tmp_path):
    root=tmp_path/"new-run"
    binding={"path":str(tmp_path/"plan.json"),"sha256":"a"*64}
    policy_ref={"path":str(tmp_path/"policy.json"),"sha256":"b"*64}
    plan={"schema_version":owner.SCHEMA,"output_root":str(root),"limits":{"synthetic_work":0},
          "execution":{"internal_seconds":870}}
    guard={"denied_attempts":0,"physical_payload_opens":{}}
    bound={"plan_value":plan,"plan":binding,"policy":policy_ref,"payload_guard":guard}
    monkeypatch.setattr(owner,"_DIRECTION_FIREWALL",{"denied_attempts":0})
    monkeypatch.setattr(owner,"inspect",lambda *a,**k:bound)
    executions=[]
    def execution(*args,**kwargs):
        executions.append((args,kwargs))
        return {"actual_start_verified_before_NN":True}
    monkeypatch.setattr(owner.contract,"require_execution",execution)
    monkeypatch.setattr(owner,"_final_bookends",lambda *a:None)
    return root,binding,plan,executions


def test_preflight_invokes_guard_once_without_claim_payload_or_diagnose(monkeypatch,tmp_path):
    root,binding,_,calls=fake_run(monkeypatch,tmp_path)
    monkeypatch.setattr(owner,"diagnose",lambda *a:pytest.fail("preflight diagnosis"))
    result=owner.run(binding["path"],binding["sha256"],preflight=True)
    assert result["status"]=="PREFLIGHT_PASS_NO_CLAIM_NO_PAYLOAD_NO_MODEL"
    assert len(calls)==1 and not root.exists()


def test_execution_guard_failure_precedes_claim(monkeypatch,tmp_path):
    root,binding,_,_=fake_run(monkeypatch,tmp_path)
    def reject(*a,**k):raise RuntimeError("synthetic_guard_rejection")
    monkeypatch.setattr(owner.contract,"require_execution",reject)
    with pytest.raises(RuntimeError,match="guard_rejection"):
        owner.run(binding["path"],binding["sha256"])
    assert not root.exists()


def test_named_firewall_rejection_precedes_inspect(monkeypatch):
    monkeypatch.setattr(owner,"_DIRECTION_FIREWALL",None)
    monkeypatch.setattr(owner,"inspect",lambda *a,**k:pytest.fail("inspect before firewall"))
    with pytest.raises(RuntimeError,match="NAMED_FIREWALL"):
        owner.run("/unused","a"*64)


def test_actual_immutable_success_and_failure_reporting(monkeypatch,tmp_path):
    root,binding,_,calls=fake_run(monkeypatch,tmp_path)
    def diagnose(plan,reference,path,counts):
        for name in ("INPUT_QUALIFICATION.json","CHECKPOINT_AUTHENTICATION.json","GRADIENT_DIAGNOSIS.json"):
            owner.base.publish_json(path,name,{"synthetic":True,"plan":reference})
        return {"synthetic":True}
    monkeypatch.setattr(owner,"diagnose",diagnose)
    terminal=owner.run(binding["path"],binding["sha256"])
    assert terminal["status"]=="COMPLETE" and len(calls)==1
    assert {p.name for p in root.iterdir()}==set(owner.OUTPUTS)
    saved=json.loads((root/"RESULT.json").read_text())
    assert saved["training_performed"] is saved["TEST_accessed"] is False
    original_claim=(root/"CLAIM.json").read_bytes()
    def reject(*a,**k):raise RuntimeError("synthetic_count_or_payload_failure")
    nextroot=root.parent/"failed-run"
    monkeypatch.setattr(owner,"inspect",lambda *a,**k:{"plan_value":{
        "output_root":str(nextroot),"limits":{"synthetic_work":0},"execution":{"internal_seconds":870}},
        "plan":binding,"policy":{"path":"/synthetic/policy.json","sha256":"b"*64},
        "payload_guard":{"denied_attempts":0}})
    monkeypatch.setattr(owner,"diagnose",reject)
    with pytest.raises(RuntimeError,match="count_or_payload_failure"):
        owner.run(binding["path"],binding["sha256"])
    failed=json.loads((nextroot/"TERMINAL.json").read_text())
    assert failed["status"]=="FAILED_CONSUMED" and failed["exit_code"]==1
    assert failed["counts"]=={"synthetic_work":0}
    assert (root/"CLAIM.json").read_bytes()==original_claim
    assert not (nextroot/"RESULT.json").exists()


def test_consumed001_is_not_requalified_under_optimizer002_launcher():
    # The immutable original plan owns this historical ancestry. Current policy
    # correctly no longer carries consumed routes; it cannot qualify them again.
    original=owner._read(owner.base.ref(owner.EVIDENCE/(owner.NAME+"_PLAN.json")))
    frozen_plan=owner._read(original["inputs"]["parent_frozen2023_plan"])
    sources={**frozen_plan["source_owners"],
             **{name:owner.base.sha(owner.base.REPO/name) for name in owner.NEW_SOURCES}}
    sources["scripts/gx1_capped_run.sh"]=owner.base.sha(owner.base.REPO/"scripts/gx1_capped_run.sh")
    with owner.metadata_only(), pytest.raises(RuntimeError,match="EXACT_LAUNCH_DELTA"):
        owner.source_compatibility(frozen_plan["source_owners"],sources)
    assert len(sources)==268


def _price_restore_case(monkeypatch):
    from gx1.audit import native_m5_price_fact_study_v1 as price
    from tests.test_native_future_state_cuda_qualification_v1 import runtime as make_runtime
    runtime_metadata=make_runtime()
    # CUDA-only state/RNG observation is outside this smallCPU fixture. Keep
    # the actual runtime schema/compatibility functions entirely unpatched.
    monkeypatch.setattr(owner.core,'training_rng',lambda:{'torch_cpu':torch.get_rng_state().clone(),'torch_cuda':[]})
    monkeypatch.setattr(price._old(),'_state',lambda model:{'state':owner.core.state_sha(model.state_dict()),
        'cpu_rng':owner.core.state_sha(torch.get_rng_state()),'modes':{n:m.training for n,m in model.named_modules()},
        'grad_none':all(p.grad is None for p in model.parameters())})
    class Tiny(torch.nn.Module):
        def __init__(self):
            super().__init__();self.readout=torch.nn.Linear(2,1)
            self.register_buffer('immutable_unit',torch.ones(1))
        def trainable_named_parameters(self):return tuple(self.named_parameters())
    model=Tiny();trajectory={'runtime_compatibility':{k:runtime_metadata[k] for k in ('library_versions','gpu')},'schedule':{'synthetic':True}}
    monkeypatch.setattr(price,'_price_training_trajectory',lambda parent,names:copy.deepcopy(trajectory))
    monkeypatch.setattr(owner.train,'position',lambda schedule,cursor:{'cursor':cursor})
    outside={'buffers':'synthetic_exact'}
    monkeypatch.setattr(price._old(),'_outside',lambda model:copy.deepcopy(outside))
    state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
    state['readout.weight']+=.1
    checkpoint={'schema_version':'gx1_native_future_state_training_checkpoint_v1',
        'trajectory':trajectory,'producer':{'original_plan':copy.deepcopy(owner.contract.PRICE_SCI_PLAN)},
        'position':{'cursor':256},'model_state':state,'optimizer_state':{'opaque':torch.ones(2)},
        'scheduler_state':None,'rng_state':{'opaque':torch.arange(3)},'training':True,
        'optimizer_parameter_names':[n for n,p in model.trainable_named_parameters()],
        'steps':[{} for _ in range(256)],'scores':{}}
    receipt={'cursor':256,'proof':owner.train.checkpoint_proof(checkpoint),'outside':outside,
        'checkpoint':{'path':'/synthetic/CURSOR000256.pt','sha256':'a'*64}}
    return model,checkpoint,receipt,runtime_metadata


def test_price_full10_restore_preserves_opaque_optimizer_RNG_and_process_RNG(monkeypatch):
    model,checkpoint,receipt,runtime_metadata=_price_restore_case(monkeypatch)
    before=owner.train.checkpoint_proof(checkpoint);rng=torch.get_rng_state().clone()
    result=owner.restore_price_frozen(model,checkpoint,{},receipt,runtime_metadata)
    assert result['all10_authenticated_before_copy'] and result['all10_preserved_after_copy']
    assert result['optimizer_constructed_or_restored'] is False
    assert owner.train.checkpoint_proof(checkpoint)==before and torch.equal(rng,torch.get_rng_state())
    assert torch.equal(model.readout.weight,checkpoint['model_state']['readout.weight'])


@pytest.mark.parametrize('bad',['proof','producer','cursor','names','buffer','NaN','position'])
def test_price_restore_rejects_fault_before_any_parameter_copy(monkeypatch,bad):
    model,checkpoint,receipt,runtime_metadata=_price_restore_case(monkeypatch)
    original={k:v.detach().clone() for k,v in model.state_dict().items()}
    if bad=='proof':receipt['proof']['model_state']='f'*64
    elif bad=='producer':checkpoint['producer']['original_plan']['sha256']='f'*64
    elif bad=='cursor':receipt['cursor']=2048
    elif bad=='names':checkpoint['optimizer_parameter_names'].reverse()
    elif bad=='buffer':checkpoint['model_state']['immutable_unit']+=1
    elif bad=='NaN':checkpoint['model_state']['readout.weight'][0,0]=float('nan')
    elif bad=='position':checkpoint['position']={'cursor':255}
    if bad!='proof':receipt['proof']=owner.train.checkpoint_proof(checkpoint)
    with pytest.raises(RuntimeError,match='PRICE_'):
        owner.restore_price_frozen(model,checkpoint,{},receipt,runtime_metadata)
    assert all(torch.equal(v,original[k]) for k,v in model.state_dict().items())


def test_price_no_training_rejects_optimizer_save_backward_without_side_effects():
    counts={'autograd_grad_calls':0,'checkpoint_loads':0}
    with owner.price_no_training(counts):
        for forbidden in (lambda:torch.save({},'/synthetic/forbidden.pt'),
            lambda:torch.optim.AdamW([torch.nn.Parameter(torch.ones(1))]),
            lambda:torch.tensor(1.,requires_grad=True).backward()):
            with pytest.raises(RuntimeError,match='PRICE_LEARNING_TRAINING_OR_SAVE_FORBIDDEN'):forbidden()
    assert counts=={'autograd_grad_calls':0,'checkpoint_loads':0}


def test_price_preflight_dispatch_never_reaches_payload_or_diagnosis(monkeypatch):
    binding={'path':str(owner.EVIDENCE/(owner.contract.PRICE_NAME+'_PLAN.json')),'sha256':'a'*64}
    monkeypatch.setattr(owner,'_DIRECTION_FIREWALL',{'denied_attempts':0})
    monkeypatch.setattr(owner,'inspect_price',lambda *a,**k:{'plan_value':{},'plan':binding,'policy':{},'payload_guard':{}})
    monkeypatch.setattr(owner.contract,'require_price_execution',lambda *a,**k:{'preflight':True})
    monkeypatch.setattr(owner,'diagnose_price',lambda *a,**k:(_ for _ in ()).throw(AssertionError('payload_or_NN')))
    result=owner.run(binding['path'],binding['sha256'],preflight=True)
    assert result['status']=='PREFLIGHT_PASS_NO_CLAIM_NO_PAYLOAD_NO_MODEL'


def test_price_original_compatibility_includes_actual_unchanged_provider_owner():
    parent=owner._read(owner.contract.PRICE_SCI_PLAN)
    provider='gx1/contracts/market_state_native_m5_feature_inputs_v1.py'
    original='f7b5577b6f497c944a08a46e2a9d17a9426ca4e0866f16e8af62d668f7bfca78'
    assert parent['source_owners'][provider]==owner.base.sha(owner.base.REPO/provider)==original
    proof=owner.price_original_compatibility(parent)
    assert len(proof['immutable_numerical_owners'])==45
    assert proof['immutable_numerical_owners'][provider]==original
    assert proof['model_provider_loss_or_routing_changed'] is False


def test_price_original_compatibility_rejects_changed_provider_before_AST_or_model(monkeypatch):
    parent=owner._read(owner.contract.PRICE_SCI_PLAN)
    provider=owner.base.REPO/'gx1/contracts/market_state_native_m5_feature_inputs_v1.py'
    actual_sha=owner.base.sha
    monkeypatch.setattr(owner.base,'sha',lambda path:'f'*64 if Path(path)==provider else actual_sha(path))
    monkeypatch.setattr(owner.base,'git',lambda *args:(_ for _ in ()).throw(AssertionError('AST_or_model_must_not_be_reached')))
    with pytest.raises(RuntimeError,match='PRICE_ORIGINAL_NUMERICAL_OWNERS_UNCHANGED'):
        owner.price_original_compatibility(parent)


def test_price_restore_REAL_runtime_contract_rejects_effective_seed_flags_before_copy(monkeypatch):
    model,checkpoint,receipt,metadata=_price_restore_case(monkeypatch)
    original={k:v.detach().clone() for k,v in model.state_dict().items()}
    effective={'device':'cuda:0','parameter_dtype':'float32','deterministic_algorithms':True,
        'gpu':copy.deepcopy(metadata['gpu'])}
    # No runtime-compatible mock: this is the actual schema validator reached
    # by frozen restore, distinguishing metadata proof from effective flags.
    with pytest.raises(ValueError,match='FUTURE_CUDA_RUNTIME_SCHEMA'):
        owner.restore_price_frozen(model,checkpoint,{},receipt,effective)
    assert all(torch.equal(v,original[k]) for k,v in model.state_dict().items())
    assert owner.train.runtime_compatible(checkpoint['trajectory']['runtime_compatibility'],metadata) is True


def test_price_orchestration_passes_metadata_to_REAL_restore_and_reports_effective_flags(monkeypatch,tmp_path):
    from gx1.audit import native_m5_price_fact_study_v1 as price
    from gx1.audit import native_m5_low_adverse_gradient_runtime_v1 as runtime
    model,original_checkpoint,original_receipt,metadata=_price_restore_case(monkeypatch)
    model.research_objective={'synthetic_CPU_only':True}
    n=owner.contract.PRICE_TRAIN_ROWS
    issue=np.arange(n,dtype=np.int64)*300_000_000_000+1_609_459_200_000_000_000
    source=np.arange(n,dtype=np.int64)
    ctx={'rows':n,'price_statistics':{'global_TRAIN_M':owner.contract.PRICE_GLOBAL_M},
        'target':{'issue_ns':issue,'source_rows':source},
        'task':{'issue_ns_sha256':owner.base.digest(issue),'source_rows_sha256':owner.base.digest(source)}}
    panels=owner.contract.price_panels()
    axes=[{'panel':p,'issue_ns_sha256':owner.base.digest(issue[p['start']:p['stop']]),
        'source_rows_sha256':owner.base.digest(source[p['start']:p['stop']])} for p in panels]
    factory={'initial_only':True,'authority':'INITIAL_ONLY_NOT_SCIENCE_INITIALIZER',
        'model_contract':model.research_objective,'factory_state':price._old()._state(model),
        'outside':price._old()._outside(model),'optimizer_parameter_names':[k for k,v in model.trainable_named_parameters()]}
    inputs={'parent_scientific_plan':copy.deepcopy(owner.contract.PRICE_SCI_PLAN)}
    documents={inputs['parent_scientific_plan']['path']:{}}
    payloads={};refs={}
    for label,cursor,_,_ in owner.contract.PRICE_CHECKPOINTS:
        checkpoint=copy.deepcopy(original_checkpoint)
        checkpoint['position']={'cursor':cursor};checkpoint['steps']=[{} for _ in range(cursor)]
        reference={'path':str(tmp_path/(label+'.pt')),'sha256':'a'*64}
        receipt={'path':str(tmp_path/(label+'_RECEIPT.json')),'sha256':'b'*64}
        record=copy.deepcopy(original_receipt);record.update(cursor=cursor,checkpoint=reference,
            proof=owner.train.checkpoint_proof(checkpoint))
        inputs[label]=reference;inputs[label+'_receipt']=receipt
        documents[receipt['path']]=record;payloads[reference['path']]=checkpoint;refs[reference['path']]=reference
    plan={'inputs':inputs,'metadata':{'runtime':metadata,'model_contract':model.research_objective,
        'factory':factory,'panels':panels,'panel_axes':axes,
        'checkpoint_labels':[c[0] for c in owner.contract.PRICE_CHECKPOINTS]}}
    monkeypatch.setattr(owner,'_read',lambda ref:copy.deepcopy(documents[ref['path']]))
    monkeypatch.setattr(owner.base,'ref',lambda path:copy.deepcopy(refs[str(path)]))
    monkeypatch.setattr(owner.base,'publish_json',lambda root,name,value:{'path':str(root/name),'sha256':'c'*64})
    monkeypatch.setattr(price,'_price_context',lambda *args:ctx)
    monkeypatch.setattr(price,'_build_price_model',lambda *args:model)
    monkeypatch.setattr(price._old(),'_direction_path_loss_context',lambda *args:{})
    monkeypatch.setattr(torch,'load',lambda path,**kwargs:copy.deepcopy(payloads[str(path)]))
    effective={'device':'cuda:0','parameter_dtype':'float32','deterministic_algorithms':True,
        'gpu':copy.deepcopy(metadata['gpu'])}
    monkeypatch.setattr(owner.core,'future_cuda_seed_and_runtime',lambda actual:copy.deepcopy(effective))
    monkeypatch.setattr(runtime,'price_audit_panel',lambda model,ctx,plan,panel,counts:{'panel':panel})
    counts=dict.fromkeys(owner.contract.price_limits(),0)
    # The actual restore and runtime_compatible are deliberately unpatched.
    result=owner.diagnose_price(plan,{'path':'/synthetic/new002_PLAN.json','sha256':'d'*64},tmp_path,counts)
    assert counts['model_restores']==3 and counts['parameter_delta_calls']==3
    assert result['runtime_metadata_proof'] is metadata
    assert result['effective_runtime']==effective
    assert result['effective_runtime'] is not metadata
    assert torch.cuda.is_initialized() is False


def test_consumed_price001_cannot_dispatch_or_relaunch(monkeypatch):
    monkeypatch.setattr(owner,'inspect_price',lambda *args,**kwargs:(_ for _ in ()).throw(AssertionError('consumed_dispatch')))
    with pytest.raises(RuntimeError,match='PRICE_CONSUMED_DIAGNOSIS_NO_RELAUNCH'):
        owner.run(owner.EVIDENCE/(owner.contract.PRICE_CONSUMED_NAME+'_PLAN.json'),'a'*64)

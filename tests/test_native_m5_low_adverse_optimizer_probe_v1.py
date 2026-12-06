"""Exact 002 metadata lineage and optional CPU callback; no market binary or CUDA."""
import copy
from contextlib import nullcontext
import hashlib
import importlib.util
import json
from pathlib import Path

import pytest
import torch

from gx1.audit import native_m5_low_adverse_gradient_diagnosis_v1 as worker
from gx1.audit import native_m5_low_adverse_gradient_runtime_v1 as runtime
from gx1.audit import native_m5_low_adverse_gradient_metrics_v1 as metrics
_fixture_spec=importlib.util.spec_from_file_location("_m5_gradient_runtime_synthetic_fixture",
    Path(__file__).with_name("test_native_m5_low_adverse_gradient_runtime_v1.py"))
small=importlib.util.module_from_spec(_fixture_spec)
_fixture_spec.loader.exec_module(small)

OPT = worker.contract.OPTIMIZER_NAME


def test_exact_settings_preserve_original_default_and_separate_successor():
    old, new = worker._settings(), worker._settings(OPT)
    assert old == worker._settings(worker.NAME)
    assert old["schema_version"] == worker.SCHEMA and old["node"] == worker.NODE
    assert old["scope"] == worker.SCOPE and old["design"] == worker.DESIGN
    assert new["schema_version"] == worker.contract.OPTIMIZER_SCHEMA
    assert new["node"] != old["node"] and new["scope"] != old["scope"] and new["design"] != old["design"]
    assert new["launch_delta"] == worker.OPTIMIZER_DELTA
    assert worker.limits() == worker.limits(worker.NAME)
    extra = {k:v for k,v in worker.limits(OPT).items() if k not in worker.limits()}
    assert extra == {"optimizer_geometry_calls":1,"optimizer_moment_reads":1}
    assert {k:v for k,v in worker.limits(OPT).items() if k in worker.limits()} == worker.limits()


@pytest.mark.parametrize("name", [OPT.replace("002","003"), OPT+" ", None])
def test_unknown_name_has_no_fallback_or_scope_read(monkeypatch,name):
    monkeypatch.setattr(worker,"_read",lambda ref:pytest.fail("read before exact name"))
    with pytest.raises(RuntimeError,match="EXACT_PLAN_NAME"):
        worker._settings(name)


def scope_fixture(monkeypatch):
    nodes={}
    for name in (worker.NAME,OPT):
        spec=worker._settings(name)
        nodes[spec["node"]]={"scope_authorization":spec["scope"],"design":spec["design"],
            "source_preparation_authorized":True,"training_authorized":False,"TEST_authorized":False}
    policy={"current_work":{worker.WORK:nodes}}
    reads=[]
    def read(ref):
        reads.append(ref)
        assert ref in (worker.SCOPE,worker.OPTIMIZER_SCOPE)
        return {"training_authorized":False,"TEST_authorized":False}
    monkeypatch.setattr(worker,"_read",read)
    return policy,nodes,reads


@pytest.mark.parametrize("name",[worker.NAME,OPT])
def test_scope_uses_only_its_exact_node_and_authorization(monkeypatch,name):
    policy,nodes,reads=scope_fixture(monkeypatch)
    spec=worker._settings(name)
    assert worker._scope(policy,name) is nodes[spec["node"]]
    assert reads == [spec["scope"]]


@pytest.mark.parametrize("bad",["old_scope","old_design","training","TEST"])
def test_successor_scope_rejects_crossed_or_expanded_authority_before_read(monkeypatch,bad):
    policy,nodes,reads=scope_fixture(monkeypatch);node=nodes[worker._settings(OPT)["node"]]
    if bad=="old_scope":node["scope_authorization"]=worker.SCOPE
    elif bad=="old_design":node["design"]=worker.DESIGN
    else:node["training_authorized" if bad=="training" else "TEST_authorized"]=True
    with pytest.raises(RuntimeError,match="OWN_SCOPE"):
        worker._scope(policy,OPT)
    assert reads == []


@pytest.mark.parametrize("bad",["old_name","old_scope","forward","updates"])
def test_wrong_successor_design_stops_before_closed_parents(monkeypatch,bad):
    policy,nodes,_=scope_fixture(monkeypatch);spec=worker._settings(OPT)
    design={"schema_version":"gx1_M5_FINAL_TRAIN96_gradient_design_v1","scope_authorization":spec["scope"],
        "name":OPT,"gradient_panel":copy.deepcopy(worker.contract.GRADIENT_PANEL),"panel_known_counts":[96]*7,
        "forward_count":1,"autograd_grad_calls":6,"fit_or_optimizer_updates":0}
    if bad=="old_name":design["name"]=worker.NAME
    elif bad=="old_scope":design["scope_authorization"]=worker.SCOPE
    elif bad=="forward":design["forward_count"]=2
    else:design["fit_or_optimizer_updates"]=1
    monkeypatch.setattr(worker,"_read",lambda ref:copy.deepcopy(design) if ref==spec["design"] else {"training_authorized":False,"TEST_authorized":False})
    monkeypatch.setattr(worker.frozen,"_closed",lambda *a:pytest.fail("closed parent before fixed design"))
    with pytest.raises(RuntimeError,match="FIXED_DESIGN"):
        worker._facts(policy,{},OPT)


def source_fixture(monkeypatch,tmp_path):
    shell="scripts/gx1_capped_run.sh";changed=set(worker.OPTIMIZER_CHANGED_SOURCES)
    parent={key:"a"*64 for key in changed}
    parent.update({"unchanged"+str(i)+".py":"a"*64 for i in range(268-len(changed))})
    before="fixed prefix\nold matcher\nfixed suffix\n"
    fragment={"before":"old matcher\n","after":"new exact matcher\n"}
    after=before.replace(fragment["before"],fragment["after"])
    (tmp_path/"scripts").mkdir();(tmp_path/shell).write_text(after)
    parent[shell]=hashlib.sha256(before.encode()).hexdigest()
    current={**parent,**{key:"b"*64 for key in worker.OPTIMIZER_NEW_SOURCES}}
    current.update({key:"c"*64 for key in changed if key!=shell})
    current[shell]=hashlib.sha256(after.encode()).hexdigest()
    delta={"schema_version":"gx1_M5_optimizer_exact_extension_delta_v1","fragments":[fragment],
        "before_sha256":parent[shell],"after_sha256":current[shell]}
    monkeypatch.setattr(worker.base,"REPO",tmp_path)
    monkeypatch.setattr(worker,"_read",lambda ref:copy.deepcopy(delta))
    return parent,current,delta


def test_source_extension_has_exact_268_plus_three_members(monkeypatch,tmp_path):
    parent,current,_=source_fixture(monkeypatch,tmp_path)
    result=worker._optimizer_source_compatibility(parent,current)
    assert len(parent)==268 and len(current)==271
    assert "tests/test_native_m5_low_adverse_optimizer_probe_v1.py" in worker.OPTIMIZER_NEW_SOURCES
    assert result["previous_owners"]==268 and result["new_owners"]==3
    assert result["unchanged_nonextension_sources"]==268-len(worker.OPTIMIZER_CHANGED_SOURCES)
    assert result["changed_extension_sources"]==sorted(worker.OPTIMIZER_CHANGED_SOURCES)
    assert result["exact_capped_matcher_replacement"]==1


@pytest.mark.parametrize("bad",["unchanged_owner","missing_new","extra_owner","before_hash","after_hash","fragment"])
def test_source_extension_rejects_unbound_or_wrong_bytes(monkeypatch,tmp_path,bad):
    parent,current,delta=source_fixture(monkeypatch,tmp_path)
    if bad=="unchanged_owner":current["unchanged0.py"]="d"*64
    elif bad=="missing_new":current.pop(next(iter(worker.OPTIMIZER_NEW_SOURCES)))
    elif bad=="extra_owner":current["unbound.py"]="d"*64
    elif bad=="before_hash":delta["before_sha256"]="d"*64
    elif bad=="after_hash":delta["after_sha256"]="d"*64
    else:delta["fragments"][0]["after"]="absent matcher"
    with pytest.raises(RuntimeError):
        worker._optimizer_source_compatibility(parent,current)


def test_build_successor_passes_exact_name_to_facts_and_keeps_zero_work(monkeypatch,tmp_path):
    policy=tmp_path/"policy.json";policy.write_text("{}")
    monkeypatch.setattr(worker.base,"POLICY",policy)
    monkeypatch.setattr(worker,"metadata_only",nullcontext)
    calls=[]
    def facts(policy,sources,name=worker.NAME):
        calls.append(name)
        inputs={key:{"path":str(tmp_path/(key+".pt" if key=="checkpoint" else key+".npz")),"sha256":"a"*64} for key in worker.PAYLOAD_KEYS}
        return inputs,{"checkpoint_trajectory":{"runtime_compatibility":{"synthetic":True}}},{"architecture":{},"recipe":{}}
    monkeypatch.setattr(worker,"_facts",facts)
    monkeypatch.setattr(worker.core,"future_cuda_require_runtime",lambda value:None)
    monkeypatch.setattr(worker.train,"runtime_compatible",lambda *args:None)
    monkeypatch.setattr(worker.base,"git",lambda *args:"synthetic_commit")
    monkeypatch.setattr(worker.old,"payload_stat",lambda ref:{"synthetic_stat":True})
    result=worker.build_plan(name=OPT,role=worker.ROLE,source_owners={"source.py":"a"*64},design=worker.OPTIMIZER_DESIGN,runtime={"synthetic":True})
    assert calls==[OPT]
    assert result["name"]==OPT and result["schema_version"]==worker.contract.OPTIMIZER_SCHEMA
    assert result["stage"]==OPT.lower() and result["output_root"]==str(worker.EVIDENCE/OPT)
    assert result["limits"]["optimizer_geometry_calls"]==result["limits"]["optimizer_moment_reads"]==1
    assert result["limits"]["optimizer_updates"]==result["limits"]["model_fits"]==0
    assert not result["training_authorized"] and not result["scientific_fit_authorized"]


def gate_fixture(monkeypatch):
    policy,nodes,_=scope_fixture(monkeypatch);spec=worker._settings(OPT)
    binding={"path":str(worker.EVIDENCE/(OPT+"_PLAN.json")),"sha256":"a"*64}
    qref={"path":"/synthetic/002_sourceq.json","sha256":"b"*64}
    plan={"name":OPT,"stage":OPT.lower(),"source_owners":{"source.py":"c"*64}}
    gate={"status":"PREPARED_NOT_ADMITTED","execution_authorized":False,"plan":binding,
        "training_authorized":False,"scientific_fit_authorized":False,"relaunch_authorized":False,"TEST_authorized":False,
        "max_invocations":1,"claimed_invocations":0,"completed_invocations":0,"remaining_invocations":0,"source_qualification":qref}
    node=nodes[spec["node"]];node.update(jobs={worker.ROLE:{"stage":plan["stage"],"plan":binding}},source_qualification={spec["schema_version"]:qref})
    policy.update(dict.fromkeys(worker.base.CLOSED_FLAGS,False));policy[plan["stage"]]=gate
    q={"status":"PASS_SCOPED_SOURCE_AND_FOCUSED_TESTS","source_owner_scopes":{spec["schema_version"]:plan["source_owners"]}}
    monkeypatch.setattr(worker,"_read",lambda ref:copy.deepcopy(q) if ref==qref else {"training_authorized":False,"TEST_authorized":False})
    return policy,plan,binding,gate,node


def test_successor_prepared_gate_does_not_inherit_execution(monkeypatch):
    policy,plan,binding,_,_=gate_fixture(monkeypatch)
    worker.validate_gate(policy,plan,binding,admitted=False)
    with pytest.raises(RuntimeError,match="ONE_USE_GATE"):
        worker.validate_gate(policy,plan,binding,admitted=True)


@pytest.mark.parametrize("key,value",[("claimed_invocations",1),("status","CLOSED_CONSUMED_COMPLETE")])
def test_consumed_successor_never_replays(monkeypatch,key,value):
    policy,plan,binding,gate,_=gate_fixture(monkeypatch);gate[key]=value
    with pytest.raises(RuntimeError,match="ONE_USE_GATE"):
        worker.validate_gate(policy,plan,binding,admitted=False)


def test_successor_cannot_use_original001_job_binding(monkeypatch):
    policy,plan,binding,_,node=gate_fixture(monkeypatch)
    node["jobs"][worker.ROLE]["plan"]={"path":str(worker.EVIDENCE/(worker.NAME+"_PLAN.json")),"sha256":"d"*64}
    with pytest.raises(RuntimeError,match="OWN_JOB"):
        worker.validate_gate(policy,plan,binding,admitted=False)


def test_default_runtime_never_measures_clipping_or_calls_geometry(monkeypatch):
    model,ctx,target,plan,counts,_,_=small.supplied(monkeypatch)
    from torch.nn.utils import clip_grad
    monkeypatch.setattr(clip_grad,"_get_total_norm",lambda *a,**k:pytest.fail("001 clipping measurement"))
    result=runtime.audit(model,ctx,target,plan,counts)
    assert "optimizer_geometry" not in result
    assert counts["NN_forwards"]==1 and counts["autograd_grad_calls"]==6


def test_optional_geometry_sees_one_detached_CPU_snapshot_and_no_extra_VJP(monkeypatch):
    model,ctx,target,plan,counts,_,_=small.supplied(monkeypatch)
    del model.unused  # Actual qualified FINAL canonical gradients have no unused parameter.
    plan["recipe"]={"gradient_clip_norm":1.0}
    parameters_before={name:p.detach().clone() for name,p in model.named_parameters()}
    from torch.nn.utils import clip_grad
    real_norm=clip_grad._get_total_norm;norm_calls=[];callback_calls=[]
    def observed_norm(tensors,*args,**kwargs):
        tensors=tuple(tensors)
        norm_calls.append(len(tensors))
        assert all(t.device.type=="cpu" and t.dtype==torch.float32 for t in tensors)
        return real_norm(tensors,*args,**kwargs)
    monkeypatch.setattr(clip_grad,"_get_total_norm",observed_norm)
    def callback(**kwargs):
        callback_calls.append(kwargs)
        assert set(kwargs)=={"named_parameters_cpu","canonical_gradients_cpu","component_gradients_cpu","clipping"}
        assert tuple(n for n,_ in kwargs["named_parameters_cpu"])==tuple(parameters_before)
        assert all(p.device.type=="cpu" and not p.requires_grad for _,p in kwargs["named_parameters_cpu"])
        assert tuple(kwargs["component_gradients_cpu"])==metrics.COMPONENT_NAMES
        assert all(g is None or (g.device.type=="cpu" and not g.requires_grad) for g in kwargs["canonical_gradients_cpu"])
        assert all(g is None or (g.device.type=="cpu" and not g.requires_grad) for values in kwargs["component_gradients_cpu"].values() for g in values)
        assert kwargs["clipping"]["source_epsilon"]==1e-6
        assert kwargs["clipping"]["source_dtype"]=="torch.float32"
        assert 0<kwargs["clipping"]["clip_coefficient"]<=1
        assert counts["autograd_grad_calls"]==6 and counts["NN_forwards"]==1
        return {"synthetic_geometry":True,"parameter_updates":0}
    result=runtime.audit(model,ctx,target,plan,counts,optimizer_geometry=callback)
    assert len(norm_calls)==len(callback_calls)==1
    assert result["optimizer_geometry"]=={"synthetic_geometry":True,"parameter_updates":0}
    assert all(p.grad is None and torch.equal(p,parameters_before[name]) for name,p in model.named_parameters())
    assert counts["provider_packet_gathers"]==1 and counts["forward_rows"]==96


def test_actual002_metadata_qualification_reuses_closed001_without_payload_or_model():
    policy=json.loads(worker.base.POLICY.read_text());work=policy["current_work"][worker.WORK]
    old_job=copy.deepcopy(work[worker.NODE]["jobs"][worker.ROLE]);old_gate=copy.deepcopy(policy[old_job["stage"]])
    assert old_job["status"]=="CLOSED_CONSUMED_COMPLETE"
    spec=worker._settings(OPT)
    work[spec["node"]]={"scope_authorization":spec["scope"],"design":spec["design"],
        "source_preparation_authorized":True,"training_authorized":False,"TEST_authorized":False}
    original=worker._read(old_job["plan"])
    sources={name:worker.base.sha(worker.base.REPO/name) for name in set(original["source_owners"])|worker.OPTIMIZER_NEW_SOURCES}
    with worker.metadata_only():
        inputs,metadata,parent=worker._facts(policy,sources,OPT)
    assert len(original["source_owners"])==268 and len(sources)==271
    assert metadata["gradient_panel"]==worker.contract.GRADIENT_PANEL and metadata["panel_known_counts"]==[96]*7
    assert metadata["optimizer_geometry_design"]==inputs["optimizer_geometry_design"]==spec["design"]
    assert metadata["optimizer_direction_mode"]==worker.contract.OPTIMIZER_DIRECTION_MODE
    assert metadata["source_compatibility"]["unchanged_nonextension_sources"]==268-len(worker.OPTIMIZER_CHANGED_SOURCES)
    assert parent["model_function"]==worker.contract.MODEL_FUNCTION
    assert set(worker.PAYLOAD_KEYS)<=set(inputs)
    assert work[worker.NODE]["jobs"][worker.ROLE]==old_job and policy[old_job["stage"]]==old_gate

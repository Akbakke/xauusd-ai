"""Matched, zero-update FIT-only attribution of the all-horizon price-path loss."""

import argparse
import time

from gx1.contracts.native_m5_direction_io_firewall_v1 import install_native_m5_direction_io_firewall

if __name__ == "__main__":
    FIREWALL = install_native_m5_direction_io_firewall()

import numpy as np
import torch
from itertools import combinations

from gx1.audit import native_m5_historical_path_learning_v1 as learning

host, archive, context, data = learning.host, learning.archive, learning.context, learning.data
need, ref, read = learning.need, learning.ref, learning.read
NAME = "M5_HISTORICAL_PATH_GRADIENT_20261218_001"
KEY = NAME.lower()
ROOT = host.EVIDENCE / NAME
PARENT = {"path": str(learning.root("fit") / "TERMINAL.json"),
          "sha256": "0d045aa2a583c1dba8a73ea98a3d308d779aa0aad4136cb29591c72db35bb57a"}
TASKS = ("terminal", "MFE", "adverse", "direction")
COLUMNS = ((0,), (1,4), (2,3,5,6), (7,8,9))
BATCHES_PER_YEAR = 8


def loss_components(sq,nl,known,fit_rows,batch_rows):
    normalized = sq.sum(dim=0)/known
    factor = .5*fit_rows/batch_rows
    parts = [factor*normalized[:, cols].sum()/(learning.H*7) for cols in COLUMNS[:3]]
    parts.append(factor*(nl.sum(dim=0)/known[:,0]).mean())
    original = factor*(normalized.mean()+(nl.sum(dim=0)/known[:,0]).mean())
    need(torch.allclose(sum(parts),original,rtol=2e-6,atol=1e-7),"EXACT_ORIGINAL_LOSS_DECOMPOSITION")
    return parts,original


def geometry(vectors):
    norm = {name:float(torch.linalg.vector_norm(v)) for name,v in vectors.items()}
    primary=vectors["terminal"]+vectors["direction"]
    auxiliary=vectors["MFE"]+vectors["adverse"]
    combined=primary+auxiliary
    norms={**norm,"primary":float(torch.linalg.vector_norm(primary)),
           "auxiliary":float(torch.linalg.vector_norm(auxiliary)),"combined":float(torch.linalg.vector_norm(combined))}
    cos={}
    def dot(a,b):return float(torch.dot(a,b))
    for left,right in combinations(TASKS,2):
        d=norm[left]*norm[right]
        cos[left+"__"+right]=dot(vectors[left],vectors[right])/d if d>0 else None
    d=norms["primary"]*norms["auxiliary"]
    cos["primary__auxiliary"]=dot(primary,auxiliary)/d if d>0 else None
    align={name:dot(v,combined)/(norm[name]**2) if norm[name]>0 else None
           for name,v in vectors.items()}
    return {"norm":norms,"cosine":cos,"combined_relative_descent":align}


def inspect_batch(model,pack,take,stats):
    x,state,y,mask,labels=learning.batch(pack,take)
    prices,logits=model(x,state)
    sq,nl=learning.errors(prices,logits,y,mask,labels,model.target_rms)
    known=torch.tensor(stats["known"],dtype=torch.float32)
    components,original=loss_components(sq,nl,known,stats["fit_rows"],len(x))
    params=tuple(model.parameters())
    grads={}
    all_grads=[]
    heads={}
    for name,cols,loss in zip(TASKS,COLUMNS,components,strict=True):
        g=torch.autograd.grad(loss,params,retain_graph=True)
        all_grads.append(g)
        grads[name]=torch.cat((g[0].flatten(),g[1].flatten())).double()
        head=g[2].reshape(learning.H,10,-1)
        bias=g[3].reshape(learning.H,10)
        inactive=[c for c in range(10) if c not in cols]
        need(not bool(head[:,inactive].count_nonzero()) and not bool(bias[:,inactive].count_nonzero()),
             "TASK_HEAD_ISOLATION:"+name)
        heads[name]=float(torch.linalg.vector_norm(torch.cat((head[:,cols].flatten(),bias[:,cols].flatten())).double()))
    total=torch.autograd.grad(original,params)
    for i,actual in enumerate(total):
        expected=sum(g[i] for g in all_grads)
        need(torch.allclose(actual,expected,rtol=1e-4,atol=2e-7),"GRADIENT_SUM_PARITY")
    observed=mask.sum(dim=0)
    normalized=sq.double().sum(dim=0)
    metrics={}
    for name,cols in zip(TASKS[:3],COLUMNS[:3],strict=True):
        metrics[name]={"squared_sum":float(normalized[:,cols].sum()),"known":int(observed[:,cols].sum())}
    metrics["direction"]={"nll_sum":float(nl.double().sum()),"known":int(mask[...,0].sum())}
    return {"loss_components":{name:float(value.detach()) for name,value in zip(TASKS,components,strict=True)},
            "all_loss":float(original.detach()),"shared":geometry(grads),"head_norm":heads,"support":metrics,
            "issue_first_ns":int(pack["issue_ns"][take][0]),"issue_last_ns":int(pack["issue_ns"][take][-1]),
            "source_first":int(pack["source_rows"][take][0]),"source_last":int(pack["source_rows"][take][-1])}


def parent():
    terminal=read(PARENT); fitplan=read(terminal["plan"]); result=read(terminal["result"])
    final=ref(context.archive_paths("FINAL",name=learning.NAMES["fit"])[2])
    context.archive_verified(final,terminal["plan"],"FINAL",name=learning.NAMES["fit"])
    need(terminal["status"]=="COMPLETE" and terminal["exit_code"]==0 and terminal["test_data_used"] is False
         and result["epochs_completed"]==result["selected_epoch"]==1 and result["test_data_used"] is False,"EXACT_CLOSED_PARENT")
    initial=read(result["initial"]); freeze=read(result["freeze"])
    i,f=read(initial["checkpoint"]),read(freeze["selected"])
    need(i["epoch"]==0 and f["epoch"]==1 and freeze["frozen_before_later_DEV"]
         and initial["stats"]==freeze["stats"],"EXACT_INITIAL_AND_EPOCH1")
    return terminal,fitplan,result,final,initial,i,f


def plan():
    qref=ref(ROOT.with_name(NAME+"_SOURCE_QUALIFICATION.json"));q=read(qref)
    host.head_clear(q["source_commit"])
    need(q["status"]=="PASS_SCOPED_SOURCE_AND_FOCUSED_TESTS" and q["cases_passed"]>0 and q["real_models_or_data_loaded"] is False,
         "SOURCE_QUALIFICATION")
    terminal,fp,result,final,initial,i,f=parent()
    dt,dr,df,data_result=learning.data_parent()
    need(fp["data_terminal"]==dt and fp["data_result"]==dr and fp["data_final"]==df,"SAME_DATA_PARENT")
    years=learning.YEARS[:4]
    inputs={str(y):data_result["years"][str(y)]["archive"]["arrays"] for y in years}
    need(all(inputs[str(y)]==fp["inputs"][str(y)] for y in years),"EXACT_FIT_ARCHIVES")
    inputs.update(initial=i["checkpoint"]["arrays"],epoch1=f["checkpoint"]["arrays"])
    starts={}
    for y in years:
        blocks=data_result["years"][str(y)]["rows"]//learning.BATCH
        starts[str(y)]=[int((2*j+1)*blocks//(2*BATCHES_PER_YEAR))*learning.BATCH for j in range(BATCHES_PER_YEAR)]
    return {"name":NAME,"source_commit":q["source_commit"],"qualification":qref,
            "parent_terminal":PARENT,"parent_plan":terminal["plan"],"parent_result":terminal["result"],"parent_final":final,
            "data_terminal":dt,"data_result":dr,"data_final":df,
            "statistics":initial["stats"],"initial_record":initial["checkpoint"],"epoch1_record":read(result["freeze"])["selected"],
            "inputs":inputs,"output_root":str(ROOT),"output_names":[],"years":list(years),
            "batch_starts":starts,"batch_rows":learning.BATCH,"timeframes":list(learning.TIMEFRAMES),
            "horizons":list(learning.HORIZONS),"objective":"Exact weighted partition of prior frozen fit loss, no optimizer update",
            "maximum_invocations":1,"training_authorized":False,"TEST_authorized":False}


def policy(binding,active,*,key=KEY,root=ROOT,parent=PARENT):
    policy_ref=ref(host.POLICY); p=read(policy_ref);work=p["current_work"];node=work["direction_low_adverse_work"];lane=p[key]
    need(lane==node[key] and lane["plan"]==binding and lane["remaining_invocations"]==1
         and all(p.get(k) is False for k in (*host.FLAGS,"tf32_allowed"))
         and lane["training_authorized"] is lane["research_fit_authorized"] is lane["TEST_authorized"] is node["TEST_authorized"] is False
         and lane["execution_authorized"] is active and work["latest_terminal"]==parent,"EXACT_POLICY")
    if active:
        need(lane["state"]=="ACTIVE" and all(o["active_plan"]==binding and o["active_stage"]==key for o in (work,node))
             and lane["preflight"]==ref(root.with_name(root.name+"_PREFLIGHT.json")),"ACTIVE")
    else:
        need(lane["state"]=="PREPARED" and all(o["prepared_plan"]==binding and o["active_plan"] is None for o in (work,node)),"PREPARED")
    return policy_ref,lane


def measure(p,guard):
    stats={k:(np.asarray(v) if isinstance(v,list) else v) for k,v in read(p["statistics"]).items()}
    torch.set_num_threads(1);torch.use_deterministic_algorithms(True);torch.manual_seed(learning.SEED)
    models={}
    for name in ("initial","epoch1"):
        guard["active_inputs"]=[p["inputs"][name]["path"]]
        model=learning.PathModel(stats)
        learning.restore(model,read(p[name+"_record"]))
        model.eval(); models[name]=model
    before={name:{k:v.clone() for k,v in model.state_dict().items()} for name,model in models.items()}
    records={}
    for year in p["years"]:
        pack=learning.load_pack(p,year,guard)
        records[str(year)]={}
        for start in p["batch_starts"][str(year)]:
            take=slice(start,start+p["batch_rows"])
            need(len(pack["issue_ns"][take])==p["batch_rows"],"MATCHED_FULL_BATCH")
            records[str(year)][str(start)]={name:inspect_batch(model,pack,take,stats) for name,model in models.items()}
        print("DIAG",year,len(records[str(year)]),flush=True)
        del pack
    need(all(torch.equal(v,before[name][k]) for name,model in models.items() for k,v in model.state_dict().items())
         and all(p.grad is None for model in models.values() for p in model.parameters()),"ZERO_UPDATE_MODEL_BOOKEND")
    guard["active_inputs"]=[]
    summary={}
    for name in models:
        cells=[b[name] for y in records.values() for b in y.values()]
        values={}
        for group in ("norm","cosine","combined_relative_descent"):
            values[group]={}
            for key in cells[0]["shared"][group]:
                xs=[c["shared"][group][key] for c in cells if c["shared"][group][key] is not None]
                values[group][key]={"count":len(xs),"mean":float(np.mean(xs)) if xs else None,
                                    "median":float(np.median(xs)) if xs else None,"negative":sum(x<0 for x in xs)}
        values["task_objective_mean"]={k:float(np.mean([c["loss_components"][k] for c in cells])) for k in TASKS}
        values["head_gradient_contact"]={k:sum(c["head_norm"][k]>0 for c in cells) for k in TASKS}
        summary[name]=values
    return {"batches":records,"summary":summary,"matched_batches":sum(len(x) for x in records.values()),
            "optimizer_updates":0,"model_weights_unchanged":True,"test_data_used":False}


def bundle(label,binding,refs,*,name=NAME):
    return archive.write_local_archive(name,name.lower(),label,binding,{host.typed(v):v for v in refs},
        context.archive_paths(label,name=name))


def execute(name,parent,build,measure_frozen,firewall):
    """Common capped zero-update route for the two frozen path diagnostics."""
    root=host.EVIDENCE/name
    def admission(binding,active):
        return policy(binding,active,key=name.lower(),root=root,parent=parent)
    parser=argparse.ArgumentParser(allow_abbrev=False);parser.add_argument("phase",choices=("plan","preflight","run","final"))
    phase=parser.parse_args().phase
    if phase!="run":host.capped()
    plan_path=root.with_name(name+"_PLAN.json")
    if phase=="plan":
        data.frozen._price_fact_dev_payload_guard({"inputs":{},"output_root":str(root),"output_names":[]})
        print(host.publish(plan_path,build()));return
    binding=ref(plan_path);p=read(binding);guard=data.frozen._price_fact_dev_payload_guard(p)
    need(p==build(),"EXACT_PLAN")
    if phase=="preflight":
        admission(binding,False);need(not root.exists() and guard["physical_payload_opens"]=={},"FRESH_PREFLIGHT")
        pf=host.publish(root.with_name(name+"_PREFLIGHT.json"),{"status":"READY","plan":binding,"physical_payload_opens":{},"test_data_used":False})
        refs=[binding,pf,p["qualification"],*read(p["qualification"])["sources"],
            *(p[k] for k in ("parent_terminal","parent_plan","parent_result","parent_final","data_terminal",
                            "data_result","data_final","statistics","initial_record","epoch1_record"))]
        refs.extend(p.get("evidence",[]))
        print(bundle("SOURCE",binding,refs,name=name));return
    if phase=="run":
        cap=data.execution_proof()
        if read(ref(host.POLICY))[name.lower()]["state"]=="PREPARED":
            admission(binding,False)
            source=ref(context.archive_paths("SOURCE",name=name)[2])
            context.archive_verified(source,binding,"SOURCE",name=name)
            need(not root.exists() and guard["physical_payload_opens"]=={},"NO_CLAIM_DRY_CHECK")
            print("PREPARED_ONLY_NO_CLAIM",binding,source,flush=True)
            return
        policy_ref,lane=admission(binding,True)
        context.archive_verified(lane["source_archive"],binding,"SOURCE",name=name)
        need(read(lane["preflight"])["physical_payload_opens"]=={},"NO_PREFLIGHT_PAYLOAD")
        root.mkdir();claim=host.publish(root/"CLAIM.json",{"plan":binding,"policy":policy_ref,"execution":cap,
                             "source_archive":lane["source_archive"],"remaining_invocations":0,"TEST_authorized":False})
        start=time.monotonic()
        try:
            guard["enabled"]=True;result=measure_frozen(p,guard);guard["enabled"]=False
            host.head_clear(p["source_commit"])
            need(ref(host.POLICY)==policy_ref and not guard["denied_attempts"] and not firewall["denied_attempts"],"SOURCE_AND_PAYLOAD_BOOKEND")
            result=host.publish(root/"RESULT.json",{**result,"plan":binding,"claim":claim,"payload":guard,"source_unchanged":True})
        except Exception as exc:
            guard["enabled"]=False
            host.publish(root/"TERMINAL.json",{"status":"ABORTED","exit_code":1,"plan":binding,"claim":claim,
                "remaining_invocations":0,"relaunch_allowed":False,"test_data_used":False,"failure":str(exc),"wall_seconds":time.monotonic()-start})
            raise
        print(host.publish(root/"TERMINAL.json",{"status":"COMPLETE","exit_code":0,"plan":binding,"claim":claim,"result":result,
                     "remaining_invocations":0,"relaunch_allowed":False,"source_unchanged":True,"test_data_used":False,"wall_seconds":time.monotonic()-start}));return
    t_ref=ref(root/"TERMINAL.json");t=read(t_ref)
    need(t["plan"]==binding and t["remaining_invocations"]==0 and t["test_data_used"] is False,"CLOSED_TERMINAL")
    refs=[binding,t_ref,t["claim"],ref(root.with_name(name+"_RUN.log"))]
    if t["exit_code"]==0:refs.append(t["result"])
    if t["exit_code"]==0 and p["output_names"]:
        # Archive only the exact immutable binary outputs in the completed plan.
        # No source payload can be opened during finalization.
        outputs=read(t["result"])["outputs"]
        need(len(p["output_names"])==len(outputs) and set(outputs)==set(p["output_names"]),"FINAL_OUTPUT_SET")
        for filename, item in outputs.items():
            path=host.typed(item["arrays"],root/filename)
            need(path.parent==root and path.suffix==".npz","FINAL_OUTPUT_PATH")
            refs.append(item["arrays"])
        guard.update(active_inputs=[],enabled=True)
    try:
        receipt=bundle("FINAL",binding,refs,name=name)
    finally:
        guard["enabled"]=False
    need(not guard["denied_attempts"] and not firewall["denied_attempts"],"FINAL_GUARDS")
    print(receipt)


if __name__=="__main__":
    execute(NAME,PARENT,plan,measure,FIREWALL)

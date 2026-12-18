"""One M5-grid price-path learning curve on pre-TEST technical XAUUSD."""

import argparse
import time
from pathlib import Path

from gx1.contracts.native_m5_direction_io_firewall_v1 import install_native_m5_direction_io_firewall

if __name__ == "__main__":
    FIREWALL = install_native_m5_direction_io_firewall()

import numpy as np
import torch
from torch import nn
from sklearn.preprocessing import StandardScaler

from gx1.audit import native_m5_historical_fold_calibration_v1 as previous
from gx1.audit import native_m5_price_path_research_v1 as raw_owner
from gx1.contracts import native_m5_horizon_path_targets_v1 as path_targets
from gx1.models import native_m5_low_adverse_mean_v1 as decoder

host, archive, context, data = previous.host, previous.archive, previous.context, previous.data
need, ref, read = data.need, host.file_ref, host.read
NAMES = {"data": "M5_HISTORICAL_PATH_LEARNING_DATA_20261218_001", "fit": "M5_HISTORICAL_PATH_LEARNING_FIT_20261218_001"}
PARENT = {"path": str(host.EVIDENCE / "M5_HISTORICAL_M5_M15_ECONOMICS_20261218_001/TERMINAL.json"),
          "sha256": "2356a4f79bd89e67d01e8c672d7969bc39bada12b049140d91c36ac2443f53b4"}
YEARS = tuple(range(2021, 2027))
HORIZONS = tuple(range(5, 1441, 5))
H = len(HORIZONS)
WIDTH = 2947
TIMEFRAMES = previous.model.TIMEFRAMES
EPOCHS = (1, 2, 4, 8, 16, 30)
BATCH = 256
SEED = 20260911
HIDDEN = 128
BAR = 300_000_000_000
FIT_END = int(np.datetime64("2025-01-01","ns").astype(np.int64))
VAL_END = int(np.datetime64("2026-01-01","ns").astype(np.int64))
TEST_START = int(np.datetime64("2026-07-01","ns").astype(np.int64))
ARRAYS = ("values", "issue_ns", "source_rows", "current_sign", "target_bps")


def root(stage, suffix=""):
    return host.EVIDENCE / (NAMES[stage] + suffix)


def year_bounds(year):
    lo = int(np.datetime64(str(year),"ns").astype(np.int64))
    hi = TEST_START if year == 2026 else int(np.datetime64(str(year+1),"ns").astype(np.int64))
    cutoff = FIT_END if year < 2025 else VAL_END if year == 2025 else TEST_START
    return lo, hi, cutoff


def data_parent():
    terminal = ref(root("data")/"TERMINAL.json"); t = read(terminal)
    final = ref(context.archive_paths("FINAL",name=NAMES["data"])[2])
    context.archive_verified(final,t["plan"],"FINAL",name=NAMES["data"])
    r = read(t["result"])
    need(t["status"] == "COMPLETE" and t["exit_code"] == 0 and t["test_data_used"] is False
         and r["test_data_used"] is False and r["fit_calls"] == 0
         and set(r["years"]) == {str(y) for y in YEARS}, "EXACT_SIX_DATA_COHORTS")
    return terminal,t["result"],final,r


def plan(stage):
    qref = ref(root(stage,"_SOURCE_QUALIFICATION.json")); q = read(qref)
    host.head_clear(q["source_commit"])
    need(q["status"] == "PASS_SCOPED_SOURCE_AND_FOCUSED_TESTS" and q["cases_passed"] > 0
         and q["real_models_or_data_loaded"] is False, "SOURCE_QUALIFICATION")
    parent = read(PARENT)
    need(parent["status"] == "COMPLETE" and parent["exit_code"] == 0 and parent["test_data_used"] is False,
         "VERIFIED_ECONOMICS_PARENT")
    p = {"name":NAMES[stage],"stage":stage,"source_commit":q["source_commit"],"qualification":qref,
         "parent_terminal":PARENT,"output_root":str(root(stage)),"TEST_authorized":False,
         "native_training_authorized":False,"maximum_invocations":1,
         "horizons":list(HORIZONS),"timeframes":list(TIMEFRAMES),"feature_width":WIDTH,
         "target_contract":path_targets.contract(HORIZONS),
         "years":list(YEARS),"fit_years":[2021,2022,2023,2024],"validation_year":2025,"frozen_later_DEV_year":2026}
    if stage == "data":
        inputs = previous.data_inputs()
        keys = ("snapshot","cache_result","cache_terminal","feature_archive","native_manifest","raw_plan","raw_result","raw_terminal","raw_tape")
        p.update(inputs={k:inputs[k] for k in keys},output_names=[f"YEAR_{y}.npz" for y in YEARS],fit_calls=0)
    else:
        terminal,result,final,r = data_parent()
        boot = archive.historical_path_learning_boot()
        post = ref(boot.post_path)
        archive.require_current_boot(post,source_commit=q["source_commit"],source_qualification=qref,context=boot)
        p.update(boot=post,normalization="observed_close_range_v1",data_terminal=terminal,data_result=result,data_final=final,
                 inputs={str(y):r["years"][str(y)]["archive"]["arrays"] for y in YEARS},
                 output_names=[f"EPOCH_{n:02d}.npz" for n in (0,*EPOCHS)],
                 seed=SEED,batch_rows=BATCH,hidden=HIDDEN,epoch_rungs=list(EPOCHS),
                 optimizer={"name":"AdamW","lr":1e-4,"weight_decay":1e-4,"gradient_clip":1.},
                 loss="equal price/ternary tasks; FIT RMS normalized masked coordinate MSE plus proper categorical NLL",
                 escalation="2025 terminal, MFE, adverse MSE and NLL all strictly improve over initial causal persistence and last accepted rung by 1e-6; stop at first failed rung",
                 primary_reference="FIT conditional mean and Laplace class probabilities by causal prior M5 interval direction",
                 final_selection="last accepted checkpoint or first epoch if none accepted; freeze before 2026 data access")
    return p


def policy(stage,binding,active):
    policy_ref=ref(host.POLICY); p=read(policy_ref); work=p["current_work"]; node=work["direction_low_adverse_work"]
    key=NAMES[stage].lower(); lane=p[key]
    need(lane==node[key] and lane["plan"]==binding and lane["remaining_invocations"]==1
         and all(p.get(k) is False for k in (*host.FLAGS,"tf32_allowed"))
         and lane["training_authorized"] is lane["TEST_authorized"] is node["TEST_authorized"] is False
         and lane["execution_authorized"] is active and lane["research_fit_authorized"] is (active and stage=="fit"),"EXACT_STAGE_POLICY")
    if active:
        need(lane["state"]=="ACTIVE" and all(o["active_plan"]==binding and o["active_stage"]==key for o in (work,node))
             and lane["preflight"]==ref(root(stage,"_PREFLIGHT.json")),"ACTIVE")
    else:
        need(lane["state"]=="PREPARED" and all(o["prepared_plan"]==binding and o["active_plan"] is None for o in (work,node)),"PREPARED")
    return policy_ref,lane


def materialize(p,guard):
    guard["active_inputs"]=[p["inputs"]["feature_archive"]["path"]]
    provider=previous.cache.load_snapshot(p["inputs"]["snapshot"])
    layout=previous.genuine._layout(provider.surfaces)
    need(len(layout["names"])==WIDTH and set(provider.tf_values)==set(TIMEFRAMES)
         and len(provider.profile["local_specialists"])==8 and len(provider.profile["native_xau_d1_context_fields"])==4,
         "EXACT_ALL_GENUINE_FIVE_TF")
    guard["active_inputs"]=[p["inputs"]["raw_tape"]["path"]]
    tape=raw_owner.load_tape(p)
    years={}
    retained=provider.surfaces["retained_issue_rows"]
    issue_clock=provider.issue_ns[retained]
    for year in YEARS:
        lo,hi,cutoff=year_bounds(year)
        use=(issue_clock>=lo)&(issue_clock<hi)&(issue_clock+1440*60_000_000_000<cutoff)&provider.input_ready[retained]
        rows=retained[use]; issue=provider.issue_ns[rows]
        need(len(rows)>0 and np.all(np.diff(issue)>0),"EXACT_READY_M5_COHORT")
        values=previous.genuine._project(provider,layout,issue,rows)
        y=np.empty((len(rows),H,7),np.float32)
        at=np.searchsorted(tape.issue_ns,issue)
        need(np.array_equal(tape.issue_ns[at],issue) and np.array_equal(tape.source_row[at],rows),"RAW_PROVIDER_JOIN")
        before=np.maximum(at-1,0)
        observed=(at>0)&(tape.issue_ns[before]+BAR==issue)
        state=np.where(observed,np.sign(tape.ohlc[at,3]-tape.ohlc[before,3])+1,3).astype(np.int8)
        counts=np.zeros((H,7),np.int64)
        for start in range(0,len(rows),2048):
            take=slice(start,start+2048)
            facts=path_targets.gather_horizon_path(tape,issue[take],source_rows=rows[take],
                                                  horizon_minutes=HORIZONS,fold_upper_ns=cutoff)
            price=facts["target_bps"]; known=facts["raw_mask"]
            need(np.array_equal(facts["native_source_rows"],rows[take]) and np.array_equal(np.isfinite(price),known),
                 "CANONICAL_BPS_PATH_MASK")
            cast=price.astype(np.float32)
            need(np.array_equal(np.isfinite(cast),known) and np.array_equal(np.sign(cast[known]),np.sign(price[known])),
                 "EXACT_FLOAT32_TARGET_SUPPORT_AND_SIGN")
            y[take]=cast; counts+=known.sum(axis=0)
        packed={"values":values,"issue_ns":issue,"source_rows":rows,"current_sign":state,"target_bps":y}
        years[str(year)]={"archive":data.study._publish_direction_path_npz(root("data"),f"YEAR_{year}.npz",packed),
                          "rows":len(rows),"bounds":[lo,hi,cutoff],"known_counts":counts.tolist(),
                          "axis":previous.model._axis_report(issue,rows)}
        print("DATA",year,len(rows),int(counts.sum()),flush=True)
        del values,y,packed,facts,price,cast,known
    guard["active_inputs"]=[]
    return {"years":years,"columns":layout["names"],"timeframes":list(TIMEFRAMES),"fit_calls":0}


def load_pack(p,year,guard):
    binding=p["inputs"][str(year)]; guard["active_inputs"]=[binding["path"]]
    a=previous.prior.load(binding,ARRAYS)
    lo,hi,cutoff=year_bounds(year); issues=a["issue_ns"]; target=a["target_bps"]
    need(a["values"].shape==(len(issues),WIDTH) and a["values"].dtype==np.float32
         and target.shape==(len(issues),H,7) and target.dtype==np.float32
         and len(issues)>0 and np.all(np.diff(issues)>0) and issues[0]>=lo and issues[-1]<hi
         and issues[-1]+HORIZONS[-1]*60_000_000_000<cutoff
         and a["current_sign"].dtype==np.int8 and np.all((a["current_sign"]>=0)&(a["current_sign"]<=3)),"EXACT_YEAR_PACK")
    guard["active_inputs"]=[]
    return a


def range_pairs(names):
    """Recover the support for each close-range value from the same lane and window."""
    suffix = "close_distance_below_high_range_fraction"
    positions = {name:i for i,name in enumerate(names)}
    pairs = [[i,positions[name[:-len(suffix)]+"close_range_observed"]]
             for i,name in enumerate(names) if name.endswith(suffix)]
    need(len(positions)==len(names)==WIDTH and len(pairs)==11
         and sum(names[i].startswith("snapshot:") for i,j in pairs)==5, "RANGE_SUPPORT_LAYOUT")
    return pairs


def range_fit_values(x,pairs):
    """Restore observed-only means before accumulating FIT moments. Missing is never an observed zero."""
    values,support = np.asarray(pairs,dtype=np.int64).T
    raw,weight = x[:,values],x[:,support]
    need(np.isfinite(weight).all() and np.all((weight>=0)&(weight<=1))
         and np.isfinite(raw).all() and np.all(raw[weight==0]==0),"RANGE_STORAGE")
    return np.divide(raw,weight,out=np.full_like(raw,np.nan),where=weight>0)


def normalize_compact(x,mean,scale,pairs):
    z = (x-mean)/scale
    if pairs is None:
        return z  # Immutable legacy checkpoints have no support binding.
    values,support = pairs.T
    raw,weight = x[:,values],x[:,support]
    need(bool(((weight>=0)&(weight<=1)&torch.isfinite(raw)&((weight>0)|(raw==0))).all()),"RANGE_STORAGE")
    valid = weight>0
    observed = raw/torch.where(valid,weight,1.)
    z[:,values] = torch.where(valid,(observed-mean[values])/scale[values],0.)
    return z


def range_moments(blocks,pairs):
    selected = np.concatenate([range_fit_values(block,pairs) for block in blocks])
    observed = np.isfinite(selected).sum(0)
    need(np.all(observed>0),"RANGE_FIT_SUPPORT")
    mean = np.nanmean(selected,axis=0,dtype=np.float64)
    scale = np.nanstd(selected,axis=0,dtype=np.float64)
    need(np.isfinite(mean).all() and np.all(scale>0),"RANGE_FIT_MOMENTS")
    return mean,scale,observed


def statistics(packs,*,columns):
    scaler=StandardScaler()
    counts=np.zeros((4,H,7),np.int64); total=np.zeros((4,H,7)); squares=np.zeros_like(total)
    classes=np.zeros((4,H,3),np.int64)
    for pack in packs:
        for start in range(0,len(pack["values"]),2048):
            take=slice(start,start+2048); scaler.partial_fit(pack["values"][take])
            targets=pack["target_bps"][take]; states=pack["current_sign"][take]
            for state in range(4):
                y=targets[states==state].astype(np.float64); known=np.isfinite(y)
                counts[state]+=known.sum(axis=0); safe=np.where(known,y,0.)
                total[state]+=safe.sum(axis=0); squares[state]+=(safe*safe).sum(axis=0)
                for label in range(3):
                    classes[state,:,label]+=((np.sign(y[...,0])+1==label)&known[...,0]).sum(axis=0)
    n=counts.sum(axis=0)
    need(np.all(n>0) and np.all(squares.sum(axis=0)>0) and np.isfinite(scaler.scale_).all(),"SUPPORTED_FIT_COORDINATES")
    mean=total.sum(axis=0)/n
    rms=np.sqrt(squares.sum(axis=0)/n)
    conditional=np.divide(total,counts,out=np.broadcast_to(mean,total.shape).copy(),where=counts>0)
    prior=(classes.sum(axis=0)+1)/(classes.sum(axis=(0,2))[:,None]+3)
    persistence=(classes+1)/(classes.sum(axis=2,keepdims=True)+3)
    pairs=range_pairs(columns)
    selected=np.asarray(pairs)[:,0]
    input_mean,input_scale=scaler.mean_.copy(),scaler.scale_.copy()
    input_mean[selected],input_scale[selected],support=range_moments([p["values"] for p in packs],pairs)
    return {"input_mean":input_mean,"input_scale":input_scale,"range_pairs":pairs,"range_known":support,
            "normalization":"observed_close_range_v1","known":n,"rms":rms,"mean":mean,
            "conditional":conditional,"prior":prior,"persistence":persistence,
            "fit_rows":sum(len(a["values"]) for a in packs)}


def latent(mean):
    out=mean.copy()
    for lo,hi in ((2,3),(5,6)):
        need(np.all(mean[...,lo]>=0) and np.all(mean[...,hi]>=mean[...,lo]),"ORDERED_MAE_FIT_MEANS")
        out[...,lo]=np.sqrt(mean[...,lo]); out[...,hi]=np.sqrt(mean[...,hi]-mean[...,lo])
    return out


class PathModel(nn.Module):
    def __init__(self,stats):
        super().__init__()
        if "normalization" in stats:
            need(stats["normalization"]=="observed_close_range_v1" and np.shape(stats["range_pairs"])==(11,2)
                 and np.all(np.asarray(stats["range_known"])>0),"RANGE_IDENTITY")
            self.register_buffer("range_pairs",torch.tensor(stats["range_pairs"],dtype=torch.long))
        else:
            need("range_pairs" not in stats and "range_known" not in stats,"INCOMPLETE_RANGE_IDENTITY")
            self.register_buffer("range_pairs",None)
        self.shared=nn.Sequential(nn.Linear(WIDTH,HIDDEN),nn.SiLU())
        self.head=nn.Linear(HIDDEN,H*10)
        nn.init.zeros_(self.head.weight); nn.init.zeros_(self.head.bias)
        scale=stats["rms"].copy(); scale[:,[2,3,5,6]]=np.sqrt(scale[:,[2,3,5,6]])
        for name,value in (("input_mean",stats["input_mean"]),("input_scale",stats["input_scale"]),
                           ("base",latent(stats["conditional"])),("latent_scale",scale),
                           ("base_log",np.log(stats["persistence"])),("target_rms",stats["rms"])):
            self.register_buffer(name,torch.tensor(value,dtype=torch.float32))

    def forward(self,x,state):
        residual=self.head(self.shared(normalize_compact(x,self.input_mean,self.input_scale,self.range_pairs))).reshape(-1,H,10)
        price_latent=self.base[state]+residual[...,:7]*self.latent_scale
        prices=decoder.decode_latents(price_latent.reshape(-1,7)).reshape(-1,H,7)
        return prices,self.base_log[state]+residual[...,7:]


def batch(pack,take):
    x=torch.from_numpy(pack["values"][take]); state=torch.from_numpy(pack["current_sign"][take].astype(np.int64))
    raw=pack["target_bps"][take]; known=torch.from_numpy(np.isfinite(raw))
    y=torch.from_numpy(np.nan_to_num(raw,nan=0.)); label=(torch.sign(y[...,0])+1).long()
    return x,state,y,known,label


def errors(prices,logits,y,known,labels,rms):
    squared=((prices-y)/rms).square()*known
    logloss=-torch.log_softmax(logits,dim=-1).gather(-1,labels[...,None]).squeeze(-1)*known[...,0]
    return squared,logloss


def score(model,pack,stats,reference=None):
    sums=np.zeros((H,7)); nll=np.zeros(H); counts=np.zeros((H,7),np.int64); absolute=np.zeros((H,7))
    correct=np.zeros(H,np.int64)
    if model is not None: model.eval()
    rms=torch.tensor(stats["rms"],dtype=torch.float32)
    with torch.no_grad():
        for start in range(0,len(pack["values"]),BATCH):
            x,state,y,known,labels=batch(pack,slice(start,start+BATCH))
            if reference=="prior":
                prices=torch.tensor(stats["mean"],dtype=torch.float32).expand_as(y)
                logits=torch.tensor(np.log(stats["prior"]),dtype=torch.float32).expand(len(x),-1,-1)
            else:
                prices,logits=model(x,state)
            sq,nl=errors(prices,logits,y,known,labels,rms)
            sums+=sq.double().sum(dim=0).numpy(); nll+=nl.double().sum(dim=0).numpy()
            counts+=known.sum(dim=0).numpy(); absolute+=((prices-y).abs()*known).double().sum(dim=0).numpy()
            correct+=((logits.argmax(dim=-1)==labels)&known[...,0]).sum(dim=0).numpy()
    need(np.all(counts>0) and np.isfinite(sums).all() and np.isfinite(nll).all(),"EXACT_SCORE_SUPPORT")
    rmse=sums/counts; direction=nll/counts[:,0]
    return {"rows":len(pack["values"]),"terminal_MSE":float(rmse[:,0].mean()),
            "MFE_MSE":float(rmse[:,[1,4]].mean()),"adverse_MSE":float(rmse[:,[2,3,5,6]].mean()),
            "direction_NLL":float(direction.mean()),"known_counts":counts.tolist(),
            "normalized_MSE_by_lead":rmse.tolist(),"MAE_bps_by_lead":(absolute/counts).tolist(),
            "direction_NLL_by_lead":direction.tolist(),"direction_accuracy_by_lead":(correct/counts[:,0]).tolist()}


METRICS=("terminal_MSE","MFE_MSE","adverse_MSE","direction_NLL")


def improved(candidate,baseline):
    return all(candidate[k]+1e-6<baseline[k] for k in METRICS)


def state_key(name):
    return "model_"+name.replace(".","__")


def checkpoint(model,optimizer,epoch,*,output_root=None):
    arrays={state_key(k):v.detach().cpu().numpy().copy() for k,v in model.state_dict().items()}
    for i,param in enumerate(model.parameters()):
        for k,v in optimizer.state[param].items():
            if isinstance(v,torch.Tensor): arrays[f"optimizer_{i}_{k}"]=v.detach().cpu().numpy().copy()
    arrays["rng"]=torch.get_rng_state().numpy().copy()
    dest=root("fit") if output_root is None else output_root
    saved=data.study._publish_direction_path_npz(dest,f"EPOCH_{epoch:02d}.npz",arrays)
    return host.publish(dest/f"EPOCH_{epoch:02d}.json",{"epoch":epoch,"checkpoint":saved,"test_data_used":False})


def restore(model,record):
    binding=record["checkpoint"]["arrays"]
    need(ref(Path(binding["path"]))==binding,"FROZEN_CHECKPOINT_SHA")
    with np.load(binding["path"],allow_pickle=False) as a:
        need({k for k in a.files if k.startswith("model_")}=={state_key(k) for k in model.state_dict()},
             "EXACT_MODEL_NORMALIZATION_VERSION")
        state={k:torch.from_numpy(a[state_key(k)].copy()) for k in model.state_dict()}
        if model.range_pairs is not None:
            need(torch.equal(model.range_pairs,state["range_pairs"]) and
                 all(torch.equal(state[k],v) for k,v in model.named_buffers()),"CHECKPOINT_RANGE_IDENTITY")
    model.load_state_dict(state,strict=True)
    need(all(torch.equal(v,state[k]) for k,v in model.state_dict().items()),"FROZEN_CHECKPOINT_READBACK")


def train(p,guard):
    torch.manual_seed(SEED); torch.set_num_threads(1); torch.use_deterministic_algorithms(True)
    packs=[load_pack(p,year,guard) for year in YEARS[:4]]
    stats=statistics(packs,columns=read(p["data_result"])["columns"])
    model=PathModel(stats)
    optimizer=torch.optim.AdamW(model.parameters(),lr=1e-4,weight_decay=1e-4)
    known=torch.tensor(stats["known"],dtype=torch.float32); rms=model.target_rms
    # Freeze initialization/statistics before the validation archive is opened.
    stats_ref=host.publish(root("fit")/"FIT_STATISTICS.json",{k:v.tolist() if isinstance(v,np.ndarray) else v for k,v in stats.items()})
    initial_checkpoint=checkpoint(model,optimizer,0)
    restore(model,read(initial_checkpoint))
    validation=load_pack(p,2025,guard)
    baseline=score(model,validation,stats)
    prior=score(None,validation,stats,reference="prior")
    initial_ref=host.publish(root("fit")/"INITIAL.json",{"stats":stats_ref,"checkpoint":initial_checkpoint,
                            "persistence":baseline,"prior":prior,"zero_head":True})
    steps=0; epoch=0; accepted=None; selected=None; history=[]; members=[stats_ref,initial_checkpoint,initial_ref]
    shared_contact=False; head_contact=False
    for budget in EPOCHS:
        while epoch<budget:
            model.train()
            for pack in packs:
                for start in range(0,len(pack["values"]),BATCH):
                    x,state,y,mask,labels=batch(pack,slice(start,start+BATCH))
                    optimizer.zero_grad(set_to_none=True)
                    prices,logits=model(x,state)
                    sq,nl=errors(prices,logits,y,mask,labels,rms)
                    scale=stats["fit_rows"]/len(x)
                    loss=.5*scale*((sq.sum(dim=0)/known).mean()+(nl.sum(dim=0)/known[:,0]).mean())
                    need(bool(torch.isfinite(loss)),"FINITE_TRAIN_LOSS")
                    loss.backward()
                    if not shared_contact:
                        shared_contact=bool(model.shared[0].weight.grad.abs().max()>0)
                    if not head_contact:
                        head_contact=bool(model.head.weight.grad.abs().max()>0)
                    nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
                    optimizer.step(); steps+=1
            epoch+=1
        checkpoint_ref=checkpoint(model,optimizer,epoch)
        restore(model,read(checkpoint_ref))
        measured=score(model,validation,stats)
        passed=improved(measured,baseline) and (accepted is None or improved(measured,read(accepted)["validation"]))
        validation_ref=host.publish(root("fit")/f"VALIDATION_{epoch:02d}.json",
                                     {"checkpoint":checkpoint_ref,"validation":measured,"passed":passed})
        members.extend((checkpoint_ref,validation_ref))
        history.append({"epoch":epoch,"checkpoint":checkpoint_ref,"validation":validation_ref,
                        "passed":passed,**{k:measured[k] for k in METRICS}})
        print("EPOCH",epoch,"PASS" if passed else "STOP",{k:round(measured[k],7) for k in METRICS},flush=True)
        if selected is None or passed: selected=checkpoint_ref
        if not passed: break
        accepted=validation_ref
    need(shared_contact and head_contact,"GENUINE_SHARED_AND_HEAD_GRADIENT_CONTACT")
    selected_record=read(selected)
    restore(model,selected_record)
    freeze=host.publish(root("fit")/"FREEZE.json",{"selected":selected,"epoch":selected_record["epoch"],
                         "selection_history":history,"stats":stats_ref,"frozen_before_later_DEV":True,"test_data_used":False})
    members.append(freeze)
    need(read(freeze)["selected"]==selected,"FREEZE_READBACK")
    del packs,validation,optimizer
    later=load_pack(p,2026,guard)
    later_score=score(model,later,stats)
    baseline_model=PathModel(stats)
    later_baseline=score(baseline_model,later,stats)
    later_prior=score(None,later,stats,reference="prior")
    need(read(freeze)["selected"]==selected,"UNCHANGED_FROZEN_LATER_SCORE")
    later_ref=host.publish(root("fit")/"LATER_DEV.json",{"freeze":freeze,"candidate":later_score,"persistence":later_baseline,
                              "prior":later_prior,"test_data_used":False})
    members.append(later_ref)
    return {"fit_calls":1,"fit_rows":stats["fit_rows"],"optimizer_steps":steps,"epochs_completed":epoch,"selected_epoch":selected_record["epoch"],
            "history":history,"shared_gradient_contact":shared_contact,"head_gradient_contact":head_contact,"initial":initial_ref,"freeze":freeze,"later_DEV":later_ref,"members":members,
            "economic_edge_proven":False,"test_data_used":False}


def bundle(stage,label,binding,refs):
    return archive.write_local_archive(NAMES[stage],NAMES[stage].lower(),label,binding,
        {host.typed(v):v for v in refs},context.archive_paths(label,name=NAMES[stage]))


def main():
    parser=argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("stage",choices=("data","fit"))
    parser.add_argument("phase",choices=("plan","preflight","run","final","inspect-pre","dispatch","inspect-post"))
    args=parser.parse_args();stage,phase=args.stage,args.phase
    if phase!="run": cap=host.capped()
    if phase in ("inspect-pre","dispatch","inspect-post"):
        need(stage=="fit","FIT_ONLY_BOOT")
        boot=archive.historical_path_learning_boot(); q=read(ref(boot.qual_path))
        print(archive.boot_phase(phase,ref(boot.scope_path),q["source_commit"],cap,context=boot));return
    if phase=="plan":
        data.frozen._price_fact_dev_payload_guard({"inputs":{},"output_root":str(root(stage)),"output_names":[]})
        print(host.publish(root(stage,"_PLAN.json"),plan(stage)));return
    binding=ref(root(stage,"_PLAN.json")); p=read(binding); guard=data.frozen._price_fact_dev_payload_guard(p)
    if phase!="final":
        need(p==plan(stage),"EXACT_PLAN")
    else:
        host.head_clear(p["source_commit"])
    if phase=="preflight":
        policy(stage,binding,False);need(not root(stage).exists() and guard["physical_payload_opens"]=={},"FRESH_PREFLIGHT")
        pf=host.publish(root(stage,"_PREFLIGHT.json"),{"status":"READY","plan":binding,"physical_payload_opens":{},"test_data_used":False})
        refs=[binding,pf,p["qualification"],p["parent_terminal"],*read(p["qualification"])["sources"]]
        if stage=="data": refs.extend(v for v in p["inputs"].values() if Path(v["path"]).suffix==".json")
        else: refs.extend((p["data_terminal"],p["data_result"],p["data_final"],*archive.boot_archive_refs(p["boot"],context=archive.historical_path_learning_boot())))
        print(bundle(stage,"SOURCE",binding,list({v["path"]:v for v in refs}.values())));return
    if phase=="run":
        cap=data.execution_proof(); policy_ref,lane=policy(stage,binding,True)
        context.archive_verified(lane["source_archive"],binding,"SOURCE",name=NAMES[stage])
        need(read(lane["preflight"])["physical_payload_opens"]=={},"NO_PREFLIGHT_PAYLOAD")
        root(stage).mkdir()
        claim=host.publish(root(stage)/"CLAIM.json",{"plan":binding,"policy":policy_ref,"execution":cap,
                           "source_archive":lane["source_archive"],"remaining_invocations":0,"TEST_authorized":False})
        start=time.monotonic()
        try:
            guard["enabled"]=True
            r=materialize(p,guard) if stage=="data" else train(p,guard)
            guard["enabled"]=False
            host.head_clear(p["source_commit"])
            need(ref(host.POLICY)==policy_ref and not guard["denied_attempts"] and not FIREWALL["denied_attempts"],"SOURCE_PAYLOAD_BOOKEND")
            result=host.publish(root(stage)/"RESULT.json",{**r,"plan":binding,"claim":claim,"payload":guard,
                "source_unchanged":True,"test_data_used":False})
        except Exception as exc:
            guard["enabled"]=False
            host.publish(root(stage)/"TERMINAL.json",{"status":"ABORTED","exit_code":1,"plan":binding,"claim":claim,
                "remaining_invocations":0,"relaunch_allowed":False,"test_data_used":False,"failure":str(exc),"wall_seconds":time.monotonic()-start})
            raise
        print(host.publish(root(stage)/"TERMINAL.json",{"status":"COMPLETE","exit_code":0,"plan":binding,"claim":claim,
                "result":result,"remaining_invocations":0,"relaunch_allowed":False,"source_unchanged":True,"test_data_used":False,
                "wall_seconds":time.monotonic()-start}));return
    terminal=ref(root(stage)/"TERMINAL.json");t=read(terminal)
    need(t["plan"]==binding and t["remaining_invocations"]==0 and t["test_data_used"] is False,"CLOSED_TERMINAL")
    refs=[binding,terminal,t["claim"],ref(root(stage,"_RUN.log"))]
    if t["exit_code"]==0:refs.extend((t["result"],*read(t["result"]).get("members",[])))
    print(bundle(stage,"FINAL",binding,refs))


if __name__=="__main__":
    main()

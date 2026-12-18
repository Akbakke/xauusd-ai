"""One FIT-only convex correction of terminal and direction residual amplitude."""

import argparse
import time
from pathlib import Path

from gx1.contracts.native_m5_direction_io_firewall_v1 import install_native_m5_direction_io_firewall

if __name__ == "__main__":
    FIREWALL = install_native_m5_direction_io_firewall()

import numpy as np
import torch
from scipy.optimize import brentq

from gx1.audit import native_m5_historical_path_gradient_v1 as diagnosis

learning = diagnosis.learning
host, archive, context, data = learning.host, learning.archive, learning.context, learning.data
need, ref, read = learning.need, learning.ref, learning.read
NAME = "M5_HISTORICAL_PATH_RESIDUAL_CALIBRATION_20261218_001"
KEY = NAME.lower()
ROOT = host.EVIDENCE / NAME
PARENT = {"path": str(diagnosis.ROOT / "TERMINAL.json"),
          "sha256": "d850a630c54f99deecaac9d15b87923211b87ed1a28d408282a224762f6733fd"}


CHRONOLOGICAL = False
RECOVERY = False
DIAGNOSIS_TERMINAL = PARENT
ORIGINAL_NAME = NAME
ORIGINAL_TERMINAL = {"path": str(ROOT/"TERMINAL.json"),
                     "sha256": "ec6dae89c87f1fcc1b946f68489cd13739723d766d1c652518e7301733b5771f"}


FAILED_PREFIX_TERMINAL={"path":str(host.EVIDENCE/archive.HISTORICAL_PATH_CHRONO_CALIBRATION_NAME/"TERMINAL.json"),
                        "sha256":"857c152a09f71271d7464ee43d21c654d87ac7352f3b566390f100f143776c8d"}


def select_chronological(*,recover=False):
    global CHRONOLOGICAL,RECOVERY,NAME,KEY,ROOT,PARENT
    CHRONOLOGICAL=True
    RECOVERY=recover
    NAME=(archive.HISTORICAL_PATH_CHRONO_CALIBRATION_NAME.replace("_001","_002") if recover
          else archive.HISTORICAL_PATH_CHRONO_CALIBRATION_NAME)
    KEY=NAME.lower()
    ROOT=host.EVIDENCE/NAME
    PARENT=FAILED_PREFIX_TERMINAL if recover else ORIGINAL_TERMINAL


def terminal_scale(cross,energy,baseline):
    """Exact weighted convex mean-square optimum on [0,1]."""
    need(np.isfinite([cross,energy,baseline]).all() and energy>0,"FINITE_TERMINAL_RESIDUAL")
    alpha=float(np.clip(-cross/energy,0.,1.))
    def loss(a):return float(baseline+2*a*cross+a*a*energy)
    return {"alpha":alpha,"loss_at_0":loss(0.),"loss_at_1":loss(1.),"loss_at_alpha":loss(alpha),
            "cross":float(cross),"residual_energy":float(energy),"derivative_at_0":float(2*cross),
            "derivative_at_1":float(2*(cross+energy))}


def direction_scale(evaluate):
    """One scalar logit interpolation minimizes the exact proper NLL."""
    base,lower=evaluate(0.); original,upper=evaluate(1.)
    alpha=0. if lower>=0 else 1. if upper<=0 else float(brentq(lambda a:evaluate(a)[1],0.,1.,xtol=1e-8))
    value,derivative=evaluate(alpha)
    need((alpha==0. and derivative>=0.) or (alpha==1. and derivative<=0.) or abs(derivative)<1e-7,
         "CONVEX_DIRECTION_OPTIMUM")
    return {"alpha":alpha,"loss_at_0":base,"loss_at_1":original,"loss_at_alpha":value,
            "derivative_at_0":lower,"derivative_at_1":upper,"derivative_at_alpha":derivative}


def direction_objective(rows,base_logits,counts,alpha):
    loss=np.zeros(learning.H); gradient=np.zeros(learning.H)
    for state,labels,known,candidate in rows:
        for start in range(0,len(state),1024):
            take=slice(start,start+1024)
            base=base_logits[state[take]]
            delta=candidate[take].astype(np.float64)-base
            z=base+alpha*delta; z-=z.max(axis=-1,keepdims=True)
            exp=np.exp(z); total=exp.sum(axis=-1)
            labels_slice=labels[take][...,None]; mask=known[take]
            actual=np.take_along_axis(z,labels_slice,axis=-1)[...,0]
            actual_delta=np.take_along_axis(delta,labels_slice,axis=-1)[...,0]
            loss+=((np.log(total)-actual)*mask).sum(axis=0)
            gradient+=(((exp*delta).sum(axis=-1)/total-actual_delta)*mask).sum(axis=0)
    return float((loss/counts).mean()),float((gradient/counts).mean())


def calibrate(model,p,stats,guard,*,years=learning.YEARS[:4],own_fit=True):
    cross=np.zeros(learning.H);energy=np.zeros(learning.H);base_sse=np.zeros(learning.H)
    terminal_count=np.zeros(learning.H,np.int64)
    direction_rows=[]
    base_logits=model.base_log.detach().numpy().astype(np.float64)
    with torch.no_grad():
        for year in years:
            pack=learning.load_pack(p,year,guard)
            n=len(pack["issue_ns"])
            logits_out=np.empty((n,learning.H,3),np.float32); labels_out=np.empty((n,learning.H),np.uint8)
            mask_out=np.empty((n,learning.H),np.bool_)
            for start in range(0,n,learning.BATCH):
                take=slice(start,start+learning.BATCH)
                x,state,y,mask,labels=learning.batch(pack,take)
                prices,logits=model(x,state)
                baseline=model.base[state][...,0].double()
                target=y[...,0].double(); known=mask[...,0]
                delta=prices[...,0].double()-baseline; err=baseline-target
                cross+=(err*delta*known).sum(dim=0).numpy()
                energy+=(delta.square()*known).sum(dim=0).numpy()
                base_sse+=(err.square()*known).sum(dim=0).numpy()
                terminal_count+=known.sum(dim=0).numpy()
                logits_out[take]=logits.numpy();labels_out[take]=labels.numpy();mask_out[take]=known.numpy()
            direction_rows.append((pack["current_sign"].copy(),labels_out,mask_out,logits_out))
            print("CALIBRATION FIT",year,n,flush=True)
            del pack,logits_out,labels_out,mask_out
    need(np.all(terminal_count>0) and (not own_fit or np.array_equal(terminal_count,stats["known"][:,0])),
         "EXACT_CALIBRATION_TERMINAL_SUPPORT")
    den=terminal_count*stats["rms"][:,0]**2
    terminal=terminal_scale(float((cross/den).mean()),float((energy/den).mean()),float((base_sse/den).mean()))
    direction=direction_scale(lambda a:direction_objective(direction_rows,base_logits,terminal_count,a))
    need(terminal["loss_at_alpha"]<=min(terminal["loss_at_0"],terminal["loss_at_1"])+1e-10
         and direction["loss_at_alpha"]<=min(direction["loss_at_0"],direction["loss_at_1"])+1e-10,"FIT_CONVEX_DOMINANCE")
    return {"terminal":terminal,"direction":direction,"rows":sum(len(row[0]) for row in direction_rows),"known_by_lead":terminal_count.tolist()}


class Calibrated(torch.nn.Module):
    def __init__(self,model,terminal,direction):
        super().__init__();self.model=model;self.terminal=terminal;self.direction=direction

    def forward(self,x,state):
        prices,logits=self.model(x,state)
        if self.terminal!=1.:
            prices=prices.clone()
            base=self.model.base[state][...,0]
            prices[...,0]=base+self.terminal*(prices[...,0]-base)
        if self.direction!=1.:
            base=self.model.base_log[state];logits=base+self.direction*(logits-base)
        return prices,logits


def plan():
    qref=ref(ROOT.with_name(NAME+("_SOURCE_QUALIFICATION.json" if CHRONOLOGICAL else "_SOURCE_QUALIFICATION_002.json")))
    q=read(qref);host.head_clear(q["source_commit"])
    need(q["status"]=="PASS_SCOPED_SOURCE_AND_FOCUSED_TESTS" and q["cases_passed"]>0 and q["real_models_or_data_loaded"] is False,"QUALIFICATION")
    parent=read(DIAGNOSIS_TERMINAL);diag=read(parent["result"]);diag_final=ref(context.archive_paths("FINAL",name=diagnosis.NAME)[2])
    context.archive_verified(diag_final,parent["plan"],"FINAL",name=diagnosis.NAME)
    need(parent["status"]=="COMPLETE" and parent["exit_code"]==0 and parent["test_data_used"] is False
         and diag["optimizer_updates"]==0 and diag["matched_batches"]==32,"VERIFIED_GRADIENT_DIAGNOSIS")
    s=diag["summary"]
    need(all(s["epoch1"]["combined_relative_descent"][key]["negative"]==0
             and s["epoch1"]["task_objective_mean"][key]>s["initial"]["task_objective_mean"][key]
             for key in ("terminal","direction")),"MEASURED_PRIMARY_RESIDUAL_DEGRADATION_WITH_SHARED_DESCENT")
    t,fp,result,final,initial,i,f=diagnosis.parent()
    dt,dr,df,prepared=learning.data_parent()
    inputs={str(y):prepared["years"][str(y)]["archive"]["arrays"] for y in learning.YEARS}
    need(inputs==fp["inputs"],"EXACT_MATCHED_DATA");inputs["checkpoint"]=f["checkpoint"]["arrays"]
    result_plan={"name":NAME,"source_commit":q["source_commit"],"qualification":qref,"parent_terminal":PARENT,
            "diagnosis_result":parent["result"],"diagnosis_final":diag_final,
            "fit_terminal":diagnosis.PARENT,"fit_plan":t["plan"],"fit_result":t["result"],"fit_final":final,
            "data_terminal":dt,"data_result":dr,"data_final":df,"statistics":initial["stats"],
            "epoch1_record":read(result["freeze"])["selected"],"inputs":inputs,
            "output_root":str(ROOT),"output_names":[],"fit_years":[2021,2022,2023,2024],"score_years":[2025,2026],
            "timeframes":list(learning.TIMEFRAMES),"horizons":list(learning.HORIZONS),
            "design":"Two independent constrained scalars [0,1] on frozen terminal mean and ternary logit residuals over original FIT-only persistence; equally weighted all 288 leads. Six price excursion outputs unchanged.",
            "fit_calls":2,"model_optimizer_updates":0,"maximum_invocations":1,"TEST_authorized":False}
    if CHRONOLOGICAL:
        original=read(ORIGINAL_TERMINAL); original_result=read(original["result"])
        original_final=ref(context.archive_paths("FINAL",name=ORIGINAL_NAME)[2])
        context.archive_verified(original_final,original["plan"],"FINAL",name=ORIGINAL_NAME)
        cal=read(original_result["calibration"])["calibration"]
        need(original["status"]=="COMPLETE" and original["test_data_used"] is False
             and all(cal[k]["loss_at_1"]<cal[k]["loss_at_0"] for k in ("terminal","direction")),
             "EXACT_FULL_FIT_GENERALIZATION_GAP")
        boot=archive.historical_path_chrono_calibration_boot()
        post=ref(boot.post_path)
        if RECOVERY:
            failed=read(FAILED_PREFIX_TERMINAL);failed_plan=read(failed["plan"])
            failed_final=ref(context.archive_paths("FINAL",name=boot.name)[2])
            context.archive_verified(failed_final,failed["plan"],"FINAL",name=boot.name)
            need(failed["status"]=="ABORTED" and failed["failure"]=="EARLY_DEVELOPMENT_DATA_EXACT_24H_PREFIX_PURGE"
                 and failed["remaining_invocations"]==0 and failed["test_data_used"] is False
                 and failed_plan["boot"]==post and set(x.name for x in Path(FAILED_PREFIX_TERMINAL["path"]).parent.iterdir())
                     =={"CLAIM.json","TERMINAL.json"}, "PRE_MODEL_PURGE_FAILURE_ON_UNUSED_BOOT")
            archive.require_current_boot(post,source_commit=failed_plan["source_commit"],
                                         source_qualification=failed_plan["qualification"],context=boot)
            result_plan.update(failed_prefix_terminal=FAILED_PREFIX_TERMINAL,failed_prefix_final=failed_final,
                               recovery="Prior fresh boot is unused by model construction/optimization; exact pre-fit failed purge receipt.")
        else:
            archive.require_current_boot(post,source_commit=q["source_commit"],source_qualification=qref,context=boot)
        result_plan.update(boot=post,prefix_normalization="observed_close_range_v1",prior_calibration_result=original["result"],prior_calibration_final=original_final,
            diagnosis_terminal=DIAGNOSIS_TERMINAL,prefix_fit_years=[2021,2022,2023],calibration_year=2024,
            output_names=["EPOCH_00.npz","EPOCH_01.npz"],fit_calls=3,model_optimizer_updates="one_2021_2023_prefix_pass",
            design="Same two global scalar residual calibrators, learned on held 2024 issues using one frozen 2021–2023 prefix model. Transfer exactly to original full FIT checkpoint. All six path outputs retained.")
    return result_plan


def policy(binding,active):
    policy_ref=ref(host.POLICY);p=read(policy_ref);w=p["current_work"];node=w["direction_low_adverse_work"];lane=p[KEY]
    need(lane==node[KEY] and lane["plan"]==binding and lane["remaining_invocations"]==1
         and all(p.get(k) is False for k in (*host.FLAGS,"tf32_allowed"))
         and lane["training_authorized"] is lane["TEST_authorized"] is node["TEST_authorized"] is False
         and lane["execution_authorized"] is lane["research_fit_authorized"] is active and w["latest_terminal"]==PARENT,"EXACT_POLICY")
    if active:
        need(lane["state"]=="ACTIVE" and all(o["active_plan"]==binding and o["active_stage"]==KEY for o in (w,node))
             and lane["preflight"]==ref(ROOT.with_name(NAME+"_PREFLIGHT.json")),"ACTIVE")
    else:
        need(lane["state"]=="PREPARED" and all(o["prepared_plan"]==binding and o["active_plan"] is None for o in (w,node)),"PREPARED")
    return policy_ref,lane


def matched(original,calibrated):
    need(original["rows"]==calibrated["rows"] and original["known_counts"]==calibrated["known_counts"]
         and original["MFE_MSE"]==calibrated["MFE_MSE"] and original["adverse_MSE"]==calibrated["adverse_MSE"],"MATCHED_PRICE_PATH")
    for key in ("normalized_MSE_by_lead","MAE_bps_by_lead"):
        need(all(x[1:]==y[1:] for x,y in zip(original[key],calibrated[key],strict=True)),"EXACT_ALL_SIX_PATH_COORDINATES")


def fit_prefix(p,guard):
    packs=[learning.load_pack(p,year,guard) for year in p["prefix_fit_years"]]
    cutoff=int(np.datetime64("2024-01-01","ns").astype(np.int64))
    pack=packs[-1]
    take=pack["issue_ns"]+learning.HORIZONS[-1]*60_000_000_000<cutoff
    need(np.any(take),"NONEMPTY_MATURE_PREFIX")
    purged=int((~take).sum())
    if purged:
        packs[-1]={k:v[take] for k,v in pack.items()}
    del pack
    last_maturity=int(packs[-1]["issue_ns"][-1])+learning.HORIZONS[-1]*60_000_000_000
    need(last_maturity<cutoff,"PREFIX_MATURE_BEFORE_HELD")
    stats=learning.statistics(packs,columns=read(p["data_result"])["columns"])
    torch.manual_seed(learning.SEED)
    model=learning.PathModel(stats)
    optimizer=torch.optim.AdamW(model.parameters(),lr=1e-4,weight_decay=1e-4)
    known=torch.tensor(stats["known"],dtype=torch.float32)
    stats_ref=host.publish(ROOT/"PREFIX_FIT_STATISTICS.json",{k:v.tolist() if isinstance(v,np.ndarray) else v for k,v in stats.items()})
    initial=learning.checkpoint(model,optimizer,0,output_root=ROOT)
    learning.restore(model,read(initial))
    steps=0
    model.train()
    for pack in packs:
        for start in range(0,len(pack["values"]),learning.BATCH):
            take=slice(start,start+learning.BATCH)
            x,state,y,mask,labels=learning.batch(pack,take)
            optimizer.zero_grad(set_to_none=True)
            prices,logits=model(x,state)
            sq,nl=learning.errors(prices,logits,y,mask,labels,model.target_rms)
            loss=.5*(stats["fit_rows"]/len(x))*((sq.sum(dim=0)/known).mean()+(nl.sum(dim=0)/known[:,0]).mean())
            need(bool(torch.isfinite(loss)),"FINITE_PREFIX_LOSS")
            loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
            optimizer.step();steps+=1
    checkpoint=learning.checkpoint(model,optimizer,1,output_root=ROOT)
    learning.restore(model,read(checkpoint));model.eval()
    freeze=host.publish(ROOT/"PREFIX_FREEZE.json",{"checkpoint":checkpoint,"initial":initial,"statistics":stats_ref,
                           "fit_rows":stats["fit_rows"],"optimizer_steps":steps,"purged_2023_rows":purged,
                           "last_prefix_maturity_ns":last_maturity,"frozen_before_2024":True,"test_data_used":False})
    need(read(freeze)["checkpoint"]==checkpoint,"PREFIX_FREEZE_READBACK")
    del packs,optimizer
    return model,stats,freeze,[stats_ref,initial,checkpoint,freeze],steps


def measure(p,guard):
    torch.set_num_threads(1);torch.use_deterministic_algorithms(True);torch.manual_seed(learning.SEED)
    members=[];prefix_doc={};steps=0
    if CHRONOLOGICAL:
        prefix,prefix_stats,prefix_freeze,members,steps=fit_prefix(p,guard)
        cal=calibrate(prefix,p,prefix_stats,guard,years=(2024,),own_fit=False)
        prefix_doc={"prefix_freeze":prefix_freeze,"calibration_year":2024,"prefix_optimizer_steps":steps}
        del prefix,prefix_stats
    stats={k:(np.asarray(v) if isinstance(v,list) else v) for k,v in read(p["statistics"]).items()}
    model=learning.PathModel(stats)
    guard["active_inputs"]=[p["inputs"]["checkpoint"]["path"]]
    learning.restore(model,read(p["epoch1_record"]));model.eval()
    before={k:v.clone() for k,v in model.state_dict().items()}
    if not CHRONOLOGICAL:
        cal=calibrate(model,p,stats,guard)
    freeze=host.publish(ROOT/"CALIBRATION.json",{"calibration":cal,"checkpoint":p["epoch1_record"],
                         "statistics":p["statistics"],**prefix_doc,"frozen_before_score":True,"test_data_used":False})
    held=read(freeze);need(held["calibration"]==cal,"CALIBRATION_READBACK")
    calibrated_model=Calibrated(model,cal["terminal"]["alpha"],cal["direction"]["alpha"])
    original_result=read(p["fit_result"]); original_2025=read(original_result["history"][0]["validation"])["validation"]
    original_2026=read(original_result["later_DEV"])["candidate"]
    members.append(freeze);scores={}
    for year,expected in ((2025,original_2025),(2026,original_2026)):
        pack=learning.load_pack(p,year,guard)
        original=learning.score(model,pack,stats)
        need(original==expected,"EXACT_ORIGINAL_FROZEN_SCORE_REPLAY")
        corrected=learning.score(calibrated_model,pack,stats)
        matched(original,corrected)
        need(read(freeze)==held,"CALIBRATION_UNCHANGED")
        scored=host.publish(ROOT/f"SCORE_{year}.json",{"freeze":freeze,"original":original,"calibrated":corrected,
            "matched_all_six_path_coordinates":True,"test_data_used":False})
        scores[str(year)]=scored;members.append(scored)
        print("SCORE",year,{k:round(corrected[k],7) for k in learning.METRICS},flush=True)
        del pack
    need(all(torch.equal(v,before[k]) for k,v in model.state_dict().items()),"NO_MODEL_WEIGHT_UPDATE")
    guard["active_inputs"]=[]
    return {"calibration":freeze,"scores":scores,"members":members,"model_optimizer_updates":steps,"full_model_optimizer_updates":0,
            "scalar_fits":2,"prefix_optimizer_steps":steps,"prefix_fit_calls":int(CHRONOLOGICAL),
            "model_weights_unchanged":True,"test_data_used":False}


def bundle(label,binding,refs):
    return archive.write_local_archive(NAME,KEY,label,binding,{host.typed(v):v for v in refs},
        context.archive_paths(label,name=NAME))


def main():
    parser=argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("phase",choices=("plan","preflight","run","final","inspect-pre","dispatch","inspect-post"))
    parser.add_argument("--chronological",action="store_true")
    parser.add_argument("--recover-prefix-purge",action="store_true")
    args=parser.parse_args();phase=args.phase
    if args.recover_prefix_purge:need(args.chronological,"RECOVERY_CHRONOLOGICAL_ONLY")
    if args.chronological:select_chronological(recover=args.recover_prefix_purge)
    if phase!="run":cap=host.capped()
    if phase in ("inspect-pre","dispatch","inspect-post"):
        need(CHRONOLOGICAL and not RECOVERY,"CHRONOLOGICAL_NEW_BOOT_ONLY")
        boot=archive.historical_path_chrono_calibration_boot();q=read(ref(boot.qual_path))
        print(archive.boot_phase(phase,ref(boot.scope_path),q["source_commit"],cap,context=boot));return
    plan_path=ROOT.with_name(NAME+"_PLAN.json")
    if phase=="plan":
        data.frozen._price_fact_dev_payload_guard({"inputs":{},"output_root":str(ROOT),"output_names":[]})
        print(host.publish(plan_path,plan()));return
    binding=ref(plan_path);p=read(binding);guard=data.frozen._price_fact_dev_payload_guard(p)
    if phase!="final":need(p==plan(),"EXACT_PLAN")
    else:host.head_clear(p["source_commit"])
    if phase=="preflight":
        policy(binding,False);need(not ROOT.exists() and guard["physical_payload_opens"]=={},"FRESH_PREFLIGHT")
        pf=host.publish(ROOT.with_name(NAME+"_PREFLIGHT.json"),{"status":"READY","plan":binding,"physical_payload_opens":{},"test_data_used":False})
        refs=[binding,pf,p["qualification"],*read(p["qualification"])["sources"],
              *(p[k] for k in ("parent_terminal","diagnosis_result","diagnosis_final","fit_terminal","fit_plan","fit_result",
                               "fit_final","data_terminal","data_result","data_final","statistics","epoch1_record"))]
        if CHRONOLOGICAL:
            refs.extend((p["prior_calibration_result"],p["prior_calibration_final"],p["diagnosis_terminal"],
                         *archive.boot_archive_refs(p["boot"],context=archive.historical_path_chrono_calibration_boot())))
        if RECOVERY:refs.extend((p["failed_prefix_terminal"],p["failed_prefix_final"]))
        print(bundle("SOURCE",binding,list({v["path"]:v for v in refs}.values())));return
    if phase=="run":
        cap=data.execution_proof();policy_ref,lane=policy(binding,True)
        context.archive_verified(lane["source_archive"],binding,"SOURCE",name=NAME)
        need(read(lane["preflight"])["physical_payload_opens"]=={},"NO_PREFLIGHT_PAYLOAD")
        ROOT.mkdir();claim=host.publish(ROOT/"CLAIM.json",{"plan":binding,"policy":policy_ref,"execution":cap,
             "source_archive":lane["source_archive"],"remaining_invocations":0,"TEST_authorized":False})
        start=time.monotonic()
        try:
            guard["enabled"]=True;result=measure(p,guard);guard["enabled"]=False
            host.head_clear(p["source_commit"])
            need(ref(host.POLICY)==policy_ref and not guard["denied_attempts"] and not FIREWALL["denied_attempts"],"SOURCE_PAYLOAD_BOOKEND")
            result=host.publish(ROOT/"RESULT.json",{**result,"plan":binding,"claim":claim,"payload":guard,"source_unchanged":True})
        except Exception as exc:
            guard["enabled"]=False
            host.publish(ROOT/"TERMINAL.json",{"status":"ABORTED","exit_code":1,"plan":binding,"claim":claim,
                "remaining_invocations":0,"relaunch_allowed":False,"test_data_used":False,"failure":str(exc),"wall_seconds":time.monotonic()-start})
            raise
        print(host.publish(ROOT/"TERMINAL.json",{"status":"COMPLETE","exit_code":0,"plan":binding,"claim":claim,"result":result,
                     "remaining_invocations":0,"relaunch_allowed":False,"source_unchanged":True,"test_data_used":False,"wall_seconds":time.monotonic()-start}));return
    t_ref=ref(ROOT/"TERMINAL.json");t=read(t_ref)
    need(t["plan"]==binding and t["remaining_invocations"]==0 and t["test_data_used"] is False,"CLOSED_TERMINAL")
    refs=[binding,t_ref,t["claim"],ref(ROOT.with_name(NAME+"_RUN.log"))]
    if t["exit_code"]==0:refs.extend((t["result"],*read(t["result"])["members"]))
    print(bundle("FINAL",binding,refs))


if __name__=="__main__":
    main()

"""Paired CPU truth tests for additional VAL reporting; old selector/forward/state remain exact."""
import ast,copy,hashlib,importlib.util,math,re
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pytest
from gx1.audit import native_future_state_m5_side_mean_campaign_engine_v1 as r
from gx1.contracts import market_state_ta_integrated_objective_v1 as objective

_resource_spec=importlib.util.spec_from_file_location('gx1_campaign_cpu_fixture',Path(__file__).with_name('test_native_m5_side_mean_campaign_engine_v1.py'))
_resource=importlib.util.module_from_spec(_resource_spec);_resource_spec.loader.exec_module(_resource)
cpu_rng=_resource.cpu_rng


def original_source():
    text=Path(r.__file__).read_text()
    pattern=r'(?ms)^[ \t]*# BEGIN GX1 CONDITIONAL SIDE VAL METRICS 20261130\n.*?^[ \t]*# END GX1 CONDITIONAL SIDE VAL METRICS 20261130\n'
    projected,count=re.subn(pattern,'',text)
    assert count==3 and hashlib.sha256(projected.encode()).hexdigest()=='4830089d457c1d3839878bafa2f9b9bd679949eabe54fc3b0a9d5a091330ac8c'
    return projected


def original_evaluator():
    node=next(n for n in ast.parse(original_source()).body if isinstance(n,ast.FunctionDef)and n.name=='evaluate_validation')
    scope=dict(vars(r));exec(compile(ast.Module(body=[node],type_ignores=[]),'<qualified-original-evaluator>','exec'),scope)
    return scope['evaluate_validation']


@pytest.fixture
def paired(cpu_rng,monkeypatch):
    t=cpu_rng;h=_resource.TinyCampaign(t)
    class Model(t.nn.Module):
        def __init__(self):
            super().__init__();self.backbone=t.nn.Sequential(t.nn.Linear(1,1,bias=False),t.nn.Dropout(.2))
            self.readout=t.nn.Linear(1,10,bias=False);self.register_buffer('identity',t.tensor([7.]))
            with t.no_grad():
                self.backbone[0].weight.fill_(1)
                self.readout.weight.copy_(t.tensor([1.,-1.,1.,-1.,1.,-1.,1.,-1.,1.,-1.]).view(10,1))
        def forward(self,x):
            output=self.readout(self.backbone(x))
            return {'side_logits':output[:,:5],'activity_logits':output[:,5:]}
    h.model=Model();h.optimizer=t.optim.AdamW(h.model.parameters(),lr=.01)
    x=t.tensor([[-2.],[-1.],[0.],[1.],[2.],[0.]])
    side=np.zeros((6,5),np.bool_);side[:,0]=[False,True,False,True,False,False];side[:3,1]=True;side[2,4]=True
    sk=np.zeros((6,5),np.bool_);sk[:5,0]=True;sk[:3,1]=True;sk[[0,4],3]=True;sk[[2,5],4]=True
    activity=np.zeros((6,5),np.bool_);activity[:5,0]=True;activity[:3,1]=True;activity[[0,4],3]=True;activity[[2,5],4]=True
    ak=np.zeros((6,5),np.bool_);ak[:,0]=True;ak[:,1]=True;ak[[0,2,3,4],3]=True;ak[[0,2,4,5],4]=True
    assert not np.any(sk&~(ak&activity))
    full_truth={'side_up':side,'activity':activity};masks={'side':sk,'activity':ak}
    assert all(value.dtype==np.bool_ for value in list(full_truth.values())+list(masks.values()))
    context={'source_rows':np.arange(6),'fold_upper_ns':1782864000000000000,'target_contract':{}}
    def packet(ctx,take):return {'features':{'x':x[take]},'truth':{k:v[take]for k,v in full_truth.items()},'test_masks':{k:v[take]for k,v in masks.items()}}
    owner=SimpleNamespace(packet=packet);published={};calls=[];active_counts=None
    # The test packets are paired binary truth; reuse the production evaluator's mask interface.
    def validate_truth(truth,**kwargs):
        # Actual batches are fixed [0,1,2] then [3,4,5]; use their paired mask slice.
        return current_masks[0]
    current_masks=[None]
    def packet_with_masks(ctx,take):
        value=packet(ctx,take);current_masks[0]=value.pop('test_masks');return value
    owner.packet=packet_with_masks
    monkeypatch.setattr(objective,'_native_future_state_truth',validate_truth)
    monkeypatch.setattr(r.core,'all_score_batches',lambda rows,batch:[rows[:3],rows[3:]])
    def forward(model,features):
        calls.append(features['x'].detach().clone());active_counts['model_forwards']+=1
        return model(features['x']),None,None
    monkeypatch.setattr(r.core,'future_cuda_forward',forward)
    def publish(root,name,value):published[name]=copy.deepcopy(value);return {'path':'/synthetic/'+name,'sha256':hashlib.sha256(name.encode()).hexdigest()}
    monkeypatch.setattr(r.o,'development_publish',publish)
    before=r.train.checkpoint_proof(h.make(0));outside=r.qualified.outside_state(h.model)
    def run(which='candidate'):
        nonlocal active_counts
        active_counts={'model_forwards':0,'scoring_forwards':0,'development_VAL_forward_rows':0};calls.clear()
        fn=r.evaluate_validation if which=='candidate'else original_evaluator()
        result=fn(h.model,context,owner,make_checkpoint=h.make,cursor=0,counts=active_counts,root=Path('/synthetic'),label=which,qualification_rows=6)
        assert r.train.checkpoint_proof(h.make(0))==before
        r.qualified.require_outside(outside,r.qualified.outside_state(h.model))
        assert active_counts=={'model_forwards':2,'scoring_forwards':2,'development_VAL_forward_rows':6}
        assert len(calls)==2 and t.equal(t.cat(calls),x)
        return result,published[which+'_VAL.json']
    return SimpleNamespace(run=run,masks=masks,truth=full_truth,h=h)


def test_certified_M5_accuracy_confusion_and_fixed_references(paired):
    _,report=paired.run();m=report['conditional_side_metrics']['per_TF']['M5']
    assert {k:m[k]for k in('TP','TN','FP','FN','known_count','correct_count')}=={'TP':1,'TN':1,'FP':2,'FN':1,'known_count':5,'correct_count':2}
    assert m['accuracy']==2/5 and m['true_UP']==2 and m['true_DOWN']==3
    assert m['predicted_UP']==3 and m['predicted_DOWN']==2
    assert m['always_UP_accuracy']==2/5 and m['always_DOWN_accuracy']==3/5 and m['majority_class_fraction']==3/5
    assert m['mean_probability_UP']==pytest.approx(.5,abs=1e-7)
    probabilities=[1/(1+math.exp(-v))for v in(-2,-1,0,1,2)]
    expected=sum((p-y)**2 for p,y in zip(probabilities,[0,1,0,1,0]))
    # Declared probabilities are F32 sigmoid values, not ideal FP64 sigmoid.
    # In this fixed fixture allow one F32 epsilon probability error per row;
    # |(p+e-y)^2-(p-y)^2| <= 2*|e|+e^2 for p,y in[0,1].
    eps=np.finfo(np.float32).eps;rounding_bound=len(probabilities)*(2*eps+eps**2)
    assert m['Brier_sum']==pytest.approx(expected,rel=0,abs=rounding_bound)
    assert m['Brier_mean']==pytest.approx(expected/5,rel=0,abs=rounding_bound/5)


def test_all_five_TF_one_class_zero_support_and_zero_logit_ties(paired):
    _,report=paired.run();m=report['conditional_side_metrics']['per_TF']
    assert list(m)==list(objective.TIMEFRAMES)
    assert m['M15']['accuracy']==1 and m['M15']['true_UP']==3 and m['M15']['always_UP_accuracy']==1
    assert m['H4']['true_DOWN']==2 and m['H4']['always_DOWN_accuracy']==1 and m['H4']['accuracy']==.5
    assert m['D1']['predicted_UP']==2 and m['D1']['TP']==1 and m['D1']['FP']==1
    assert m['H1']['known_count']==0 and m['H1']['accuracy']is None and m['H1']['Brier_mean']is None
    assert m['H1']['mean_probability_UP']is None and m['D1']['mean_probability_UP']==.5
    assert all(m['H1'][k]==0 for k in('TP','TN','FP','FN','correct_count','true_UP','true_DOWN','predicted_UP','predicted_DOWN'))


def test_activity_uses_own_known_mask_and_real_ACTIVE_FLAT_labels(paired):
    _,report=paired.run();m=report['activity_metrics']['per_TF']
    assert {k:m['M5'][k]for k in('TP','TN','FP','FN','known_count')}=={'TP':3,'TN':0,'FP':1,'FN':2,'known_count':6}
    assert m['M5']['accuracy']==.5 and m['M5']['true_ACTIVE']==5 and m['M5']['true_FLAT']==1
    assert m['M5']['always_ACTIVE_accuracy']==5/6 and m['M5']['always_FLAT_accuracy']==1/6
    assert m['M5']['mean_probability_ACTIVE']==pytest.approx(.5,abs=1e-7)
    assert m['M15']['known_count']==6 and m['M15']['TP']==1 and m['M15']['FP']==3 and m['M15']['FN']==2
    assert m['H4']['accuracy']==.25 and m['D1']['accuracy']==.75
    assert m['H1']['known_count']==0 and m['H1']['accuracy']is None
    assert report['conditional_side_metrics']['per_TF']['M5']['known_count']==5


def test_original_BCE_report_forward_membership_and_full10_are_exact(paired):
    old,oldreport=paired.run('original');new,newreport=paired.run()
    assert new['metric']==old['metric']
    stripped={k:v for k,v in newreport.items()if k not in('conditional_side_metrics','activity_metrics')}
    assert stripped==oldreport
    assert oldreport['certified_M5_side_count']==5 and oldreport['batches']==2
    assert newreport['checkpoint_full10_unchanged']is True
    assert all(v['prediction_rule'].endswith('no fitted threshold')for k,v in newreport.items()if k.endswith('_metrics'))


def test_missing_all_M5_side_support_preserves_original_refusal(paired):
    paired.masks['side'][:,0]=False
    for which in('original','candidate'):
        with pytest.raises(ValueError,match='ZERO_M5_SIDE_SUPPORT'):paired.run(which)


def test_metrics_are_only_three_insertions_and_no_new_forward_or_training_calls():
    original=ast.parse(original_source());current=ast.parse(Path(r.__file__).read_text())
    before={n.name:ast.dump(n,include_attributes=False)for n in original.body if isinstance(n,ast.FunctionDef)}
    after={n.name:ast.dump(n,include_attributes=False)for n in current.body if isinstance(n,ast.FunctionDef)}
    assert [n for n in before if before[n]!=after[n]]==['evaluate_validation']
    def forwards(tree):return sum(isinstance(n,ast.Call)and isinstance(n.func,ast.Attribute)and n.func.attr=='future_cuda_forward'for n in ast.walk(tree))
    assert forwards(original)==forwards(current)

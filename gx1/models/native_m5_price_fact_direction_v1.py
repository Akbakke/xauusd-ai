"""Fresh additive7250 factory on the unchanged native6386 representation.

No IO, payload, old-weight initializer, optimizer or execution authority.
"""
from __future__ import annotations
import copy
import hashlib
import json
import torch
from torch import nn
from gx1.models import native_m5_low_adverse_mean_v1 as base
from gx1.contracts import native_m5_price_fact_targets_v1 as targets
from gx1.contracts import native_m5_price_fact_objective_v1 as objective

MODEL_FUNCTION='native_m5_price_fact_full_day'
SCHEMA='gx1_native_m5_price_fact_full_day_v1'
PRICE_FACT_OUTPUT_KEYS=objective.PRICE_FACT_OUTPUT_KEYS
WIDTH=len(targets.PRICE_FACT_HORIZONS)


def need(ok,reason):
    if not bool(ok):raise ValueError('PRICE_FACT_MODEL_'+reason)


def _seal(value):
    return {**value,'contract_sha256':hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()}


def price_fact_contract(*,input_normalization,input_binding,architecture,task_contract,target_certificate,
        fit_statistics,direction_path_task_contract,direction_path_fit_statistics,
        price_fact_task_contract,price_fact_fit_statistics):
    old=base.direction_path_contract(input_normalization=input_normalization,input_binding=input_binding,
        architecture=architecture,task_contract=task_contract,target_certificate=target_certificate,
        fit_statistics=fit_statistics,direction_path_task_contract=direction_path_task_contract,
        direction_path_fit_statistics=direction_path_fit_statistics)
    task=targets.require_price_fact_task(price_fact_task_contract)
    stats=targets.require_price_fact_statistics(price_fact_fit_statistics,price_fact_task_contract=task,
        base_full_day_fit_statistics=old['direction_path_fit_statistics'])
    need(old['model_function']=='native_m5_direction_full_day'and old['raw_scalar_outputs']==6386
         and task['base_model_contract_sha256']==old['contract_sha256'],'EXACT_BASE_FULL_DAY')
    need(stats['data_ready']is True and stats['per_lead_status']==['READY']*WIDTH,'READY_ALL_PRICE_LEADS')
    obj=objective.price_fact_objective_contract(base_full_day_model_contract=old,
        price_fact_task_contract=task,price_fact_fit_statistics=stats)
    return _seal({'schema_version':SCHEMA,'model_function':MODEL_FUNCTION,
        'base_full_day_model_contract':old,'price_fact_task_contract':task,'price_fact_fit_statistics':stats,
        'price_fact_objective_contract':obj,'objective_contract_sha256':obj['contract_sha256'],
        'input_binding':copy.deepcopy(old['input_binding']),'input_normalization_sha256':old['input_normalization_sha256'],
        'architecture':copy.deepcopy(old['architecture']),'backbone_geometry':copy.deepcopy(old['backbone_geometry']),
        'd_model':old['d_model'],'timeframes':copy.deepcopy(old['timeframes']),
        'FIT_rows':old['FIT_rows'],'fit_cutoff_ns':old['fit_cutoff_ns'],
        'FIT_issue_ns_sha256':old['FIT_issue_ns_sha256'],'FIT_source_rows_sha256':old['FIT_source_rows_sha256'],
        'raw_scalar_outputs':6386+3*WIDTH,'price_fact_output_keys':list(PRICE_FACT_OUTPUT_KEYS),
        'horizon_minutes':list(targets.PRICE_FACT_HORIZONS),'price_fact_class_order':['DOWN','NEUTRAL','UP'],
        'base_full_day_global_TRAIN_M':stats['base_full_day_global_TRAIN_M'],'global_TRAIN_M':stats['global_TRAIN_M'],
        'readout':'unchanged6386_and_three_linear288_heads_from_same_globally_fused_native_M5_hidden_once',
        'mean_readout':'direct_signed_bps_no_RMS_decoder_or_positivity_transform',
        'factory_mean_bps_float32':copy.deepcopy(stats['factory_mean_bps_float32']),
        'factory_mean_bias_float32':copy.deepcopy(stats['factory_mean_bias_float32']),
        'factory_logits_float32':copy.deepcopy(stats['factory_logits_float32']),
        'F64_TRAIN_mean_is_actual_F32_factory':False,'F64_RMS_is_loss_only':True,
        'base6386_factory_preserved':True,'old_weights_may_initialize':False,
        'future_masks_as_forward_inputs':False,'global_joint_path_law_claimed':False,
        'net_zero_is_market_FLAT':False,'Entry_Exit_trade_authority':False,'training_admitted':False})


class NativeM5PriceFactDirectionModel(base.NativeM5DirectionPathModel):
    """Keep old identity/restore guards; bind the new function independently."""
    def __init__(self,backbone,*,input_normalization,input_binding,architecture,task_contract,
            target_certificate,fit_statistics,direction_path_task_contract,direction_path_fit_statistics,
            price_fact_task_contract,price_fact_fit_statistics):
        args=dict(input_normalization=input_normalization,input_binding=input_binding,architecture=architecture,
            task_contract=task_contract,target_certificate=target_certificate,fit_statistics=fit_statistics,
            direction_path_task_contract=direction_path_task_contract,direction_path_fit_statistics=direction_path_fit_statistics)
        spec=price_fact_contract(**args,price_fact_task_contract=price_fact_task_contract,
            price_fact_fit_statistics=price_fact_fit_statistics)
        super().__init__(backbone,**args)
        self._price_fact_spec=spec
        device=backbone.entry_q_joint_in.weight.device
        self.readout.price_fact_heads=nn.ModuleDict({key:nn.Linear(spec['d_model'],WIDTH,
            dtype=torch.float32,device=device)for key in PRICE_FACT_OUTPUT_KEYS})
        stats=spec['price_fact_fit_statistics']
        with torch.no_grad():
            for key,head in self.readout.price_fact_heads.items():
                head.weight.zero_()
                bias=stats['factory_mean_bias_float32']if key==PRICE_FACT_OUTPUT_KEYS[0]else stats['factory_logits_float32'][key]
                head.bias.copy_(torch.tensor(bias,dtype=torch.float32,device=device))
        buffers=(('price_fact_model_sha256',list(bytes.fromhex(spec['contract_sha256'])),torch.uint8),
            ('price_fact_fit_mean_bps',stats['mean_bps_float64'],torch.float64),
            ('price_fact_fit_rms_bps',stats['RMS_bps_float64'],torch.float64),
            ('price_fact_factory_mean_bps',stats['factory_mean_bps_float32'],torch.float32),
            ('price_fact_factory_logits',[stats['factory_logits_float32'][key]for key in PRICE_FACT_OUTPUT_KEYS[1:]],torch.float32),
            ('price_fact_TRAIN_known_counts',stats['known_counts'],torch.int64),
            ('price_fact_global_TRAIN_M',[stats['global_TRAIN_M']],torch.int64),
            ('price_fact_horizon_minutes',list(targets.PRICE_FACT_HORIZONS),torch.int64))
        for name,value,dtype in buffers:self.register_buffer(name,torch.tensor(value,dtype=dtype,device=device))
        self._require_price_fact_binding()
        with torch.no_grad():
            for j,key in enumerate(PRICE_FACT_OUTPUT_KEYS):
                head=self.readout.price_fact_heads[key]
                wanted=self.price_fact_factory_mean_bps if j==0 else self.price_fact_factory_logits[j-1]
                need(head.weight.count_nonzero().item()==0 and torch.equal(head.bias,wanted),'EXACT_F32_FACTORY')

    @property
    def research_objective(self):
        return copy.deepcopy(self._price_fact_spec)

    def _require_price_fact_binding(self):
        super()._require_binding()
        spec=self._price_fact_spec
        need(type(spec)is dict and spec['contract_sha256']==_seal({k:v for k,v in spec.items()if k!='contract_sha256'})['contract_sha256']
             and spec['schema_version']==SCHEMA and spec['model_function']==MODEL_FUNCTION
             and spec['raw_scalar_outputs']==7250 and spec['base_full_day_model_contract']==self._spec,'SEALED_7250_BASE_BINDING')
        task=targets.require_price_fact_task(spec['price_fact_task_contract'])
        stats=targets.require_price_fact_statistics(spec['price_fact_fit_statistics'],price_fact_task_contract=task,
            base_full_day_fit_statistics=self._spec['direction_path_fit_statistics'])
        need(stats['data_ready']is True and stats['per_lead_status']==['READY']*WIDTH,'READY_PRICE_STATISTICS')
        device=self.backbone.entry_q_joint_in.weight.device
        expected=(('price_fact_model_sha256',list(bytes.fromhex(spec['contract_sha256'])),torch.uint8),
            ('price_fact_fit_mean_bps',stats['mean_bps_float64'],torch.float64),('price_fact_fit_rms_bps',stats['RMS_bps_float64'],torch.float64),
            ('price_fact_factory_mean_bps',stats['factory_mean_bps_float32'],torch.float32),
            ('price_fact_factory_logits',[stats['factory_logits_float32'][key]for key in PRICE_FACT_OUTPUT_KEYS[1:]],torch.float32),
            ('price_fact_TRAIN_known_counts',stats['known_counts'],torch.int64),('price_fact_global_TRAIN_M',[stats['global_TRAIN_M']],torch.int64),
            ('price_fact_horizon_minutes',list(targets.PRICE_FACT_HORIZONS),torch.int64))
        for name,value,dtype in expected:
            actual=getattr(self,name)
            need(actual.dtype==dtype and actual.device==device and torch.equal(actual,torch.tensor(value,dtype=dtype,device=device)),'IMMUTABLE_BUFFER:'+name)
        heads=self.readout.price_fact_heads
        need(type(heads)is nn.ModuleDict and tuple(heads)==PRICE_FACT_OUTPUT_KEYS,'EXACT_PRICE_HEAD_KEYS')
        for head in heads.values():
            need(type(head)is nn.Linear and head.in_features==spec['d_model']and head.out_features==WIDTH
                 and all(p.requires_grad and p.dtype==torch.float32 and p.device==device and bool(torch.isfinite(p).all())for p in head.parameters()),'PRICE_HEAD_AXES')

    def trainable_named_parameters(self):
        self._require_price_fact_binding()
        return tuple((name,p)for name,p in self.named_parameters()if p.requires_grad)

    def load_state_dict(self,state_dict,strict=True,assign=False):
        self._require_price_fact_binding()
        need(strict is True and assign is False,'STRICT_RESTORE_ONLY')
        result=super().load_state_dict(state_dict,strict=True,assign=False)
        self._require_price_fact_binding()
        return result

    def forward(self,**features):
        self._require_price_fact_binding()
        need(set(features)==base.reference.native._native_bar_feature_keys(self._spec['input_binding'])
             and all(isinstance(value,torch.Tensor)for value in features.values()),'EXACT_GENUINE_FEATURE_KEYS')
        body=self.backbone(**features,research_representation_only=True,research_timeframe_representations=True)
        hidden=body['entry_q_timeframe_hidden'];n=features['seq_x'].shape[0]
        need(isinstance(hidden,torch.Tensor)and hidden.dtype==torch.float32
             and hidden.shape==(n,5,self._spec['d_model'])and bool(torch.isfinite(hidden).all()),'SAME_NATIVE_HIDDEN')
        # Identical base6386 readout calls on the same hidden, without a second body.
        result=self.readout(hidden,self.joint_factory_prescales)
        for key,group in self.readout.direction_path_state_heads.items():
            result[key]=torch.stack([group[tf](hidden[:,j])for j,tf in enumerate(base.TIMEFRAMES)],dim=1)
        result[base.DIRECTION_PATH_HAZARD_KEY]=torch.stack([
            self.readout.direction_path_hazard_heads[tf](hidden[:,j])for j,tf in enumerate(base.TIMEFRAMES)],dim=1)
        for key,head in self.readout.direction_path_increment_heads.items():result[key]=head(hidden[:,0])
        for key in base.DIRECTION_PATH_OUTPUT_KEYS:
            width=base._DIRECTION_PATH_OUTPUT_WIDTHS[key]
            shape=(n,width)if key in base.DIRECTION_PATH_INCREMENT_KEYS else(n,5,width)
            need(result[key].dtype==torch.float32 and result[key].device==hidden.device and result[key].shape==shape
                 and bool(torch.isfinite(result[key]).all()),'UNCHANGED_BASE_FINITE_OUTPUT:'+key)
        for key,head in self.readout.price_fact_heads.items():result[key]=head(hidden[:,0])
        objective._outputs({key:result[key]for key in PRICE_FACT_OUTPUT_KEYS})
        need(set(result)==objective.ALL_OUTPUT_KEYS,'EXACT_7250_OUTPUTS')
        return result


def build_price_fact_model(*,input_normalization,input_binding,architecture,task_contract,target_certificate,
        fit_statistics,direction_path_task_contract,direction_path_fit_statistics,
        price_fact_task_contract,price_fact_fit_statistics,device):
    args=dict(input_normalization=input_normalization,input_binding=input_binding,architecture=architecture,
        task_contract=task_contract,target_certificate=target_certificate,fit_statistics=fit_statistics,
        direction_path_task_contract=direction_path_task_contract,direction_path_fit_statistics=direction_path_fit_statistics,
        price_fact_task_contract=price_fact_task_contract,price_fact_fit_statistics=price_fact_fit_statistics)
    price_fact_contract(**args)
    backbone=base.reference.native.build_native_bar_direction_model(input_normalization=input_normalization,
        input_binding=input_binding,architecture=architecture,device=device,return_backbone_only=True)
    return NativeM5PriceFactDirectionModel(backbone,**args).to(device)

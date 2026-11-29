# Synthetic campaign lineage refusals; no payloads, models or launch actions.
import copy
from pathlib import Path

import pytest
from gx1.audit import native_future_state_m5_side_mean_campaign_v1 as authority

FACTORY = 'NATIVE_V3_M5_TECHNICAL_ONLY_CAMPAIGN_EPOCH_20261129_999'


def typed(path, letter='a'):
    return {'path': path, 'sha256': letter * 64}


@pytest.fixture
def lineage(monkeypatch):
    stage = 'campaign_stage'
    original = authority.read
    monkeypatch.setattr(authority, 'read', lambda binding:
        {'stage': stage} if binding == authority.DESIGN else original(binding))
    origin = typed('/home/andre2/src/GX1_CURRENT/configs/research/ORIGIN.json')
    segment = typed('/home/andre2/src/GX1_CURRENT/configs/research/LATEST_SEGMENT.json', 'b')
    latest = typed('/home/andre2/GX1_RUNS/LATEST_SEGMENT/EPOCH001_COMPLETE_CAMPAIGN.json', 'c')
    registry = {'campaign_id': authority.CAMPAIGN, 'origin_plan': origin, 'latest_segment': segment,
        'latest_checkpoint': latest, 'completed_epochs': 1, 'global_optimizer_updates': 3694,
        'last_sequence': 1, 'phase': 'EPOCH_COMPLETE'}
    policy = {stage: {'campaign_registry': registry}}
    return policy, registry, origin, latest


def test_registry_absent_means_no_factory_record(lineage):
    policy, _, _, _ = lineage
    policy['campaign_stage'].pop('campaign_registry')
    assert authority.campaign_registry(policy) is None
    authority.require_unique_factory(policy, FACTORY)


def test_good_latest_checkpoint_and_original_origin_are_accepted(lineage):
    policy, registry, origin, latest = lineage
    assert authority.campaign_registry(policy) == registry
    authority.require_registry_parent(policy, copy.deepcopy(latest), copy.deepcopy(origin))


@pytest.mark.parametrize('field,value', [
    ('origin_plan', {'path': 'relative.json', 'sha256': 'a' * 64}),
    ('origin_plan', {'path': '/origin.json', 'sha256': True}),
    ('latest_segment', {'path': True, 'sha256': 'b' * 64}),
    ('latest_checkpoint', {'path': '/latest.json', 'sha256': 'C' * 64}),
    ('latest_checkpoint', {'path': '/latest.json', 'sha256': 'short'}),
    ('latest_checkpoint', {'path': '/latest.json', 'sha256': 'c' * 64, 'extra': True}),
    ('completed_epochs', True), ('completed_epochs', -1), ('completed_epochs', 31),
    ('global_optimizer_updates', True), ('global_optimizer_updates', -1), ('global_optimizer_updates', 110821),
    ('last_sequence', True), ('last_sequence', 0), ('last_sequence', 1000),
    ('phase', True), ('phase', 'UNKNOWN'),
])
def test_registry_rejects_malformed_refs_boolean_counts_and_out_of_budget_values(lineage, field, value):
    policy, registry, _, _ = lineage
    registry[field] = value
    with pytest.raises((ValueError, RuntimeError)):
        authority.campaign_registry(policy)


@pytest.mark.parametrize('value', [False, [], {}, 'claimed'])
def test_present_malformed_registry_is_not_treated_as_absent(lineage, value):
    policy, _, _, _ = lineage
    policy['campaign_stage']['campaign_registry'] = value
    with pytest.raises((ValueError, RuntimeError)):
        authority.campaign_registry(policy)


@pytest.mark.parametrize('change', ['older_checkpoint', 'BEST_checkpoint', 'resealed_latest', 'wrong_origin_path', 'resealed_origin'])
def test_stale_best_checkpoint_or_resealed_origin_cannot_continue(lineage, change):
    policy, _, origin, latest = lineage
    parent, producer = copy.deepcopy(latest), copy.deepcopy(origin)
    if change == 'older_checkpoint': parent['path'] = '/home/andre2/GX1_RUNS/OLDER/EPOCH000_COMPLETE_CAMPAIGN.json'
    elif change == 'BEST_checkpoint': parent['path'] = '/home/andre2/GX1_RUNS/OLDER/BEST_CAMPAIGN.json'
    elif change == 'resealed_latest': parent['sha256'] = 'd' * 64
    elif change == 'wrong_origin_path': producer['path'] = '/home/andre2/src/GX1_CURRENT/configs/research/OTHER_ORIGIN.json'
    elif change == 'resealed_origin': producer['sha256'] = 'e' * 64
    with pytest.raises((ValueError, RuntimeError)):
        authority.require_registry_parent(policy, parent, producer)


@pytest.mark.parametrize('phase', ['EARLY_STOP', 'MAX_EPOCHS'])
def test_terminal_campaign_cannot_resume_even_from_earlier_nonterminal_checkpoint(lineage, phase):
    policy, registry, origin, latest = lineage
    registry['phase'] = phase
    with pytest.raises((ValueError, RuntimeError)):
        authority.require_registry_parent(policy, latest, origin)
    older = typed('/home/andre2/GX1_RUNS/OLDER/BEST_CAMPAIGN.json', 'd')
    with pytest.raises((ValueError, RuntimeError)):
        authority.require_registry_parent(policy, older, origin)


@pytest.mark.parametrize('claimed', [False, True])
def test_existing_campaign_registry_blocks_another_factory_start(lineage, claimed):
    policy, _, _, _ = lineage
    with pytest.raises((ValueError, RuntimeError)):
        authority.require_unique_factory(policy, FACTORY, claimed=claimed)


@pytest.mark.parametrize('parent,origin', [
    ({'path': '/latest.json', 'sha256': True}, typed('/origin.json')),
    (typed('/latest.json'), {'path': 'relative.json', 'sha256': 'a' * 64}),
    (False, typed('/origin.json')), (typed('/latest.json'), True),
])
def test_malformed_parent_or_origin_refs_are_rejected(lineage, parent, origin):
    policy, _, _, _ = lineage
    with pytest.raises((ValueError, RuntimeError)):
        authority.require_registry_parent(policy, parent, origin)


@pytest.fixture
def factory_claim(monkeypatch):
    stage = 'campaign_stage'
    current = {'pid': 1234, 'start_ticks': 55, 'boot_id': 'synthetic-current-boot'}
    monkeypatch.setattr(authority.core, 'future_cpu_process_identity', lambda: current)
    def setup(producer_name=FACTORY):
        plan_ref = typed('/home/andre2/src/GX1_CURRENT/configs/research/' + producer_name + '.json')
        root = Path('/home/andre2/GX1_RUNS') / producer_name
        claim_ref = typed(str(root / 'CLAIM.json'), 'b')
        producer = {'run_id': producer_name, 'output_root': str(root), 'campaign': {'campaign_id': authority.CAMPAIGN}}
        claim = {'plan': plan_ref, 'process_identity': copy.deepcopy(current)}
        policy = {stage: {}, producer_name.lower(): {'role': 'epoch', 'plan': plan_ref}}
        def read(binding):
            if binding == authority.DESIGN: return {'stage': stage}
            if binding == plan_ref: return producer
            if binding == claim_ref: return claim
            raise AssertionError('Unexpected metadata read: ' + repr(binding))
        original_exists = Path.exists
        monkeypatch.setattr(Path, 'exists', lambda path: True if path == root / 'CLAIM.json' else original_exists(path))
        monkeypatch.setattr(authority, 'read', read)
        monkeypatch.setattr(authority, 'ref', lambda path: claim_ref if Path(path) == root / 'CLAIM.json'
            else (_ for _ in ()).throw(AssertionError('Unexpected file proof: ' + str(path))))
        return policy, claim, plan_ref
    return setup


@pytest.mark.parametrize('claimed', [False, True])
def test_another_actual_factory_claim_blocks_reset_even_without_registry(factory_claim, claimed):
    policy, _, _ = factory_claim('NATIVE_V3_M5_TECHNICAL_ONLY_CAMPAIGN_EPOCH_20261129_001')
    with pytest.raises((ValueError, RuntimeError)):
        authority.require_unique_factory(policy, FACTORY, claimed=claimed)


def test_only_own_live_claim_can_revalidate_during_first_active_factory(factory_claim):
    policy, _, _ = factory_claim()
    authority.require_unique_factory(policy, FACTORY, claimed=True)
    with pytest.raises((ValueError, RuntimeError)):
        authority.require_unique_factory(policy, FACTORY, claimed=False)


@pytest.mark.parametrize('mutation', ['identity', 'plan'])
def test_own_claim_exception_rejects_stale_process_or_resealed_plan(factory_claim, mutation):
    policy, claim, _ = factory_claim()
    if mutation == 'identity': claim['process_identity']['start_ticks'] += 1
    else: claim['plan'] = typed('/home/andre2/src/GX1_CURRENT/configs/research/' + FACTORY + '.json', 'd')
    with pytest.raises((ValueError, RuntimeError)):
        authority.require_unique_factory(policy, FACTORY, claimed=True)


@pytest.fixture
def checkpoint_metadata(monkeypatch):
    from gx1.audit import native_future_state_m5_side_mean_campaign_engine_v1 as engine
    events = []
    root = Path('/home/andre2/GX1_RUNS/NATIVE_V3_M5_TECHNICAL_ONLY_CAMPAIGN_EPOCH_20261129_001')
    envelope_ref = typed(str(root / 'CURSOR000001_CAMPAIGN.json'), 'a')
    generic_ref = typed(str(root / 'CURSOR000001.json'), 'b')
    capsule_ref = typed(str(root / 'CURSOR000001_CAMPAIGN_STATE.json'), 'c')
    checkpoint = typed(str(root / 'CURSOR000001.pt'), 'd')
    origin = typed('/home/andre2/src/GX1_CURRENT/configs/research/ORIGIN.json', 'e')
    initial = typed('/home/andre2/GX1_RUNS/OWN_INITIAL/SCORE.json', 'f')
    base_ref = typed('/home/andre2/src/GX1_CURRENT/configs/research/BASE.json', 'a')
    contract_ref = typed(str(authority.E / 'CAMPAIGN_CONTRACT.json'), 'b')
    trajectory = {'contract_sha256': 'f' * 64}
    capsule = {'contract_sha256': 'e' * 64}
    generic = {'checkpoint': checkpoint, 'proof': {'scores': 'a' * 64}, 'logical_cursor': 1,
        'optimizer_updates': 1, 'original_plan': origin, 'execution_plan': origin, 'producer_lane': 'campaign',
        'trajectory_sha256': trajectory['contract_sha256']}
    envelope = {'schema_version': 'gx1_native_m5_campaign_checkpoint_receipt_v1',
        'generic_receipt': generic_ref, 'campaign_state': capsule_ref, 'checkpoint': checkpoint,
        'campaign_state_sha256': capsule['contract_sha256'], 'phase': 'TRAIN', 'proof': generic['proof'],
        'original_plan': origin, 'execution_plan': origin, 'qualification_only': False,
        'locator': {'run_id': root.name, 'name': 'CURSOR000001.pt', 'cursor': 1}}
    records = {envelope_ref['path']: envelope, generic_ref['path']: generic, capsule_ref['path']: capsule,
        authority.DESIGN['path']: {'parent_MAIN_plan': base_ref}, base_ref['path']: {'initial_score': initial},
        contract_ref['path']: {'trajectory': trajectory}}
    def read(binding):
        path = binding['path']; events.append(('JSON', path))
        if path not in records:
            raise AssertionError('Producer/CLAIM/payload touched before envelope refusal: ' + path)
        return records[path]
    def ref(path):
        path = str(path)
        if path != contract_ref['path']:
            raise AssertionError('File proof before envelope refusal: ' + path)
        events.append(('contract_ref', path)); return contract_ref
    monkeypatch.setattr(authority, 'read', read)
    monkeypatch.setattr(authority, 'ref', ref)
    monkeypatch.setattr(engine, 'read', read)
    monkeypatch.setattr(engine, 'require_capsule', lambda value: {'global_optimizer_updates': 1,
        'phase': 'TRAIN', 'qualification_only': False})
    monkeypatch.setattr(engine.core, 'state_sha', lambda value: 'a' * 64)
    return engine, envelope_ref, envelope, generic, events, initial, trajectory


def test_envelope_validator_refuses_before_claim_producer_or_payload_reads(monkeypatch, checkpoint_metadata):
    engine, binding, _, _, events, initial, trajectory = checkpoint_metadata
    def refuse(value, *, initial_score, trajectory):
        events.append(('envelope_validator', value))
        assert value == binding and initial_score == initial and trajectory == checkpoint_metadata[-1]
        raise ValueError('SYNTHETIC_ENVELOPE_ORIGIN_REFUSAL')
    monkeypatch.setattr(engine, 'require_campaign_checkpoint_envelope', refuse)
    with pytest.raises(ValueError, match='SYNTHETIC_ENVELOPE_ORIGIN_REFUSAL'):
        authority.require_checkpoint(binding, production=True)
    assert events[-1] == ('envelope_validator', binding)
    assert not any('CLAIM.json' in str(event) or '.pt' in str(event) for event in events)


@pytest.mark.parametrize('mutation', ['origin', 'execution', 'cursor'])
def test_resealed_envelope_origin_execution_or_cursor_fails_before_claim_reads(checkpoint_metadata, mutation):
    _, binding, envelope, generic, events, _, _ = checkpoint_metadata
    if mutation == 'origin': envelope['original_plan'] = typed('/home/andre2/src/GX1_CURRENT/configs/research/OTHER_ORIGIN.json', 'e')
    elif mutation == 'execution': generic['execution_plan'] = typed('/home/andre2/src/GX1_CURRENT/configs/research/OTHER_EXECUTION.json', 'f')
    else: generic['logical_cursor'] = 2
    with pytest.raises((ValueError, RuntimeError), match='CAMPAIGN_ENVELOPE'):
        authority.require_checkpoint(binding, production=True)
    assert not any('CLAIM.json' in str(event) or '.pt' in str(event) for event in events)

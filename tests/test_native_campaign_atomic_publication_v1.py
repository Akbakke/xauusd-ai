"""Synthetic metadata-only tests of the campaign operator's immutable publication."""
import hashlib,json,os,stat
from pathlib import Path
import pytest
from gx1.contracts import immutable_event_authority_v1 as authority
from scripts import gx1_native_ta_campaign_ops as ops


def expected_ref(path,raw):
    return {'path':str(path),'sha256':hashlib.sha256(raw).hexdigest()}


def test_unicode_object_keeps_original_canonical_bytes_hash_and_newline(tmp_path):
    path=tmp_path/'event.json';value={'z':'æøå雪😀','a':[1,{'b':True}],'float':1.25}
    raw=(json.dumps(value,indent=2,sort_keys=True,allow_nan=False)+'\n').encode()
    assert ops.put(path,value)==expected_ref(path,raw)
    assert path.read_bytes()==raw and b'\\u00e6'in raw and raw.endswith(b'\n')


def test_authentic_raw_policy_snapshot_preserves_UTF8_and_original_key_order(tmp_path):
    path=tmp_path/'RUN_ADMITTED_POLICY.json'
    value={'training_enabled':False,'description':'fryst ærlig prognose','a':{'z':2,'b':1}}
    raw=(json.dumps(value,indent=2,ensure_ascii=False,allow_nan=False)+'\n').encode()
    assert ops.put(path,raw)==expected_ref(path,raw)
    assert path.read_bytes()==raw


def test_non_JSON_raw_bytes_API_is_preserved(tmp_path):
    path=tmp_path/'opaque.bin';raw=b'\x00\xffnot a JSON document\x00'
    assert ops.put(path,raw)==expected_ref(path,raw)
    assert path.read_bytes()==raw


def test_equal_existing_bytes_are_idempotent_without_publishing(monkeypatch,tmp_path):
    path=tmp_path/'event.json';raw=b'{"valid":true}\n';path.write_bytes(raw);before=path.stat().st_ino
    monkeypatch.setattr(ops.o,'development_publish',lambda *a,**k:pytest.fail('equal event republished'))
    assert ops.put(path,raw)==expected_ref(path,raw)
    assert path.stat().st_ino==before and path.read_bytes()==raw


def test_different_existing_bytes_cannot_be_overwritten(monkeypatch,tmp_path):
    path=tmp_path/'event.json';raw=b'{"original":true}\n';path.write_bytes(raw);before=path.stat().st_ino
    monkeypatch.setattr(ops.o,'development_publish',lambda *a,**k:pytest.fail('existing event overwritten'))
    with pytest.raises(AssertionError):ops.put(path,{'different':True})
    assert path.stat().st_ino==before and path.read_bytes()==raw


@pytest.mark.parametrize('kind',['file_symlink','broken_symlink','parent_symlink'])
def test_symlink_destinations_or_parents_reject_without_touching_target(tmp_path,kind):
    target=tmp_path/'real';target.mkdir();raw=b'{"original":true}\n';original=target/'event.json';original.write_bytes(raw)
    if kind=='file_symlink':
        path=tmp_path/'event.json';path.symlink_to(original)
    elif kind=='broken_symlink':
        path=tmp_path/'event.json';path.symlink_to(target/'absent.json')
    else:
        alias=tmp_path/'alias';alias.symlink_to(target,target_is_directory=True);path=alias/'new.json'
    with pytest.raises(AssertionError,match='NONCANONICAL_IMMUTABLE_PATH'):ops.put(path,raw)
    assert original.read_bytes()==raw and not(target/'new.json').exists()and not(target/'absent.json').exists()


@pytest.mark.parametrize('raw',[b'{',b'{"a":1,"a":2}',b'{"x":{"a":1,"a":2}}',
    b'{"x":NaN}',b'{"x":Infinity}',b'{"x":1e999}',b'\xff'])
def test_strict_JSON_bytes_reject_before_directory_or_publication(monkeypatch,tmp_path,raw):
    path=tmp_path/'not-created'/'event.json'
    monkeypatch.setattr(ops.o,'development_publish',lambda *a,**k:pytest.fail('invalid JSON reached publisher'))
    with pytest.raises((ValueError,UnicodeError)):ops.put(path,raw)
    assert not path.exists()and not path.parent.exists()


@pytest.mark.parametrize('value',[float('nan'),float('inf'),float('-inf')])
def test_nonfinite_objects_still_reject_in_original_serialization(tmp_path,value):
    path=tmp_path/'event.json'
    with pytest.raises(ValueError):ops.put(path,{'value':value})
    assert not path.exists()


def test_existing_invalid_JSON_is_not_accepted_only_because_bytes_equal(tmp_path):
    path=tmp_path/'event.json';raw=b'{"bad":NaN}';path.write_bytes(raw)
    with pytest.raises(ValueError):ops.put(path,raw)
    assert path.read_bytes()==raw


@pytest.mark.parametrize('fault',['write','file_fsync','rename'])
def test_existing_publisher_failure_before_commit_exposes_no_final_or_orphan(monkeypatch,tmp_path,fault):
    path=tmp_path/'event.json'
    def reject(*a,**k):raise OSError('injected prepublication '+fault)
    if fault=='write':monkeypatch.setattr(authority.os,'write',reject)
    elif fault=='file_fsync':monkeypatch.setattr(authority.os,'fsync',reject)
    else:monkeypatch.setattr(authority,'_publish_file_noreplace',reject)
    with pytest.raises(OSError,match='injected prepublication'):ops.put(path,{'complete':True})
    assert not path.exists()and not list(tmp_path.glob('.event.json.staging.*'))


def test_real_existing_publisher_is_used_with_file_fsync_then_noreplace_then_directory_fsync(monkeypatch,tmp_path):
    path=tmp_path/'event.json';value={'完整':'færdig'}
    raw=(json.dumps(value,indent=2,sort_keys=True,allow_nan=False)+'\n').encode();events=[]
    real_publish=ops.o.development_publish;real_commit=authority._publish_file_noreplace;real_fsync=authority.os.fsync
    def publish(root,name,encoded):
        assert root==path.parent and name==path.name and encoded==raw
        events.append('existing_development_publish');return real_publish(root,name,encoded)
    def fsync(fd):
        kind='directory_fsync'if stat.S_ISDIR(os.fstat(fd).st_mode)else'file_fsync'
        if kind=='directory_fsync':assert path.read_bytes()==raw and'no_replace_commit'in events
        events.append(kind);return real_fsync(fd)
    def commit(stage,final):
        assert final==path and stage.parent==path.parent and stage.name.startswith('.event.json.staging.')
        assert stage.read_bytes()==raw and not final.exists()and'file_fsync'in events
        events.append('no_replace_commit');return real_commit(stage,final)
    monkeypatch.setattr(ops.o,'development_publish',publish)
    monkeypatch.setattr(authority.os,'fsync',fsync)
    monkeypatch.setattr(authority,'_publish_file_noreplace',commit)
    assert ops.put(path,value)==expected_ref(path,raw)
    assert events==['existing_development_publish','file_fsync','no_replace_commit','directory_fsync']
    assert not list(tmp_path.glob('.event.json.staging.*'))


def test_concurrent_destination_creation_cannot_be_replaced(monkeypatch,tmp_path):
    path=tmp_path/'event.json';other=b'{"other_writer":true}\n';real_commit=authority._publish_file_noreplace
    def collide(stage,final):
        assert not final.exists();final.write_bytes(other);return real_commit(stage,final)
    monkeypatch.setattr(authority,'_publish_file_noreplace',collide)
    with pytest.raises(authority.ImmutableEventAuthorityError,match='already exists'):ops.put(path,{'new':True})
    assert path.read_bytes()==other and not list(tmp_path.glob('.event.json.staging.*'))


@pytest.mark.parametrize('field',['path','sha256'])
def test_physical_publisher_reference_must_match_precomputed_bytes(monkeypatch,tmp_path,field):
    path=tmp_path/'event.json';real_publish=ops.o.development_publish
    def wrong_reference(*a,**k):
        result=real_publish(*a,**k);result[field]='/tmp/unrelated'if field=='path'else'0'*64;return result
    monkeypatch.setattr(ops.o,'development_publish',wrong_reference)
    with pytest.raises(AssertionError,match='IMMUTABLE_PHYSICAL_REFERENCE'):ops.put(path,{'complete':True})
    assert json.loads(path.read_bytes())=={'complete':True}

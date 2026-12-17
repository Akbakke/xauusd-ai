"""Exact 160 W keeper staging and 200 W restoration for the year-boundary witness."""

import base64
import csv
import hashlib
import json
from pathlib import Path
import subprocess

from gx1.audit import native_m5_price_fact_whole_h1_mechanics_run_v1 as owner

boot, host = owner.boot, owner.host
BASELINE_SHA = '8afe4b3538ad3f54f2c974226a622d08228da834a9bbf5e482df31b579e2ea75'
STAGED_SHA = '62b53dafcf663aac82b43c3d215a6e2b84622a01339bb6dd1197c315dd5d2667'
KEEPER_SHA = '253b17778916bb9cd2f48748c0fd60a2169d74f0f5f179bae695378181ae2b22'
QUERY_SHA = 'a9d09c7717b3c27b794a2ed9cd10fde57aebba962fa6cbcf3ccdf090faac6262'
GPU_UUID = 'GPU-8c6ac5f1-4254-6cec-9780-44b019cafd29'
PUBLIC_CERT = '/mnt/c/ProgramData/GX1/HostTelemetryBridgeV4/GX1HostTelemetryBridgePublic.pem'
PUBLIC_CERT_SHA = '25c9260c2168db53cf58c5f963f2008d5163d80aa69699c5726e0680ed74eb6e'
BRIDGE_URL = 'http://172.30.224.1:38128/gx1/v1/telemetry/'
POWERSHELL = '/mnt/c/Windows/System32/WindowsPowerShell/v1.0/powershell.exe'
CONFIG = Path('/mnt/c/ProgramData/GX1/GpuPowerLimit/GX1-GpuPowerLimit.config.json')
PROFILE_SCHEMA = 'gx1_whole_h1_year_boundary_160w_profile_v1'
ORIGINAL = '_160W_ORIGINAL_CONFIG.json'
INTENT = '_160W_CONFIG_STAGE_INTENT.json'
STAGED = '_160W_CONFIG_STAGED.json'
DISK_RESTORED = '_160W_DISK_BASELINE_RESTORED.json'
PROFILE = '_160W_PROFILE.json'
BASELINE_RESTORED = '_160W_BASELINE_RESTORED.json'

# Reuse the installed SYSTEM task and its fixed script/JSON paths. The script
# checks the exact existing action before returning evidence or changing the file.
KEEPER_PS = r'''
$ErrorActionPreference='Stop'
$root=Join-Path $env:ProgramData 'GX1\GpuPowerLimit'
if ($root -ine 'C:\ProgramData\GX1\GpuPowerLimit') { throw 'Unexpected keeper directory' }
$runner=Join-Path $root 'GX1-ApplyGpuPowerLimit.ps1'
$config=Join-Path $root 'GX1-GpuPowerLimit.config.json'
$ps=Join-Path $env:WINDIR 'System32\WindowsPowerShell\v1.0\powershell.exe'
$taskName='GX1GpuPowerLimit'
$task=Get-ScheduledTask -TaskName $taskName -TaskPath '\'
$action=@($task.Actions)
$expectArgs='-NoProfile -NonInteractive -ExecutionPolicy Bypass -File "'+$runner+'"'
if ($action.Count -ne 1 -or $action[0].Execute -ine $ps -or $action[0].Arguments -cne $expectArgs `
    -or $task.Principal.UserId -notin @('SYSTEM','NT AUTHORITY\SYSTEM','S-1-5-18') `
    -or $task.Principal.RunLevel -ne 'Highest') { throw 'Unexpected keeper task' }
foreach ($p in @($root,$runner,$config)) {
    if ((Get-Item -LiteralPath $p -Force).Attributes -band [IO.FileAttributes]::ReparsePoint) { throw 'Keeper reparse point' }
}
if (Test-Path -LiteralPath (Join-Path $root 'GX1-GpuIdleGuard.block.json')) { throw 'Keeper fail-closed blocker present' }
$runnerSha=(Get-FileHash -LiteralPath $runner -Algorithm SHA256).Hash.ToLowerInvariant()
if ($runnerSha -cne '__KEEPER_SHA__') { throw 'Unexpected keeper SHA' }
function Read-Keeper {
    $t=Get-ScheduledTask -TaskName $taskName -TaskPath '\'
    $i=Get-ScheduledTaskInfo -TaskName $taskName -TaskPath '\'
    [ordered]@{state=[string]$t.State; last_start_utc=$i.LastRunTime.ToUniversalTime().ToString('o'); source_sha256=$runnerSha;
               disk_sha256=(Get-FileHash -LiteralPath $config -Algorithm SHA256).Hash.ToLowerInvariant()}
}
if ($task.State -ne 'Running') { throw 'Keeper is not running' }
'''.replace('__KEEPER_SHA__', KEEPER_SHA)

REPLACE_PS = r'''
if ((Read-Keeper).disk_sha256 -cne '__BEFORE__') { throw 'Keeper config changed before write' }
$temp=Join-Path $root ('.gx1-power-'+[guid]::NewGuid().ToString('N')+'.tmp')
try {
    $fh=[IO.File]::Open($temp,[IO.FileMode]::CreateNew,[IO.FileAccess]::Write,[IO.FileShare]::None)
    try { $data=[Convert]::FromBase64String('__BYTES__'); $fh.Write($data,0,$data.Length); $fh.Flush($true) }
    finally { $fh.Dispose() }
    if ((Get-FileHash -LiteralPath $temp -Algorithm SHA256).Hash.ToLowerInvariant() -cne '__AFTER__') { throw 'Staged SHA' }
    if ((Read-Keeper).disk_sha256 -cne '__BEFORE__') { throw 'Keeper config changed during write' }
    [IO.File]::Replace($temp,$config,[System.Management.Automation.Language.NullString]::Value)
} finally {
    if (Test-Path -LiteralPath $temp) { Remove-Item -LiteralPath $temp -Force }
}
'''

RESTART_PS = r'''
if ((Read-Keeper).disk_sha256 -cne '__BASELINE_SHA__') { throw 'Disk baseline is not restored' }
Stop-ScheduledTask -TaskName $taskName -TaskPath '\'
for ($i=0; $i -lt 20 -and (Read-Keeper).state -eq 'Running'; $i++) { Start-Sleep -Milliseconds 250 }
if ((Read-Keeper).state -eq 'Running') { throw 'Keeper did not stop' }
Start-ScheduledTask -TaskName $taskName -TaskPath '\'
for ($i=0; $i -lt 40 -and (Read-Keeper).state -ne 'Running'; $i++) { Start-Sleep -Milliseconds 250 }
if ((Read-Keeper).state -ne 'Running') { throw 'Keeper did not restart' }
'''.replace('__BASELINE_SHA__', BASELINE_SHA)


def _need(ok, detail):
    if not ok:
        raise ValueError('WHOLE_H1_YEAR_BOUNDARY_HOST_POWER_' + detail)


def _stage(stage):
    scientific = stage.year_scientific and stage.role == "scientific" and owner.STAGES.get(stage.name) == stage
    _need(stage in (owner.YEAR_WARM, owner.YEAR_COLD) or scientific, 'EXACT_YEAR_ROLE')
    host.capped()
    return stage.context


def _keeper(action=''):
    script = KEEPER_PS + action + '\nRead-Keeper | ConvertTo-Json -Compress\n'
    encoded = base64.b64encode(script.encode('utf-16-le')).decode('ascii')
    call = subprocess.run([POWERSHELL, '-NoProfile', '-NonInteractive', '-EncodedCommand', encoded],
                          stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=30)
    _need(call.returncode == 0, 'WINDOWS_KEEPER_ACTION_FAILED')
    try:
        record = json.loads(call.stdout, object_pairs_hook=host.json_pairs)
    except (TypeError, ValueError):
        raise ValueError('WHOLE_H1_YEAR_BOUNDARY_HOST_POWER_KEEPER_RECORD') from None
    _need(set(record) == {'state', 'last_start_utc', 'source_sha256', 'disk_sha256'}
          and record['state'] == 'Running' and record['source_sha256'] == KEEPER_SHA, 'KEEPER_IDENTITY')
    return record


def _replace_config(before, after, data):
    _need({before, after} == {BASELINE_SHA, STAGED_SHA}
          and hashlib.sha256(data).hexdigest() == after, 'EXACT_CONFIG_TRANSITION')
    action = (REPLACE_PS.replace('__BEFORE__', before).replace('__AFTER__', after)
              .replace('__BYTES__', base64.b64encode(data).decode('ascii')))
    record = _keeper(action)
    _need(record['disk_sha256'] == after, 'CONFIG_REPLACEMENT_READBACK')
    return record


def _baseline_bytes(path):
    _need(path.is_file() and not path.is_symlink() and path.resolve() == path, 'BASELINE_PATH')
    raw = path.read_bytes()
    _need(hashlib.sha256(raw).hexdigest() == BASELINE_SHA and raw.count(b'"power_limit_w":200') == 1,
          'ORIGINAL_200W_BYTES')
    config = json.loads(raw, object_pairs_hook=host.json_pairs)
    _need(config['expected_gpu_uuid'] == GPU_UUID and config['power_limit_w'] == 200
          and config['schema_version'] == 'gx1_gpu_power_and_idle_guard_v2', 'BASELINE_CONFIG_IDENTITY')
    return raw


def _live_power(target):
    helper = host.REPO / 'scripts/gx1_host_telemetry_bridge_query.sh'
    _need(target in (160, 200) and host.file_ref(helper)['sha256'] == QUERY_SHA, 'SIGNED_QUERY_OWNER')
    signed = subprocess.run([str(helper), BRIDGE_URL, PUBLIC_CERT, PUBLIC_CERT_SHA, GPU_UUID, '2', '--host-resources'],
                            stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=7)
    nvml = subprocess.run(['nvidia-smi', '--id=' + GPU_UUID, '--query-gpu=uuid,power.limit',
                           '--format=csv,noheader,nounits'],
                          stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=7)
    _need(signed.returncode == nvml.returncode == 0, 'SIGNED_OR_NVML_UNAVAILABLE')
    signed_rows = list(csv.reader(signed.stdout.strip().splitlines()))
    nvml_rows = list(csv.reader(nvml.stdout.strip().splitlines()))
    _need(len(signed_rows) == len(nvml_rows) == 1 and len(signed_rows[0]) == 14 and len(nvml_rows[0]) == 2,
          'EXACT_POWER_TELEMETRY_FIELDS')
    signed_fields, device = signed_rows[0], nvml_rows[0]
    _need(device[0].strip() == GPU_UUID and float(device[1]) == float(signed_fields[3]) == target
          and signed_fields[-3:] == ['false', 'false', 'false'], 'EXACT_SIGNED_NVML_POWER_AND_IDLE_MAINTENANCE')
    return {'observed_utc': host.stamp(), 'target_power_limit_w': target, 'gpu_uuid': GPU_UUID,
            'signed_host_query': signed.stdout.strip(), 'nvidia_smi': nvml.stdout.strip(),
            'signed_query_source_sha256': QUERY_SHA}


def stage_for_boot(stage, scope_ref, source_commit):
    """Stage only disk 160 W while the qualified idle keeper still runs at live 200 W."""
    context = _stage(stage)
    qualification_ref, qualified = owner.qualification(stage)
    _need(qualified['source_commit'] == source_commit, 'SOURCE_QUALIFICATION')
    boot.scope_record(scope_ref, source_commit, qualification_ref, context=context)
    policy = boot.closed_policy(scope_ref, context=context)
    _need(not any(path.exists() or path.is_symlink() for path in (context.intent_path, context.dispatch_path, context.post_path,
          *(stage.sidecar(suffix) for suffix in (ORIGINAL, INTENT, STAGED, DISK_RESTORED, PROFILE, BASELINE_RESTORED)))),
          'FRESH_POWER_STAGING')
    pre_ref = host.file_ref(context.pre_path)
    pre = host.read(pre_ref, context.pre_path)
    _need(pre['ready'] is True and pre['boot'] == host.current_live_boot()
          and all(pre[key] == value for key, value in boot.identity('pre', scope_ref, source_commit, context=context).items()),
          'BOUND_READY_PREBOOT')
    host.fresh(pre['observation']['completed_utc'])
    before = _keeper()
    live_before = 160 if stage.five_side_year_recovery else 200
    power_before = _live_power(live_before)
    raw = _baseline_bytes(CONFIG)
    staged = raw.replace(b'"power_limit_w":200', b'"power_limit_w":160')
    _need(before['disk_sha256'] == BASELINE_SHA and hashlib.sha256(staged).hexdigest() == STAGED_SHA,
          'EXACT_ONE_FIELD_STAGING')
    origin = stage.sidecar(ORIGINAL)
    host._publish_bytes(origin, raw)
    original_ref = host.file_ref(origin)
    intent = host.publish(stage.sidecar(INTENT), {'schema_version': PROFILE_SCHEMA + '_intent', 'plan_name': stage.name,
                          'host_scope': scope_ref, 'policy': policy, 'pre_inspection': pre_ref,
                          'source_commit': source_commit, 'original_config': original_ref,
                          'original_config_w': 200, 'staged_config_w': 160, 'staged_config_sha256': STAGED_SHA,
                          'keeper': before, 'live_before': power_before, 'observed_utc': host.stamp()})
    _need(boot.closed_policy(scope_ref, context=context) == policy, 'PREBOOT_POLICY_BOOKEND')
    host.fresh(pre['observation']['completed_utc'])
    after = _replace_config(BASELINE_SHA, STAGED_SHA, staged)
    _need(after['last_start_utc'] == before['last_start_utc'], 'NO_PREBOOT_KEEPER_RESTART')
    return host.publish(stage.sidecar(STAGED), {'status': 'STAGED_FOR_ONE_PHYSICAL_BOOT', 'plan_name': stage.name,
                        'intent': intent, 'staged_config_sha256': STAGED_SHA, 'keeper': after,
                        'live_after': _live_power(live_before), 'observed_utc': host.stamp()})


def qualify_live_profile(stage, scope_ref, source_commit):
    """Prove fresh live 160 W and restore exact disk 200 W without reloading the keeper."""
    context = _stage(stage)
    qualification_ref, qualified = owner.qualification(stage)
    _need(qualified['source_commit'] == source_commit, 'SOURCE_QUALIFICATION')
    policy = boot.closed_policy(scope_ref, context=context)
    post_ref = host.file_ref(context.post_path)
    post = boot.require_current_boot(post_ref, source_commit=source_commit, source_qualification=qualification_ref,
                                     context=context)
    _need(post['scope'] == scope_ref and not any(path.exists() or path.is_symlink()
          for path in (stage.sidecar(PROFILE), stage.sidecar(DISK_RESTORED))), 'EXACT_FRESH_PROFILE')
    staged_ref = host.file_ref(stage.sidecar(STAGED))
    staged = host.read(staged_ref, stage.sidecar(STAGED))
    intent = host.read(staged['intent'], stage.sidecar(INTENT))
    original = intent['original_config']
    origin = stage.sidecar(ORIGINAL)
    _need(staged['status'] == 'STAGED_FOR_ONE_PHYSICAL_BOOT' and staged['plan_name'] == intent['plan_name'] == stage.name
          and intent['schema_version'] == PROFILE_SCHEMA + '_intent'
          and staged['staged_config_sha256'] == intent['staged_config_sha256'] == STAGED_SHA
          and intent['host_scope'] == scope_ref and intent['source_commit'] == source_commit
          and intent['pre_inspection'] == post['pre_inspection'] and host.file_ref(origin) == original,
          'EXACT_STAGED_PREDECESSOR')
    before = _keeper()
    raw = _baseline_bytes(origin)
    _need(before['disk_sha256'] == STAGED_SHA
          and host.utc(before['last_start_utc']) >= host.utc(post['after']['windows_boot_utc'])
          and host.utc(before['last_start_utc']) > host.utc(staged['keeper']['last_start_utc']), 'FRESH_160W_KEEPER')
    first = _live_power(160)
    _need(boot.closed_policy(scope_ref, context=context) == policy, 'PROFILE_POLICY_BOOKEND')
    after = _replace_config(STAGED_SHA, BASELINE_SHA, raw)
    _need(after['last_start_utc'] == before['last_start_utc'], 'NO_DISK_RESTORE_KEEPER_RESTART')
    second = _live_power(160)
    restored = host.publish(stage.sidecar(DISK_RESTORED), {'status': 'LIVE_160W_ORIGINAL_200W_DISK_RESTORED',
                            'plan_name': stage.name, 'staged_profile': staged_ref, 'original_config': original,
                            'boot_proof': post_ref, 'keeper': after, 'live_before': first, 'live_after': second})
    return host.publish(stage.sidecar(PROFILE), {'schema_version': PROFILE_SCHEMA, 'plan_name': stage.name,
                        'status': 'PASS_SCOPED_LIVE_160W_BASELINE_ON_DISK_RESTORED', 'configured_power_limit_w': 160,
                        'original_disk_configuration_restored': True, 'original_disk_power_limit_w': 200,
                        'physical_windows_boot_id': post['after']['physical_windows_boot_id'], 'gpu_uuid': GPU_UUID,
                        'boot_proof': post_ref, 'profile_stage': staged_ref, 'original_disk_configuration': original,
                        'disk_restoration': restored, 'keeper': after, 'verified_utc': host.stamp()})


def restore_live_baseline(stage, terminal_ref):
    """Reload only the verified keeper after a consumed, idle year witness."""
    context = _stage(stage)
    terminal = host.read(terminal_ref, stage.root / 'TERMINAL.json')
    plan_ref = terminal['plan']
    plan = host.read(plan_ref, stage.plan)
    _need(owner._launch_stage(plan_ref['path'], plan_ref['sha256']) == stage
          and terminal['status'] in ('COMPLETE', 'FAILED_CONSUMED') and terminal['remaining_invocations'] == 0
          and terminal['relaunch_allowed'] is terminal['test_data_used'] is False
          and not stage.sidecar(BASELINE_RESTORED).exists() and not stage.sidecar(BASELINE_RESTORED).is_symlink(),
          'CONSUMED_EXACT_WITNESS')
    host.head_clear(plan['source_commit'])
    policy_ref = host.file_ref(host.POLICY)
    policy = host.read(policy_ref, host.POLICY)
    current = policy['current_work']
    work = current['direction_low_adverse_work']
    lane = work[stage.key]
    _need(lane == policy[stage.key] and lane['state'] in ('COMPLETE_CONSUMED', 'FAILED_CONSUMED')
          and lane['plan'] == plan_ref and lane['terminal'] == terminal_ref and lane['remaining_invocations'] == 0
          and all(lane[key] is False for key in ('execution_authorized', 'training_authorized', 'TEST_authorized', 'relaunch_allowed'))
          and all(policy.get(flag) is False for flag in host.FLAGS)
          and all(node.get(key) is None for node in (current, work) for key in ('active_plan', 'active_stage', 'prepared_plan')),
          'CLOSED_WITNESS_POLICY')
    profile_ref = plan['hardware_profile']
    profile = host.read(profile_ref, stage.sidecar(PROFILE))
    post = boot.require_current_boot(profile['boot_proof'], source_commit=plan['source_commit'],
                                     source_qualification=plan['source_qualification'], context=context)
    _need(profile['plan_name'] == stage.name and profile['schema_version'] == PROFILE_SCHEMA
          and profile['boot_proof'] == plan['reboot'] and profile['original_disk_configuration_restored'] is True,
          'BOUND_WITNESS_PROFILE')
    scope = host.read(post['scope'], context.scope_path)
    actual_boot, observation, _ = boot.observe(scope['collector'], post['scope'], context=context)
    _need(actual_boot == post['after'] and host.file_ref(host.POLICY) == policy_ref, 'IDLE_RESTORE_BOOKEND')
    host.fresh(observation['completed_utc'])
    before = _keeper()
    _need(before['disk_sha256'] == BASELINE_SHA and before['last_start_utc'] == profile['keeper']['last_start_utc'],
          'ORIGINAL_DISK_AND_RUNNING_160W_KEEPER')
    _live_power(160)
    after = _keeper(RESTART_PS)
    _need(after['disk_sha256'] == BASELINE_SHA and host.utc(after['last_start_utc']) > host.utc(before['last_start_utc']),
          'RELOADED_ORIGINAL_KEEPER')
    live = _live_power(200)
    return host.publish(stage.sidecar(BASELINE_RESTORED), {'status': 'PASS_SIGNED_AND_NVML_BASELINE_200W_RESTORED',
                        'plan_name': stage.name, 'terminal': terminal_ref, 'profile': profile_ref,
                        'on_disk_baseline': profile['original_disk_configuration'],
                        'previous_live_power_w': 160, 'live_power_w': 200, 'keeper': after, 'power_proof': live})

#!/usr/bin/env bash
# Fail-closed wall-clock and GPU safety owner for the canonical trainer and
# the one allow-listed CUDA inference producer. This script is entered only by
# gx1_capped_run.sh after that runner has validated the target and proved the
# enclosing cgroup limits.
set -euo pipefail
# A background child must not already lead a job-control group when setsid
# starts: setsid would then fork, breaking the owned PID == PGID identity.
set +m
# A disconnected observer must become a write error, not an asynchronous
# SIGPIPE that can interrupt EXIT cleanup before the owned group is stopped.
# Ordinary failed writes still fail closed under errexit; cleanup diagnostics
# below are best-effort and must never veto TERM or its KILL fallback.
trap '' PIPE

guard_log_path="${GX1_TRAINER_GUARD_LOG_PATH:-}"
trainer_stdio_log_path="${GX1_TRAINER_STDIO_LOG_PATH:-}"
benchmark_claimed=false
benchmark_scope="${GX1_POWER_BENCHMARK_SCOPE_JSON:-}"
benchmark_sha="${GX1_POWER_BENCHMARK_SCOPE_SHA256:-}"
benchmark_repo="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)"
benchmark_owner="$benchmark_repo/gx1/contracts/local_power_benchmark_v1.py"
benchmark_python="$benchmark_repo/.venv/bin/python"

benchmark_action() {
  "$benchmark_python" -I -B "$benchmark_owner" "$1" \
    --scope-json "$benchmark_scope" --scope-sha256 "$benchmark_sha" "${@:2}"
}

close_benchmark() {
  [[ "$benchmark_claimed" == true ]] || return 0
  benchmark_action close || {
    guard_log "event=benchmark_close_failed restoration_confirmation_required=true" || true
    return 1
  }
}

benchmark_heartbeat() {
  local attempt
  # A single Windows/DrvFS metadata hiccup must not discard a healthy
  # checkpoint interval.  Keep the receipt's strict 15-second freshness
  # contract and allow exactly one bounded retry; persistent loss still stops
  # the child fail-closed before the next telemetry heartbeat.
  for attempt in 1 2; do
    if benchmark_action heartbeat; then
      if (( attempt > 1 )); then
        guard_log "event=power_benchmark_heartbeat_recovered attempt=$attempt"
      fi
      return 0
    fi
    guard_log "event=power_benchmark_heartbeat_retry attempt=$attempt max_attempts=2"
    if (( attempt < 2 )); then
      /bin/sleep 1
    fi
  done
  return 1
}

guard_log() {
  [[ -n "$guard_log_path" ]] || return 0
  [[ "$guard_log_path" == /* && -f "$guard_log_path" && ! -L "$guard_log_path" ]] \
    || return 0
  printf '%s %s\n' "$(/bin/date -u +%Y-%m-%dT%H:%M:%SZ)" "$*" >>"$guard_log_path"
}

telemetry_sample_count=0
telemetry_peak_core_temp=N/A
telemetry_peak_memory_temp=N/A
telemetry_peak_power_draw=N/A
telemetry_peak_memory_used=N/A
telemetry_peak_cpu_temp=N/A
telemetry_peak_cpu_power=N/A
telemetry_min_host_available=N/A
telemetry_min_commit_headroom=N/A

telemetry_summary_fields() {
  printf 'telemetry_samples=%s peak_core_temp_c=%s peak_memory_temp_c=%s peak_power_draw_w=%s peak_memory_used_mib=%s peak_cpu_temp_c=%s peak_cpu_package_power_w=%s min_host_available_bytes=%s min_host_commit_headroom_bytes=%s' \
    "$telemetry_sample_count" \
    "$telemetry_peak_core_temp" \
    "$telemetry_peak_memory_temp" \
    "$telemetry_peak_power_draw" \
    "$telemetry_peak_memory_used" \
    "$telemetry_peak_cpu_temp" \
    "$telemetry_peak_cpu_power" \
    "$telemetry_min_host_available" \
    "$telemetry_min_commit_headroom"
}

die() {
  guard_log "event=fatal message=$* $(telemetry_summary_fields)"
  printf 'FATAL: trainer safety guard: %s\n' "$*" >&2
  exit 75
}

require_uint() {
  local name="$1" value="$2"
  [[ "$value" =~ ^[1-9][0-9]*$ ]] \
    || die "$name must be a positive integer"
}

guard_uptime_seconds=
read_guard_uptime() {
  local uptime idle
  # Linux uptime includes suspend but cannot step backwards with Windows/NTP
  # wall-clock corrections. Builtin read also needs no timer subprocess.
  IFS=' ' read -r uptime idle </proc/uptime \
    || die "monotonic guard clock unavailable"
  [[ "$uptime" =~ ^[0-9]+([.][0-9]+)?$ ]] \
    || die "monotonic guard clock invalid"
  guard_uptime_seconds=$((10#${uptime%%.*}))
}

for variable in \
  GX1_CAPPED_CLASS \
  GX1_CAPPED_MEMORY_BYTES \
  GX1_CAPPED_SWAP_BYTES \
  GX1_CAPPED_TASKS_MAX \
  GX1_TRAINER_DEVICE \
  GX1_TRAINER_EXECUTION_MODE \
  GX1_TRAINER_MAX_WALL_SECONDS \
  GX1_TRAINER_MODEL_MAX_WALL_SECONDS \
  GX1_TRAINER_ATTENDED_STAGE_REQUIRED \
  GX1_TRAINER_GPU_INDEX \
  GX1_TRAINER_GPU_MAX_CORE_TEMP_C \
  GX1_TRAINER_GPU_MAX_MEMORY_TEMP_C \
  GX1_TRAINER_GPU_MAX_POWER_LIMIT_W \
  GX1_TRAINER_GPU_MAX_POWER_DRAW_W \
  GX1_TRAINER_GPU_MAX_MEMORY_USED_MIB \
  GX1_TRAINER_GPU_MONITOR_INTERVAL_SECONDS \
  GX1_TRAINER_CPU_MAX_TEMP_C \
  GX1_TRAINER_CPU_MAX_PACKAGE_POWER_W \
  GX1_TRAINER_HOST_MIN_AVAILABLE_MEMORY_BYTES \
  GX1_TRAINER_HOST_MIN_COMMIT_HEADROOM_BYTES \
  GX1_TRAINER_HOST_TELEMETRY_QUERY_PATH \
  GX1_TRAINER_HOST_TELEMETRY_URL \
  GX1_TRAINER_HOST_TELEMETRY_CERT_PATH \
  GX1_TRAINER_HOST_TELEMETRY_CERT_SHA256 \
  GX1_TRAINER_HOST_TELEMETRY_GPU_UUID \
  GX1_TRAINER_HOST_TELEMETRY_TIMEOUT_SECONDS; do
  [[ -n "${!variable:-}" ]] || die "missing protected environment: $variable"
done
case "$GX1_CAPPED_CLASS" in
  trainer|producer) ;;
  *) die "requires a guarded trainer or producer cgroup" ;;
esac
case "$GX1_TRAINER_DEVICE" in
  cpu|cuda) ;;
  *) die "GX1_TRAINER_DEVICE must be cpu or cuda" ;;
esac
case "$GX1_TRAINER_EXECUTION_MODE" in
  canonical|attended_smoke|attended_cpu_smoke|cuda_producer) ;;
  *) die "GX1_TRAINER_EXECUTION_MODE must be canonical, attended_smoke, attended_cpu_smoke or cuda_producer" ;;
esac
if [[ "$GX1_CAPPED_CLASS" == producer \
  && ( "$GX1_TRAINER_EXECUTION_MODE" != cuda_producer || "$GX1_TRAINER_DEVICE" != cuda ) \
  && ! ( ( "${GX1_NATIVE_TA_STRUCTURED_CALIBRATION:-false}" == true || "${GX1_NATIVE_FROZEN_POOL_CPU_REVIEW:-false}" == true || "${GX1_NATIVE_OOF_CPU_DATA:-false}" == true || "${GX1_NATIVE_M5_PRICE_FACT_INITIAL_REPORT:-false}" == true ) && "$GX1_TRAINER_DEVICE" == cpu && "$GX1_TRAINER_EXECUTION_MODE" == canonical ) ]]; then
  die "producer cgroup is reserved here for CUDA inference only"
fi
if [[ "$GX1_CAPPED_CLASS" == trainer && "$GX1_TRAINER_EXECUTION_MODE" == cuda_producer ]]; then
  die "cuda_producer execution mode requires producer cgroup"
fi
case "$GX1_TRAINER_ATTENDED_STAGE_REQUIRED" in
  true|false) ;;
  *) die "GX1_TRAINER_ATTENDED_STAGE_REQUIRED must be true or false" ;;
esac
if [[ "$GX1_TRAINER_ATTENDED_STAGE_REQUIRED" == true \
  && "$GX1_TRAINER_EXECUTION_MODE" != attended_smoke \
  && "$GX1_TRAINER_EXECUTION_MODE" != attended_cpu_smoke ]]; then
  die "staged attended preflight requires attended_smoke execution mode"
fi
for variable in \
  GX1_CAPPED_MEMORY_BYTES \
  GX1_CAPPED_SWAP_BYTES \
  GX1_CAPPED_TASKS_MAX \
  GX1_TRAINER_MAX_WALL_SECONDS \
  GX1_TRAINER_MODEL_MAX_WALL_SECONDS \
  GX1_TRAINER_GPU_MAX_CORE_TEMP_C \
  GX1_TRAINER_GPU_MAX_MEMORY_TEMP_C \
  GX1_TRAINER_GPU_MAX_POWER_LIMIT_W \
  GX1_TRAINER_GPU_MAX_POWER_DRAW_W \
  GX1_TRAINER_GPU_MAX_MEMORY_USED_MIB \
  GX1_TRAINER_GPU_MONITOR_INTERVAL_SECONDS \
  GX1_TRAINER_CPU_MAX_TEMP_C \
  GX1_TRAINER_CPU_MAX_PACKAGE_POWER_W \
  GX1_TRAINER_HOST_MIN_AVAILABLE_MEMORY_BYTES \
  GX1_TRAINER_HOST_MIN_COMMIT_HEADROOM_BYTES; do
  require_uint "$variable" "${!variable}"
done
[[ "$GX1_TRAINER_GPU_INDEX" =~ ^[0-9]+$ ]] \
  || die "GX1_TRAINER_GPU_INDEX must be a non-negative integer"
[[ -x "$GX1_TRAINER_HOST_TELEMETRY_QUERY_PATH" && ! -L "$GX1_TRAINER_HOST_TELEMETRY_QUERY_PATH" ]] \
  || die "signed host telemetry query is unavailable"
[[ "$GX1_TRAINER_HOST_TELEMETRY_URL" =~ ^http://172\.(1[6-9]|2[0-9]|3[0-1])\.[0-9]{1,3}\.[0-9]{1,3}:[1-9][0-9]{0,4}/gx1/v1/telemetry/$ ]] \
  || die "signed host telemetry URL is not an approved private WSL endpoint"
[[ "$GX1_TRAINER_HOST_TELEMETRY_CERT_PATH" == /* && -f "$GX1_TRAINER_HOST_TELEMETRY_CERT_PATH" && ! -L "$GX1_TRAINER_HOST_TELEMETRY_CERT_PATH" ]] \
  || die "signed host telemetry certificate is unavailable"
[[ "$GX1_TRAINER_HOST_TELEMETRY_CERT_SHA256" =~ ^[0-9a-f]{64}$ ]] \
  || die "signed host telemetry certificate SHA-256 is malformed"
[[ "$GX1_TRAINER_HOST_TELEMETRY_GPU_UUID" =~ ^GPU-[0-9a-fA-F-]{36}$ ]] \
  || die "signed host telemetry GPU UUID is malformed"
[[ "$GX1_TRAINER_HOST_TELEMETRY_TIMEOUT_SECONDS" =~ ^[1-5]$ ]] \
  || die "signed host telemetry timeout must be one through five seconds"
[[ $# -ge 1 ]] || die "missing canonical trainer command"
# Native TA metadata preflight validates its live scope without consuming it.
benchmark_preflight=false
benchmark_expected_power="$GX1_TRAINER_GPU_MAX_POWER_LIMIT_W"
if [[ "${GX1_NATIVE_TA_PERFORMANCE:-false}" == true ]]; then
  [[ "${GX1_NATIVE_TA_PERFORMANCE_POWER_W:-}" == 200 || "${GX1_NATIVE_TA_PERFORMANCE_POWER_W:-}" == 250 ]] \
    || die "invalid native TA benchmark treatment"
  [[ "$GX1_TRAINER_GPU_MAX_POWER_LIMIT_W" == 250 && "$GX1_TRAINER_GPU_MAX_POWER_DRAW_W" == 250 \
    && -n "$benchmark_scope" && -n "$benchmark_sha" \
    && ( $# == 5 || $# == 6 ) ]] || die "incomplete native TA benchmark command or scope"
  [[ "$1" == "$benchmark_python" && "$2" == -m \
    && "$3" == gx1.audit.measure_native_future_state_throughput_v1 \
    && "$4" == --v3-m5-technical-only-performance-plan-sha256 \
    && "$5" == "${GX1_NATIVE_TA_PERFORMANCE_PLAN_SHA256:-}" \
    && "$5" =~ ^[0-9a-f]{64}$ ]] || die "native TA benchmark requires exact protected command"
  if [[ $# == 6 ]]; then
    [[ "$6" == --preflight ]] || die "unexpected native TA benchmark argument"
    benchmark_preflight=true
  fi
  benchmark_expected_power="$GX1_NATIVE_TA_PERFORMANCE_POWER_W"
fi
if [[ -n "$guard_log_path" ]]; then
  [[ "$guard_log_path" == /* && -f "$guard_log_path" && ! -L "$guard_log_path" ]] \
    || die "guard log path is not an existing absolute regular file"
fi
if [[ -n "$trainer_stdio_log_path" ]]; then
  [[ "$trainer_stdio_log_path" == /* && -f "$trainer_stdio_log_path" && ! -L "$trainer_stdio_log_path" ]] \
    || die "trainer stdio log path is not an existing absolute regular file"
fi

cgroup_relative=$(awk -F: '$1 == "0" {print $3}' /proc/self/cgroup)
cgroup_directory="/sys/fs/cgroup${cgroup_relative}"
[[ -d "$cgroup_directory" ]] || die "trainer cgroup is unavailable"
[[ "$(<"$cgroup_directory/memory.max")" == "$GX1_CAPPED_MEMORY_BYTES" \
  && "$(<"$cgroup_directory/memory.high")" == "$GX1_CAPPED_MEMORY_BYTES" \
  && "$(<"$cgroup_directory/memory.swap.max")" == "$GX1_CAPPED_SWAP_BYTES" \
  && "$(<"$cgroup_directory/pids.max")" == "$GX1_CAPPED_TASKS_MAX" ]] \
  || die "trainer cgroup proof does not match protected environment"

for helper in /usr/bin/setsid /usr/bin/timeout /bin/date /bin/sleep /usr/bin/mktemp /usr/bin/mkfifo /usr/bin/od /usr/bin/tr /bin/rm /bin/rmdir; do
  [[ -x "$helper" ]] || die "required helper is unavailable: $helper"
done

trim() {
  local value="$1"
  value="${value#"${value%%[![:space:]]*}"}"
  value="${value%"${value##*[![:space:]]}"}"
  printf '%s' "$value"
}

telemetry_values=()
read_gpu_telemetry() {
  local output commas core_temp memory_temp power_draw power_limit memory_used
  local cpu_temp cpu_power physical_total physical_available commit_used commit_limit
  local cbs_pending wu_pending maintenance_active value
  output=$(
    /usr/bin/timeout --signal=KILL 7s \
      "$GX1_TRAINER_HOST_TELEMETRY_QUERY_PATH" \
      "$GX1_TRAINER_HOST_TELEMETRY_URL" \
      "$GX1_TRAINER_HOST_TELEMETRY_CERT_PATH" \
      "$GX1_TRAINER_HOST_TELEMETRY_CERT_SHA256" \
      "$GX1_TRAINER_HOST_TELEMETRY_GPU_UUID" \
      "$GX1_TRAINER_HOST_TELEMETRY_TIMEOUT_SECONDS" --host-resources
  ) || return 1
  # A GPU-only or truncated row must never silently disable the host guards.
  commas=${output//[^,]/}
  [[ ${#commas} == 13 && "$output" != *$'\n'* ]] || return 1
  IFS=, read -r core_temp memory_temp power_draw power_limit memory_used \
    cpu_temp cpu_power physical_total physical_available commit_used commit_limit \
    cbs_pending wu_pending maintenance_active <<<"$output"
  core_temp=$(trim "${core_temp:-}")
  memory_temp=$(trim "${memory_temp:-}")
  power_draw=$(trim "${power_draw:-}")
  power_limit=$(trim "${power_limit:-}")
  memory_used=$(trim "${memory_used:-}")
  cpu_temp=$(trim "${cpu_temp:-}")
  cpu_power=$(trim "${cpu_power:-}")
  physical_total=$(trim "${physical_total:-}")
  physical_available=$(trim "${physical_available:-}")
  commit_used=$(trim "${commit_used:-}")
  commit_limit=$(trim "${commit_limit:-}")
  cbs_pending=$(trim "${cbs_pending:-}")
  wu_pending=$(trim "${wu_pending:-}")
  maintenance_active=$(trim "${maintenance_active:-}")
  [[ "$core_temp" =~ ^[0-9]+([.][0-9]+)?$ \
    && "$memory_temp" =~ ^[0-9]+([.][0-9]+)?$ \
    && "$power_draw" =~ ^[0-9]+([.][0-9]+)?$ \
    && "$power_limit" =~ ^[0-9]+([.][0-9]+)?$ \
    && "$memory_used" =~ ^(0|[1-9][0-9]{0,15})$ \
    && "$cpu_temp" =~ ^[0-9]+([.][0-9]+)?$ \
    && "$cpu_power" =~ ^[0-9]+([.][0-9]+)?$ ]] || return 1
  float_gt "$cpu_temp" 0 && float_gt "$cpu_power" 0 || return 1
  for value in "$memory_used" "$physical_total" "$physical_available" "$commit_used" "$commit_limit"; do
    [[ "$value" =~ ^(0|[1-9][0-9]{0,15})$ ]] || return 1
    (( value <= 9007199254740991 )) || return 1
  done
  (( physical_total > 0 && commit_limit > 0 \
    && physical_available <= physical_total && commit_used <= commit_limit )) || return 1
  for value in "$cbs_pending" "$wu_pending" "$maintenance_active"; do
    [[ "$value" == true || "$value" == false ]] || return 1
  done
  # Preserve the original GPU indices, including observed junction at index 5.
  telemetry_values=("$core_temp" "$memory_temp" "$power_draw" "$power_limit" "$memory_used" true \
    "$cpu_temp" "$cpu_power" "$physical_total" "$physical_available" "$commit_used" "$commit_limit" \
    "$cbs_pending" "$wu_pending" "$maintenance_active")
}

float_gt() {
  awk -v left="$1" -v right="$2" 'BEGIN { exit !(left > right) }'
}

record_gpu_telemetry() {
  local core_temp="$1" memory_temp="$2" power_draw="$3" memory_used="$4" memory_observed="$5"
  telemetry_sample_count=$((telemetry_sample_count + 1))
  if [[ "$telemetry_peak_core_temp" == N/A ]] \
    || float_gt "$core_temp" "$telemetry_peak_core_temp"; then
    telemetry_peak_core_temp="$core_temp"
  fi
  if [[ "$memory_observed" == true ]] \
    && { [[ "$telemetry_peak_memory_temp" == N/A ]] \
      || float_gt "$memory_temp" "$telemetry_peak_memory_temp"; }; then
    telemetry_peak_memory_temp="$memory_temp"
  fi
  if [[ "$telemetry_peak_power_draw" == N/A ]] \
    || float_gt "$power_draw" "$telemetry_peak_power_draw"; then
    telemetry_peak_power_draw="$power_draw"
  fi
  if [[ "$telemetry_peak_memory_used" == N/A ]] \
    || (( memory_used > telemetry_peak_memory_used )); then
    telemetry_peak_memory_used="$memory_used"
  fi
}

host_telemetry_fields() {
  printf 'cpu_max_temp_c=%s cpu_package_power_w=%s host_physical_total_bytes=%s host_physical_available_bytes=%s host_commit_used_bytes=%s host_commit_limit_bytes=%s cbs_reboot_pending=%s wu_reboot_required=%s maintenance_active=%s' \
    "${telemetry_values[@]:6}"
}

record_host_telemetry() {
  local cpu_temp=${telemetry_values[6]} cpu_power=${telemetry_values[7]}
  local available=${telemetry_values[9]} headroom=$((telemetry_values[11] - telemetry_values[10]))
  if [[ "$telemetry_peak_cpu_temp" == N/A ]] || float_gt "$cpu_temp" "$telemetry_peak_cpu_temp"; then
    telemetry_peak_cpu_temp=$cpu_temp
  fi
  if [[ "$telemetry_peak_cpu_power" == N/A ]] || float_gt "$cpu_power" "$telemetry_peak_cpu_power"; then
    telemetry_peak_cpu_power=$cpu_power
  fi
  if [[ "$telemetry_min_host_available" == N/A ]] || (( available < telemetry_min_host_available )); then
    telemetry_min_host_available=$available
  fi
  if [[ "$telemetry_min_commit_headroom" == N/A ]] || (( headroom < telemetry_min_commit_headroom )); then
    telemetry_min_commit_headroom=$headroom
  fi
}

host_breach=
check_host_safety() {
  local phase="$1" available=${telemetry_values[9]}
  local headroom=$((telemetry_values[11] - telemetry_values[10]))
  host_breach=
  if [[ "${telemetry_values[12]}" == true ]]; then
    host_breach=host_cbs_reboot_pending
  elif [[ "${telemetry_values[13]}" == true ]]; then
    host_breach=host_wu_reboot_required
  elif [[ "${telemetry_values[14]}" == true ]]; then
    host_breach=host_maintenance_active
  elif float_gt "${telemetry_values[6]}" "$GX1_TRAINER_CPU_MAX_TEMP_C"; then
    host_breach=cpu_temperature
  elif float_gt "${telemetry_values[7]}" "$GX1_TRAINER_CPU_MAX_PACKAGE_POWER_W"; then
    host_breach=cpu_package_power
  elif (( available < GX1_TRAINER_HOST_MIN_AVAILABLE_MEMORY_BYTES )); then
    host_breach=host_physical_memory
  elif (( headroom < GX1_TRAINER_HOST_MIN_COMMIT_HEADROOM_BYTES )); then
    host_breach=host_commit_headroom
  elif [[ "$phase" == preflight ]] \
    && (( available < GX1_CAPPED_MEMORY_BYTES + GX1_TRAINER_HOST_MIN_AVAILABLE_MEMORY_BYTES )); then
    host_breach=host_preflight_memory_capacity
  fi
  return 0
}

assert_safe_telemetry() {
  local phase="$1" core_temp memory_temp power_draw power_limit memory_used memory_observed
  read_gpu_telemetry \
    || die "CUDA telemetry unavailable during $phase; refusing unmonitored load"
  core_temp=${telemetry_values[0]}
  memory_temp=${telemetry_values[1]}
  power_draw=${telemetry_values[2]}
  power_limit=${telemetry_values[3]}
  memory_used=${telemetry_values[4]}
  memory_observed=${telemetry_values[5]}
  record_gpu_telemetry \
    "$core_temp" "$memory_temp" "$power_draw" "$memory_used" "$memory_observed"
  record_host_telemetry
  guard_log "event=telemetry phase=$phase core_temp_c=$core_temp memory_temp_c=$memory_temp memory_observed=$memory_observed power_draw_w=$power_draw power_limit_w=$power_limit memory_used_mib=$memory_used $(host_telemetry_fields)"
  check_host_safety "$phase"
  [[ -z "$host_breach" ]] || die "host resource safety threshold breached: $host_breach during $phase"
  float_gt "$power_limit" "$GX1_TRAINER_GPU_MAX_POWER_LIMIT_W" \
    && die "configured GPU power limit ${power_limit}W exceeds ${GX1_TRAINER_GPU_MAX_POWER_LIMIT_W}W during $phase"
  if [[ "$benchmark_claimed" == true || "$benchmark_preflight" == true ]] \
    && { float_gt "$benchmark_expected_power" "$power_limit" || float_gt "$power_limit" "$benchmark_expected_power"; }; then
    die "configured GPU power limit differs from the exact benchmark treatment during $phase"
  fi
  float_gt "$core_temp" "$GX1_TRAINER_GPU_MAX_CORE_TEMP_C" \
    && die "GPU core temperature ${core_temp}C exceeds ${GX1_TRAINER_GPU_MAX_CORE_TEMP_C}C during $phase"
  if [[ "$memory_observed" == true ]]; then
    float_gt "$memory_temp" "$GX1_TRAINER_GPU_MAX_MEMORY_TEMP_C" \
      && die "GPU memory temperature ${memory_temp}C exceeds ${GX1_TRAINER_GPU_MAX_MEMORY_TEMP_C}C during $phase"
  fi
  # The admitted physical limit and actual draw are separately observed
  # safety boundaries for every CUDA tier.
  float_gt "$power_draw" "$GX1_TRAINER_GPU_MAX_POWER_DRAW_W" \
    && die "GPU draw ${power_draw}W exceeds ${GX1_TRAINER_GPU_MAX_POWER_DRAW_W}W during $phase"
  (( memory_used > GX1_TRAINER_GPU_MAX_MEMORY_USED_MIB )) \
    && die "GPU memory used ${memory_used}MiB exceeds ${GX1_TRAINER_GPU_MAX_MEMORY_USED_MIB}MiB during $phase"
  return 0
}

child_pid=
stage_dir=
stage_fifo=
stage_fd=
stage_token=
stage_name=canonical
stage_start_uptime=

cleanup_stage_notification() {
  if [[ -n "$stage_fd" ]]; then
    exec {stage_fd}>&- || true
    stage_fd=
  fi
  if [[ -n "$stage_fifo" ]]; then
    /bin/rm -f -- "$stage_fifo" 2>/dev/null || true
    stage_fifo=
  fi
  if [[ -n "$stage_dir" ]]; then
    /bin/rmdir -- "$stage_dir" 2>/dev/null || true
    stage_dir=
  fi
}

create_stage_notification() {
  stage_dir=$(/usr/bin/mktemp -d /tmp/gx1-attended-stage.XXXXXXXX) \
    || die "could not create private attended-stage directory"
  stage_fifo="$stage_dir/preflight-ready"
  /usr/bin/mkfifo -m 600 "$stage_fifo" \
    || die "could not create private attended-stage pipe"
  stage_token=$(
    /usr/bin/od -An -N32 -tx1 /dev/urandom | /usr/bin/tr -d ' \n'
  ) || die "could not generate attended-stage token"
  [[ "$stage_token" =~ ^[0-9a-f]{64}$ ]] \
    || die "generated attended-stage token is invalid"
  exec {stage_fd}<>"$stage_fifo" \
    || die "could not open private attended-stage pipe"
  export GX1_TRAINER_ATTENDED_STAGE_FIFO="$stage_fifo"
  export GX1_TRAINER_ATTENDED_STAGE_TOKEN="$stage_token"
}

stage_notification_error=
consume_stage_notifications() {
  local message
  while IFS= read -r -t 0.01 -u "$stage_fd" message; do
    if [[ "$stage_name" == data_preflight \
      && "$message" == "gx1_attended_preflight_ready_v1:$stage_token" ]]; then
      stage_name=model_smoke
      read_guard_uptime
      stage_start_uptime=$guard_uptime_seconds
      guard_log "event=stage_transition from=data_preflight to=model_smoke preflight_elapsed_seconds=$((stage_start_uptime - start_uptime))"
      printf '[trainer_safety_stage_transition] from=data_preflight to=model_smoke preflight_elapsed_seconds=%s model_max_wall_seconds=%s\n' \
        "$((stage_start_uptime - start_uptime))" \
        "$GX1_TRAINER_MODEL_MAX_WALL_SECONDS" >&2
      continue
    fi
    stage_notification_error=invalid_attended_stage_notification
    return 1
  done
  return 0
}

child_process_exists() {
  [[ -n "$child_pid" ]] || return 1
  # Probing and signalling must not need another task inside the capped scope.
  builtin kill -0 "$child_pid" 2>/dev/null
}

child_group_exists() {
  # setsid gives the launched child its own process group, identified by $!.
  # Its leader may already have exited while a descendant still owns CUDA.
  [[ -n "$child_pid" ]] || return 1
  builtin kill -0 -- "-$child_pid" 2>/dev/null
}

terminate_child_group() {
  local reason="$1" group_term_sent=false
  [[ -n "$child_pid" ]] || return 0
  if child_process_exists || child_group_exists; then
    # Signal before any diagnostic I/O: stderr may have lost its reader and
    # the sidecar may be unwritable. Neither may leave unguarded work alive.
    if child_group_exists; then
      builtin kill -TERM -- "-$child_pid" 2>/dev/null || true
      group_term_sent=true
    else
      # Before setsid, only this exact owned PID may be signalled; its old
      # process group is still the guard's own group.
      builtin kill -TERM "$child_pid" 2>/dev/null || true
    fi
    guard_log "event=stop reason=$reason pid=$child_pid stage=$stage_name" || true
    printf '[trainer_safety_stop] reason=%s pid=%s\n' "$reason" "$child_pid" >&2 || true
    for _ in {1..10}; do
      # A TERM-ignoring startup process may establish the group during grace.
      # Send its group one TERM, never repeatedly interrupt graceful cleanup.
      if [[ "$group_term_sent" == false ]] && child_group_exists; then
        builtin kill -TERM -- "-$child_pid" 2>/dev/null || true
        group_term_sent=true
      fi
      if ! child_process_exists && ! child_group_exists; then
        return 0
      fi
      /bin/sleep 1
    done
    builtin kill -KILL "$child_pid" 2>/dev/null || true
    builtin kill -KILL -- "-$child_pid" 2>/dev/null || true
    guard_log "event=kill reason=$reason pgid=$child_pid stage=$stage_name" || true
  fi
}

trap 'terminate_child_group guard_exit; cleanup_stage_notification; close_benchmark' EXIT
trap 'terminate_child_group signal; cleanup_stage_notification; exit 130' INT TERM HUP

if [[ -n "$benchmark_scope" || -n "$benchmark_sha" ]]; then
  [[ -n "$benchmark_scope" && -n "$benchmark_sha" ]] || die "incomplete power benchmark scope"
  if [[ "$benchmark_preflight" == true ]]; then
    benchmark_action inspect -- "$@" >/dev/null || die "power benchmark preflight inspection rejected"
  else
    benchmark_action claim -- "$@" >/dev/null || die "power benchmark claim rejected"
    benchmark_claimed=true
  fi
fi
if [[ "$GX1_TRAINER_DEVICE" == cuda || "${GX1_NATIVE_TA_STRUCTURED_CALIBRATION:-false}" == true || "${GX1_NATIVE_FROZEN_POOL_CPU_REVIEW:-false}" == true || "${GX1_NATIVE_OOF_CPU_DATA:-false}" == true || "${GX1_NATIVE_M5_PRICE_FACT_INITIAL_REPORT:-false}" == true ]]; then
  assert_safe_telemetry preflight
fi

printf '[trainer_safety_guard] execution_mode=%s device=%s data_preflight_max_wall_seconds=%s model_max_wall_seconds=%s attended_stage_required=%s gpu_index=%s max_core_temp_c=%s max_memory_temp_c=%s max_power_limit_w=%s max_power_draw_w=%s max_memory_used_mib=%s monitor_interval_seconds=%s telemetry_owner=signed_windows_bridge\n' \
  "$GX1_TRAINER_EXECUTION_MODE" \
  "$GX1_TRAINER_DEVICE" \
  "$GX1_TRAINER_MAX_WALL_SECONDS" \
  "$GX1_TRAINER_MODEL_MAX_WALL_SECONDS" \
  "$GX1_TRAINER_ATTENDED_STAGE_REQUIRED" \
  "$GX1_TRAINER_GPU_INDEX" \
  "$GX1_TRAINER_GPU_MAX_CORE_TEMP_C" \
  "$GX1_TRAINER_GPU_MAX_MEMORY_TEMP_C" \
  "$GX1_TRAINER_GPU_MAX_POWER_LIMIT_W" \
  "$GX1_TRAINER_GPU_MAX_POWER_DRAW_W" \
  "$GX1_TRAINER_GPU_MAX_MEMORY_USED_MIB" \
  "$GX1_TRAINER_GPU_MONITOR_INTERVAL_SECONDS" >&2
guard_log "event=start execution_mode=$GX1_TRAINER_EXECUTION_MODE device=$GX1_TRAINER_DEVICE data_preflight_max_wall_seconds=$GX1_TRAINER_MAX_WALL_SECONDS model_max_wall_seconds=$GX1_TRAINER_MODEL_MAX_WALL_SECONDS max_core_temp_c=$GX1_TRAINER_GPU_MAX_CORE_TEMP_C max_memory_temp_c=$GX1_TRAINER_GPU_MAX_MEMORY_TEMP_C max_power_limit_w=$GX1_TRAINER_GPU_MAX_POWER_LIMIT_W max_power_draw_w=$GX1_TRAINER_GPU_MAX_POWER_DRAW_W max_memory_used_mib=$GX1_TRAINER_GPU_MAX_MEMORY_USED_MIB telemetry_owner=signed_windows_bridge"
if [[ "$GX1_TRAINER_EXECUTION_MODE" == attended_smoke ]]; then
  printf '[trainer_safety_attended_only] signed Windows junction telemetry is mandatory; this run has no candidate, TEST, promotion, or live authority\n' >&2
elif [[ "$GX1_TRAINER_EXECUTION_MODE" == attended_cpu_smoke ]]; then
  printf '[trainer_safety_attended_cpu_only] no CUDA allocation; this run has no candidate, TEST, promotion, or live authority\n' >&2
fi

read_guard_uptime
start_uptime=$guard_uptime_seconds
stage_start_uptime=$start_uptime
if [[ "$GX1_TRAINER_ATTENDED_STAGE_REQUIRED" == true ]]; then
  stage_name=data_preflight
  create_stage_notification
  printf '[trainer_safety_staged_preflight] data_preflight_max_wall_seconds=%s model_max_wall_seconds=%s transition=guard_verified_private_pipe\n' \
    "$GX1_TRAINER_MAX_WALL_SECONDS" \
    "$GX1_TRAINER_MODEL_MAX_WALL_SECONDS" >&2
else
  unset GX1_TRAINER_ATTENDED_STAGE_FIFO GX1_TRAINER_ATTENDED_STAGE_TOKEN
fi
if [[ -n "$trainer_stdio_log_path" ]]; then
  # The capped runner pre-creates this private regular file beside the guard
  # log.  A terminal Python failure must survive an interrupted shell/session;
  # otherwise a bounded run can consume its preflight budget yet leave only
  # ``child_status=1`` to diagnose.
  /usr/bin/setsid /usr/bin/env -u GX1_TRAINER_STDIO_LOG_PATH "$@" \
    >>"$trainer_stdio_log_path" 2>&1 &
else
  /usr/bin/setsid "$@" &
fi
child_pid=$!
last_heartbeat_uptime=$start_uptime

while child_process_exists; do
  /bin/sleep "$GX1_TRAINER_GPU_MONITOR_INTERVAL_SECONDS"
  read_guard_uptime
  now_uptime=$guard_uptime_seconds
  if [[ "$benchmark_claimed" == true ]] && ! benchmark_heartbeat; then
    terminate_child_group power_benchmark_authorization_lost
    child_pid=
    die "power benchmark keeper receipt or scope expired"
  fi
  stage_elapsed=$((now_uptime - stage_start_uptime))
  if [[ "$stage_name" == model_smoke ]]; then
    stage_limit=$GX1_TRAINER_MODEL_MAX_WALL_SECONDS
  else
    stage_limit=$GX1_TRAINER_MAX_WALL_SECONDS
  fi
  if (( stage_elapsed >= stage_limit )); then
    if [[ "$GX1_TRAINER_ATTENDED_STAGE_REQUIRED" == true ]]; then
      stop_reason="stage_${stage_name}_wall_clock_limit_${stage_limit}s"
    else
      stop_reason="wall_clock_limit_${stage_limit}s"
    fi
    terminate_child_group "$stop_reason"
    # Forced-stop status is already fixed. Never follow bounded termination
    # with an unbounded wait, including a leader stuck in uninterruptible I/O.
    child_pid=
    die "wall-clock limit reached during stage=$stage_name"
  fi
  if [[ "$GX1_TRAINER_ATTENDED_STAGE_REQUIRED" == true ]]; then
    if ! consume_stage_notifications; then
      terminate_child_group "$stage_notification_error"
      child_pid=
      die "invalid attended-stage notification"
    fi
  fi
  child_process_exists || break
  if [[ "$GX1_TRAINER_DEVICE" == cuda || "${GX1_NATIVE_TA_STRUCTURED_CALIBRATION:-false}" == true || "${GX1_NATIVE_FROZEN_POOL_CPU_REVIEW:-false}" == true || "${GX1_NATIVE_OOF_CPU_DATA:-false}" == true || "${GX1_NATIVE_M5_PRICE_FACT_INITIAL_REPORT:-false}" == true ]]; then
    if ! read_gpu_telemetry; then
      terminate_child_group telemetry_unavailable
      child_pid=
      die "CUDA telemetry became unavailable"
    fi
    core_temp=${telemetry_values[0]}
    memory_temp=${telemetry_values[1]}
    power_draw=${telemetry_values[2]}
    power_limit=${telemetry_values[3]}
    memory_used=${telemetry_values[4]}
    memory_observed=${telemetry_values[5]}
    record_gpu_telemetry \
      "$core_temp" "$memory_temp" "$power_draw" "$memory_used" "$memory_observed"
    record_host_telemetry
    breach=
    breach_kind=GPU
    float_gt "$power_limit" "$GX1_TRAINER_GPU_MAX_POWER_LIMIT_W" && breach=power_limit
    if [[ "$benchmark_claimed" == true || "$benchmark_preflight" == true ]] \
      && { float_gt "$benchmark_expected_power" "$power_limit" || float_gt "$power_limit" "$benchmark_expected_power"; }; then
      breach=benchmark_treatment_changed
    fi
    float_gt "$power_draw" "$GX1_TRAINER_GPU_MAX_POWER_DRAW_W" && breach=power_draw
    (( memory_used > GX1_TRAINER_GPU_MAX_MEMORY_USED_MIB )) && breach=gpu_memory_used
    float_gt "$core_temp" "$GX1_TRAINER_GPU_MAX_CORE_TEMP_C" && breach=core_temperature
    if [[ "$memory_observed" == true ]]; then
      float_gt "$memory_temp" "$GX1_TRAINER_GPU_MAX_MEMORY_TEMP_C" && breach=memory_temperature
    fi
    check_host_safety running
    if [[ -n "$host_breach" ]]; then
      breach=$host_breach
      breach_kind="host resource"
      guard_log "event=host_breach reason=$host_breach $(host_telemetry_fields)"
    fi
    if [[ -n "$breach" ]]; then
      terminate_child_group "$breach"
      child_pid=
      die "$breach_kind safety threshold breached: $breach"
    fi
  fi
  if (( now_uptime - last_heartbeat_uptime >= 30 )); then
    if [[ "$GX1_TRAINER_DEVICE" == cuda || "${GX1_NATIVE_TA_STRUCTURED_CALIBRATION:-false}" == true || "${GX1_NATIVE_FROZEN_POOL_CPU_REVIEW:-false}" == true || "${GX1_NATIVE_OOF_CPU_DATA:-false}" == true || "${GX1_NATIVE_M5_PRICE_FACT_INITIAL_REPORT:-false}" == true ]]; then
      printf '[trainer_safety_heartbeat] stage=%s stage_elapsed_seconds=%s core_temp_c=%s memory_temp_c=%s memory_observed=%s power_draw_w=%s power_limit_w=%s memory_used_mib=%s\n' \
        "$stage_name" "$stage_elapsed" "$core_temp" "$memory_temp" "$memory_observed" "$power_draw" "$power_limit" "$memory_used" >&2
      guard_log "event=heartbeat stage=$stage_name stage_elapsed_seconds=$stage_elapsed core_temp_c=$core_temp memory_temp_c=$memory_temp memory_observed=$memory_observed power_draw_w=$power_draw power_limit_w=$power_limit memory_used_mib=$memory_used $(host_telemetry_fields)"
    else
      printf '[trainer_safety_heartbeat] stage=%s stage_elapsed_seconds=%s device=cpu\n' "$stage_name" "$stage_elapsed" >&2
    fi
    last_heartbeat_uptime=$now_uptime
  fi
done

if [[ "$GX1_TRAINER_ATTENDED_STAGE_REQUIRED" == true ]]; then
  if ! consume_stage_notifications; then
    terminate_child_group "$stage_notification_error"
    child_pid=
    die "invalid attended-stage notification"
  fi
fi

set +e
wait "$child_pid"
child_status=$?
set -e
if child_group_exists; then
  terminate_child_group orphaned_descendants_after_leader_exit
  child_pid=
  die "trainer exited while its child process group was still active"
fi
child_pid=
if [[ "$GX1_TRAINER_ATTENDED_STAGE_REQUIRED" == true \
  && "$stage_name" == data_preflight ]]; then
  cleanup_stage_notification
  die "attended data preflight exited without its required model-stage marker"
fi
cleanup_stage_notification
guard_log "event=exit child_status=$child_status stage=$stage_name $(telemetry_summary_fields)"
if ! close_benchmark; then
  die "power benchmark closure request failed"
fi
benchmark_claimed=false
trap - EXIT
exit "$child_status"

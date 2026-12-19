#!/usr/bin/env bash
# Show the durable project goal, current generation, explicit terminal and CURRENT workloads.
# No historical checkpoint selection, native launch or model forward occurs.
set -euo pipefail
SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
REPO=$(git -C "$SCRIPT_DIR/.." rev-parse --show-toplevel)
[[ $# -le 1 ]] || { echo "Expected at most one argument" >&2; exit 2; }
case "${1:-}" in
  ""|--check|--verbose|--source-only) ;;
  -h|--help)
    cat <<'HELP'
Usage: scripts/gx1_handover.sh [--check|--verbose|--source-only]
  --check        Read policy, current scope, terminal, processes and source identity (default).
  --verbose      Run the same check and append CURRENT_HANDOVER.md.
  --source-only  Omit terminal and process checks. Never use for a full handover.

Read AGENTS.md and GX1_RULES.md first. Inspect source_identity_gate, current_processes,
next_run and next_action. Exit 0 alone does not authorize execution.
HELP
    exit 0 ;;
  *) echo "Unsupported handover argument: $1" >&2; exit 2 ;;
esac
for required in NEXT_RUN_POLICY.json CURRENT_HANDOVER.md docs/LEARNING_GATE.md docs/ORIGINAL_PROJECT_GOAL.md; do
  [[ -f "$REPO/$required" && -r "$REPO/$required" && -s "$REPO/$required" ]] || {
    echo "FATAL: required handover file missing, unreadable or empty: $required; no legacy fallback" >&2
    exit 78
  }
done
args=()
[[ "${1:-}" != --source-only ]] || args+=(--source-only)
/usr/bin/python3 "$SCRIPT_DIR/collect_gx1_handover_readonly.py" "${args[@]}"
[[ "${1:-}" != --verbose ]] || cat "$REPO/CURRENT_HANDOVER.md"

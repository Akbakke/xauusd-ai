#!/usr/bin/env bash
# Where does the project stand? Prints the status page, the code state, running jobs and free space. Reads only, starts nothing.
set -euo pipefail
REPO=$(git -C "$(dirname -- "${BASH_SOURCE[0]}")/.." rev-parse --show-toplevel)
[[ $# -le 1 ]] || { echo "Expected at most one argument" >&2; exit 2; }
case "${1:---check}" in
  --check|--verbose|--source-only) ;;
  -h|--help)
    cat <<'HELP'
Usage: scripts/gx1_handover.sh [--check|--verbose|--source-only]
  --check        Status page, code state, running jobs and free space (default).
  --verbose      The same, then CURRENT_HANDOVER.md.
  --source-only  Without running jobs and free space.
HELP
    exit 0 ;;
  *) echo "Unsupported handover argument: $1" >&2; exit 2 ;;
esac
cd "$REPO"
for f in STATUS.md CURRENT_HANDOVER.md GX1_RULES.md docs/PROTECTED_PATHS.md docs/ORIGINAL_PROJECT_GOAL.md; do
  [[ -f $f && -r $f && -s $f ]] || { echo "FATAL: missing, unreadable or empty: $f" >&2; exit 78; }
done
goal=$(sha256sum docs/ORIGINAL_PROJECT_GOAL.md); goal=${goal%% *}
grep -qF "$goal" STATUS.md || { echo "FATAL: docs/ORIGINAL_PROJECT_GOAL.md is not the text STATUS.md vouches for" >&2; exit 78; }
cat STATUS.md
printf '\n## Akkurat nå\n\nKode: %s, %s, %s filer endret og ikke committet\n' "$(git branch --show-current)" "$(git log -1 --format='%h %cs %s')" "$(git status --porcelain | wc -l)"
if [[ ${1:-} != --source-only ]]; then
  echo "Jobber som går:"; pgrep -af "$REPO/\.venv/bin/python|gx1_capped_run\.sh" | cut -c1-200 || echo "ingen"
  echo "Ledig plass: $(df -h --output=avail "$REPO" | tail -1 | tr -d ' ')"
fi
[[ ${1:-} != --verbose ]] || cat CURRENT_HANDOVER.md

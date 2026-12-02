#!/usr/bin/env bash
# bash cell.sh LABEL command [args...]; inherits the independently sourced env.
set -euo pipefail
LABEL="$1"
shift
[[ "$LABEL" =~ ^[a-zA-Z0-9_-]+$ ]]
test -d "$RUN/logs"
CELL_LOG="$RUN/logs/$LABEL-$(date -u +%Y%m%dT%H%M%S)-$$.log"
printf 'Running %s; full private log: %s\n' "$LABEL" "$CELL_LOG"
set +e
"$@" > "$CELL_LOG" 2>&1
STATUS=$?
set -e
if [ "$STATUS" -eq 0 ]; then
  tail -n 8 "$CELL_LOG"
  printf 'Completed %s; run evidence: %s\n' "$LABEL" "$RUN"
else
  printf 'FAILED %s (exit %s); evidence retained; run scoring/archive cells.\n' "$LABEL" "$STATUS"
  tail -n 25 "$CELL_LOG"
fi
exit "$STATUS"

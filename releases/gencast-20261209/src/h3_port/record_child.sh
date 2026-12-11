#!/bin/bash
# hipprof does not necessarily propagate the command's own exit status.
set -u
status_file=${1:?}
shift
"$@"
status=$?
printf '%s\n' "$status" > "$status_file"
exit "$status"

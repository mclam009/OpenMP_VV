#!/usr/bin/env bash

#  USAGE: ./run_test.sh [--env name val ...] <APP> [<LOG>].
#   --env name val: set environment variable name to the given value
#    <LOG>: if present then it will output of the tests in LOG.
#  Added env SOLLVE_TIMELIMIT to control the timeout value through env

#set -x #DEBUG
set -e
set -u

# Not the number of CPUs (which gave a 12-core machine a limit of 12, so that tests that ask for up to 64 threads got
# fewer and failed on assertions about the count): 64 is the most that a test asks for and then counts on (the 4.5
# task tests); tests also name 100, 500 and 1000 (4.5 taskloop) and 10000 (4.5 target teams distribute parallel for),
# and the limit keeps them from getting that many. PSTL_VV_THREAD_LIMIT sets another value.
export OMP_THREAD_LIMIT=${PSTL_VV_THREAD_LIMIT:-64}

# Providing option to set time limit through SOLLVE_TIMELIMIT env
export SOLLVE_TIMELIMIT=${SOLLVE_TIMELIMIT:-60}
OMPVV_SKIPPED_EXIT_CODE=-667

function report ()
{
  # $1= app, $2=status, $3=output
  msg="FAIL"
  if [ $2 -eq 0 ]; then
    msg="PASS"
  fi
  if [ $2 -eq 124 ]; then
    msg="FAIL: TEST HAS TIMEOUT"
  fi
  if [ $2 -eq ${OMPVV_SKIPPED_EXIT_CODE} ]; then
    msg="SKIPPED: TEST NOT RUN"
  fi
  set +u
  if [ -n "$3" ]; then
    echo "$1: $msg. exit code: $2"
    RED='\033[0;31m'
    NC='\033[0m' # No Color
    echo -e "${RED}$1:\n${3}${NC}" 1>&2
  else
    echo "$1: $msg. exit code: $2"
  fi
  set -u
}

# Consume test-specific environmental variable arguments.
# Note: In case there are none, env ignores an empty variable array.
declare -a env_data
while [[ "${1:-}" = "--env" ]]; do
  if [[ $# -lt 3 || -z "${2:-}" ]]; then
    echo 'ERROR: Expected 'name val' arguments with --env' 1>&2
    exit -1
  fi
  env_data+=("${2}=${3}")
  shift 3
done

if [ "$#" -lt "1" ]; then
  exit -1
elif [ ! -f "$1" ]; then
  RED='\033[0;31m'
  NC='\033[0m' # No Color
  set +u
  if [ -n "$3" ]; then
    echo -e "${RED}$1: Test not found${3}${NC}" 1>&2
  else
    # TODO: Check if this is the desired output.
    echo -e "${RED}$1: FAIL. Test not found.${NC}" 1>&2
  fi
  set -u
  exit -1
fi

app=$1

set +e
output=$(env ${env_data[@]+"${env_data[@]}"} timeout "$SOLLVE_TIMELIMIT" "$app" 2>&1)
status=$?
set -e

output=$(printf '%s\n' "${output}" | uniq)

if [[ $status -eq $((OMPVV_SKIPPED_EXIT_CODE & 255)) ]] &&
   grep -Eq '^\[OMPVV_RESULT: [^]]+\] Test skipped( on the (host|device))?\.$' <<<"$output"; then
  status=${OMPVV_SKIPPED_EXIT_CODE}
fi

if [ -z "${2:-}" ]; then
  report "$(basename "$app")" "$status"
else
  report "$(basename "$app")" "$status" "$output"
fi

unset report
exit $status

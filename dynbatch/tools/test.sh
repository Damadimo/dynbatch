#!/bin/sh
# Builds everything twice and runs the tests. The last line is
# ALL LAB 6 TESTS PASSED, and only if every test passed.
#
# The normal build runs all three tests. The ThreadSanitizer build runs
# test_queue and test_fail, which drive the server against the fake model
# and are where a race of ours would be. It leaves out test_correct, the one
# that runs the real model on every request, because ThreadSanitizer reports
# races inside ONNX Runtime's own thread pool that aren't ours to fix.
#
# Each test gets 20 s (the timeout in meson.build), so a deadlock is a
# failed test rather than a script that never finishes.
set -eu

cd "$(dirname "$0")/.."

FAKE_TESTS='test_queue test_fail'

log=$(mktemp)
trap 'rm -f "$log"' EXIT HUP INT TERM

if [ ! -e third_party/all-MiniLM-L6-v2.onnx ]; then
  echo 'test.sh: third_party is empty: run tools/get_model.sh first' >&2
  exit 1
fi

# Configure $1 with the options after it, unless it is already configured:
# meson refuses to set up a directory twice, and reusing it is what makes a
# second run of this script quick.
setup() {
  dir=$1
  shift
  if [ -e "$dir/build.ninja" ]; then
    meson configure "$dir" "$@" >/dev/null
  else
    meson setup "$dir" "$@" >/dev/null
  fi
}

# Build $1. meson compile writes a couple of INFO lines about choosing ninja
# to stderr; they are dropped, because otherwise they come out after this
# script's last line, and the last line is meant to be the verdict.
compile() {
  if meson compile -C "$1" >"$log" 2>&1; then
    grep -v '^INFO: ' "$log" || true
  else
    cat "$log" >&2
    echo "test.sh: $1 did not build" >&2
    exit 1
  fi
}

# meson test's own exit status is the answer: it fails if any test fails,
# crashes, or runs out of time. A failure is remembered rather than left to
# set -e, so that the rest of the tests still run and one script tells you
# everything that is broken.
failed=''
run() {
  where=$1
  shift
  echo "=== $where"
  if ! meson test -C "$@" --print-errorlogs; then
    failed="$failed
  $where"
  fi
}

echo '=== building'
setup build
compile build
# ThreadSanitizer needs its own directory: it changes how everything is
# compiled, and the instrumented binaries are no use for timings.
setup build-tsan -Db_sanitize=thread -Db_lundef=false
compile build-tsan

run 'the tests' build
# shellcheck disable=SC2086 # the test names are meant to be separate words
run 'the tests under ThreadSanitizer' build-tsan $FAKE_TESTS

if [ -n "$failed" ]; then
  echo
  printf 'FAILED:%s\n' "$failed"
  exit 1
fi
echo
echo 'ALL LAB 6 TESTS PASSED'

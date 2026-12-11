#!/bin/sh
# Walks through the demo. Each command is described, then printed, then waits
# for Enter before it runs, so the pace is yours and the TA sees what is about
# to happen before it happens.
#
#   tools/demo.sh          run it
#   DRY=1 tools/demo.sh    print the commands without running them, to rehearse
#
# xv6 isn't here: qemu takes over its terminal, so cowtest, fattest and
# usertests -q are run by hand in the other one.
set -u

cd "$(dirname "$0")/.."

bold=$(printf '\033[1m')
cyan=$(printf '\033[36m')
dim=$(printf '\033[2m')
off=$(printf '\033[0m')

# A heading, so you can see which part of the demo you are in.
banner() {
  printf '\n%s%s=== %s%s\n' "$bold" "$cyan" "$1" "$off"
}

# Say what $1 is for, print $2 as if it had been typed, wait for Enter, then
# run it. Enter is read before the command runs, so a run already under way
# can't swallow it.
step() {
  printf '\n%s  %s%s\n' "$dim" "$1" "$off"
  printf '%s$ %s%s' "$bold" "$2" "$off"
  read -r _ || exit 0
  [ "${DRY:-0}" = 1 ] || eval "$2"
}

banner 'the code is the pushed commit'
step 'the commit we are demoing' 'git -C .. log -1'
step 'nothing changed locally' 'git -C .. status'
step 'the model and ONNX Runtime are already here, so nothing downloads' \
     'tools/get_model.sh'
step 'already built' 'meson compile -C build'

banner 'the tests'
step 'both builds, every test, and the last line is the verdict' \
     'tools/test.sh'

banner 'batching on and off, with 32 clients'
step 'no batching: one sentence per call to the model' \
     'build/bench --clients 32 --max-batch 1'
step 'batching: up to 16 sentences per call, 2 ms limit' \
     'build/bench --clients 32 --max-batch 16 --max-wait-ms 2'

banner 'the same two settings, with one client'
step 'no batching' \
     'build/bench --clients 1 --max-batch 1'
step 'batching, but one client has nothing to batch with' \
     'build/bench --clients 1 --max-batch 16 --max-wait-ms 2'

banner 'changing the wait limit, still one client'
step 'no wait at all: send as soon as a request arrives' \
     'build/bench --clients 1 --max-batch 16 --max-wait-ms 0'
step 'wait up to 1 ms' \
     'build/bench --clients 1 --max-batch 16 --max-wait-ms 1'
step 'wait up to 3 ms' \
     'build/bench --clients 1 --max-batch 16 --max-wait-ms 3'
step 'wait up to 5 ms: the median follows the limit' \
     'build/bench --clients 1 --max-batch 16 --max-wait-ms 5'

banner 'the two that fail on purpose'
step '32 clients against 8 queue slots: some have to be refused' \
     'build/bench --clients 32 --max-batch 8 --queue 8'
step 'a setting out of range: usage, and a nonzero exit status' \
     'build/bench --max-batch 0; echo "exit status: $?"'

banner 'dynbatch done: xv6 is in the other terminal'

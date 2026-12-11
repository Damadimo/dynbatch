#!/bin/sh
# Runs bench across a range of loads and prints the results as Markdown
# tables. Every row is the median of three runs, taken number by number.
#
# The first table sends 1 to 64 clients to four setups on the same four
# cores: one worker with four threads and four workers with one thread each,
# both with and without batching. The second varies max_wait from 0 to 5 ms
# for one client, which waits out the whole limit on every request, and for
# 16 clients, which need the wait to fill a batch of 16. The last line says
# how many clients it takes for batching to win: from that count up to 64,
# one batched worker does more requests/s than one unbatched worker.
#
# usage: tools/sweep.sh [seconds per run]
#
# The default is 5 s and there are 120 runs, so the sweep takes about 10
# minutes. Anything else busy on the machine moves the numbers.
set -eu

cd "$(dirname "$0")/.."

seconds=${1:-5}
case $seconds in
'' | *[!0-9]*)
  echo 'usage: tools/sweep.sh [seconds per run]' >&2
  exit 1
  ;;
esac

if [ ! -e build/build.ninja ]; then
  echo 'sweep.sh: no build directory: run meson setup build first' >&2
  exit 1
fi
# Rebuild, so the numbers are for the code as it is now.
if ! out=$(meson compile -C build 2>&1); then
  printf '%s\n' "$out" >&2
  exit 1
fi

# Run bench three times with the options given and print the median of each
# number it reports, as table cells: requests/s, p50 and p95 latency in ms,
# and mean batch size.
point() {
  for run in 1 2 3; do
    build/bench --seconds "$seconds" "$@"
  done | awk '
    # bench prints: requests/s R, p50 P ms, p95 Q ms, mean batch B, refused N
    { gsub(/,/, ""); rps[NR] = $2; p50[NR] = $4; p95[NR] = $7; batch[NR] = $11 }

    function median(a, lo, hi, i) {
      lo = hi = a[1] + 0
      for (i = 2; i <= 3; i++) {
        if (a[i] + 0 < lo) lo = a[i] + 0
        if (a[i] + 0 > hi) hi = a[i] + 0
      }
      return a[1] + a[2] + a[3] - lo - hi
    }

    END {
      if (NR != 3) {
        print "sweep.sh: bench failed" > "/dev/stderr"
        exit 1
      }
      printf "%.1f | %.2f | %.2f | %.2f\n",
        median(rps), median(p50), median(p95), median(batch)
    }'
}

# Print the row for $clients clients and the setup named $1, run with the
# bench options after it, and leave its requests/s in $rps.
row() {
  name=$1
  shift
  cells=$(point --clients "$clients" "$@")
  rps=${cells%% *}
  echo "| $clients | $name | $cells |"
}

echo "sweep.sh: 120 runs of $seconds s, about $((2 * seconds)) minutes" >&2

echo '| Clients | Setup | Requests/s | p50 ms | p95 ms | Mean batch |'
echo '| ---: | --- | ---: | ---: | ---: | ---: |'
from=''
for clients in 1 2 4 8 16 32 64; do
  row '1 worker, 4 threads, unbatched' --workers 1 --threads 4 --max-batch 1
  unbatched=$rps
  row '1 worker, 4 threads, batched' --workers 1 --threads 4 --max-batch 16 --max-wait-ms 2
  batched=$rps
  row '4 workers, 1 thread, unbatched' --workers 4 --threads 1 --max-batch 1
  row '4 workers, 1 thread, batched' --workers 4 --threads 1 --max-batch 16 --max-wait-ms 2

  # A loss at a larger count means batching hadn't won yet after all.
  if awk -v b="$batched" -v u="$unbatched" 'BEGIN { exit !(b + 0 > u + 0) }'; then
    [ -n "$from" ] || from=$clients
  else
    from=''
  fi
done

echo
echo '| Clients | max_wait ms | Requests/s | p50 ms | p95 ms | Mean batch |'
echo '| ---: | ---: | ---: | ---: | ---: | ---: |'
for clients in 1 16; do
  for wait in 0 1 2 3 4 5; do
    row "$wait" --workers 1 --threads 4 --max-batch 16 --max-wait-ms "$wait"
  done
done

echo
if [ -n "$from" ]; then
  echo "Batching starts to win at $from clients: from there up to 64, one batched worker does more requests/s than one unbatched worker."
else
  echo 'Batching never starts to win: at 64 clients one batched worker still does no more requests/s than one unbatched worker.'
fi

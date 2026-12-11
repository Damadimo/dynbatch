## Lab 6

Dynamic batching for model inference. The proposal says what we planned. This
says what happened.

### Design decisions

- One mutex, `mu`, guards the queue, the `stopping` flag, and each worker's batch and busy flag. Nobody holds it while the model runs: a batch takes milliseconds, and clients have to be able to queue requests during it.
- The batcher is the only thread that takes requests off the queue or hands out batches. Once it has picked an idle worker and starts waiting for the batch to fill, that worker stays idle and the requests stay queued, because no other thread can take them.
- A batch goes out when it reaches `max_batch` or when its oldest request has waited `max_wait_ms`. Each queue slot keeps its request's arrival time, so the deadline is measured from that request. The wait is `pthread_cond_timedwait` on a condition variable set to `CLOCK_MONOTONIC`, so a change to the wall clock can't move a deadline.
- Each worker sleeps on its own condition variable, `ready`, so the batcher wakes only the worker it gave the batch to.
- Each request has its own semaphore, and the client blocks on it inside `server_submit`. A semaphore keeps its count, so if the worker posts before the client reaches `sem_wait`, the wakeup isn't lost.
- The queue is a ring with a fixed number of slots (`queue` in the config). A submit to a full queue returns `EAGAIN` at once, which tells the client to back off and keeps memory use fixed.
- `server_start` opens one model session per worker and allocates every buffer before it starts a thread, so nothing allocates while requests run.
- When the model fails, every request in that batch gets `EIO` and the worker goes back to waiting, so the next batch runs normally.
- `server_stop` sets `stopping`, answers every queued request with `ECANCELED`, wakes the batcher and every worker, and joins them. A worker in the middle of a batch finishes it first, so those clients still get their answers.
- The fake model sleeps 1 ms per call plus 0.5 ms per sentence, the same shape as the real model's cost: a fixed part per call and a smaller part per sentence. Each answer is computed from the sentence's tokens, so a test can work out what every request should get back and catch an answer that went to the wrong request.
- `server_submit` tries the lock before it waits for it and counts every failed try. That count is how we checked the lock-free queue from the proposal's alternative: about one submit in ten finds `mu` held, against a model call that takes milliseconds, so the lock doesn't limit us.
- ONNX Runtime publishes no release tarball for its C library, so
  `tools/get_model.sh` downloads the NuGet package and pulls the headers and
  our platform's shared libraries out of it with Python. The devcontainer has
  no `unzip`.
- Both downloads are pinned: a version and a SHA-256 for ONNX Runtime, and a
  git revision and a SHA-256 for the model. Each file arrives as `name.part`
  and is renamed only once its checksum passes, so an interrupted download
  can't leave something that looks finished. Anything already in
  `third_party/` is kept, which is what stops the demo waiting on 250 MB.
- `tools/tokenize.py` runs on a laptop rather than in the container, because
  the container has no `tokenizers` package. Both the script and the two files
  it writes are committed, so the data can be reproduced without one. It pins
  the tokenizer to the same model revision `get_model.sh` downloads, since
  token IDs only mean anything to the model they came from.
- The sentences are 8 to 32 tokens, deduplicated and then taken evenly across
  the book rather than the first 1,000. A sentence over `MAX_TOKENS` would
  still be a valid request, but it would no longer be the sentence sitting next
  to it in `sentences.txt`, so those are left out instead of truncated.
- A batch is one `n` by `MAX_TOKENS` tensor and one call to `Run`. Every
  sentence is padded to 32 tokens, and `attention_mask` is 0 on the padding,
  which is what keeps a short sentence's answer from depending on how much
  padding followed it. `token_type_ids` is all zeros, because these are single
  sentences and not pairs.
- The tensors are views over arrays inside `struct real`, sized for
  `MAX_BATCH` and allocated when the session opens. ONNX Runtime reads the
  inputs out of them and writes `last_hidden_state` straight back into
  `hidden`, so running a batch allocates nothing.
- Idle ONNX Runtime threads spin by default. We set
  `session.intra_op.allow_spinning` to 0 and the inter-op thread count to 1,
  because a spinning pool takes cores from the clients, the batcher and the
  other workers, and that makes every timing meaningless.
- `test_correct` compares each sentence's answer on its own against the same
  sentence inside a batch of 16, to within 1e-4, because ONNX Runtime's
  reductions are not bit identical across batch shapes. Two guards are what
  make that comparison worth anything: it fails unless the largest batch
  really did reach 16, and it fails if two consecutive sentences came back
  with the same answer, since then swapping two answers would go unnoticed.
  The comparison is written `!(d <= TOLERANCE)` so that a NaN counts as a
  mismatch rather than a pass.
- `bench` takes its latencies from the `arrive` and `done_at` timestamps the
  server fills in, not from the client's own clock either side of
  `server_submit`, so the number is the request's life inside the server. Each
  client starts at its own offset in the sentence list so they don't all send
  the same sentence at the same time.
- `sweep.sh` reports the median of three runs per point, number by number, and
  puts four setups on the same four cores: one worker with four threads, and
  four workers with one thread each, both batched and unbatched. That is the
  comparison that separates batching from plain parallelism. It also clears
  the crossover count if batching loses again at a higher client count, so the
  figure it prints is a win that holds up to 64 clients rather than one lucky
  point.

### Bugs we hit

- Under a light load every batch went to worker 0. `idleworker` always searched from worker 0, which was usually free again by the time the next batch was ready. The search now starts after the last worker it picked, and `test_workers` fails if any of four workers runs no batches.
- ThreadSanitizer reported data races inside ONNX Runtime's thread pool when `test_correct` ran under it. That code isn't ours to fix, so the sanitized build runs only `test_queue` and `test_fail`, which use the fake model.
- `tools/test.sh 2>&1 | tail -1` showed a meson `INFO` line where the verdict should be. `meson compile` writes two of them to stderr, and they came out last. The script now builds through a wrapper that drops them.
- When a build failed, `set -e` ended `tools/test.sh` without saying why. It now prints the build output and names the build that failed.
- The proposal said batching makes a lone client slower by the 2 ms wait limit. We measured about 3 ms, because the host rounds a 2 ms sleep up by about 1 ms under Docker. The proposal now says so.
- A single token ID past the end of the vocabulary made ONNX Runtime fail the
  whole `Run` call. Because the server runs a batch in one call, one bad
  request took down every innocent request batched with it, and all of those
  clients got `EIO` too. The fix was to range check every token against
  `VOCAB_SIZE` in `server_submit`, before the request is queued, so a bad
  sentence costs its own sender an `EINVAL` and costs nobody else anything.
  The fake model still accepts any ID, because `test_queue` relies on that to
  give every sentence a distinct answer. `test_fail` now checks the refusal,
  and skips that check when the model hasn't been downloaded.
- `server_start` said a server had started when a thread had failed to start.
  It read `errno` after `pthread_create`, but `pthread_create` returns the
  error and never touches `errno`, so when `errno` happened to be 0,
  `server_start` returned 0 without ever setting `*out` and the caller would
  have used an uninitialized pointer as a live server. A last read through the
  error paths found it, and an `LD_PRELOAD` shim that fails the second
  `pthread_create` proved it: `server_start` returned 0 and left `*out`
  untouched. It now returns `pthread_create`'s own error, which the same probe
  shows as `EAGAIN`. That read also turned up the condition variables of the
  workers a failed start never reaches, which were initialized and then never
  destroyed; `server_stop` now destroys every one it created.

### AI use

- Srijit used an AI assistant to help debug, to clean up code he had already written, and to understand how to structure the project.
- Adam used one to talk approaches through before writing, mostly around getting ONNX Runtime's C library into the devcontainer and working out what its C API wanted; to make sense of ONNX Runtime's error messages and narrow down which call a failure was coming from; and to think of cases worth testing. What each test actually asserts, including the two guards in `test_correct`, we decided ourselves.
- This file: the first draft came from AI reading our commit history, and we
  corrected it against the code.

### Who did what

- Srijit: the server (`server.c`, `server.h`: queue, batcher, workers, shutdown, model failures, counters), the model interface and the fake model (`model.h`, `model_fake.c`), `test_queue`, `test_fail`, `tools/test.sh`, and the proposal update after we measured.
- Adam: `tools/get_model.sh`, `tools/tokenize.py`, `data/`, `src/sentences.c`,
  `src/model.c`, `src/bench.c`, `tests/test_correct.c`, `tools/sweep.sh`, and
  the token range check in `server_submit`.

### Results

`tools/sweep.sh`, 120 runs of 5 s, every row the median of three. Run in the
devcontainer under Docker on an 8-core arm64 laptop, so the numbers are only
good against each other, not against anyone else's machine.

| Clients | Setup | Requests/s | p50 ms | p95 ms | Mean batch |
| ---: | --- | ---: | ---: | ---: | ---: |
| 1 | 1 worker, 4 threads, unbatched | 183.7 | 5.10 | 5.90 | 1.00 |
| 1 | 1 worker, 4 threads, batched | 114.1 | 8.21 | 11.12 | 1.00 |
| 1 | 4 workers, 1 thread, unbatched | 110.1 | 8.80 | 9.64 | 1.00 |
| 1 | 4 workers, 1 thread, batched | 80.8 | 11.98 | 14.60 | 1.00 |
| 2 | 1 worker, 4 threads, unbatched | 183.4 | 10.33 | 13.55 | 1.00 |
| 2 | 1 worker, 4 threads, batched | 170.8 | 11.12 | 14.15 | 2.00 |
| 2 | 4 workers, 1 thread, unbatched | 214.3 | 8.92 | 11.34 | 1.00 |
| 2 | 4 workers, 1 thread, batched | 92.0 | 20.60 | 29.78 | 2.00 |
| 4 | 1 worker, 4 threads, unbatched | 175.8 | 21.11 | 33.26 | 1.00 |
| 4 | 1 worker, 4 threads, batched | 226.1 | 16.94 | 20.00 | 4.00 |
| 4 | 4 workers, 1 thread, unbatched | 399.3 | 9.64 | 10.77 | 1.00 |
| 4 | 4 workers, 1 thread, batched | 103.7 | 37.67 | 41.57 | 4.00 |
| 8 | 1 worker, 4 threads, unbatched | 186.4 | 40.82 | 60.68 | 1.00 |
| 8 | 1 worker, 4 threads, batched | 295.4 | 26.16 | 30.10 | 8.00 |
| 8 | 4 workers, 1 thread, unbatched | 417.6 | 18.38 | 21.48 | 1.00 |
| 8 | 4 workers, 1 thread, batched | 109.2 | 71.47 | 86.96 | 8.00 |
| 16 | 1 worker, 4 threads, unbatched | 191.8 | 81.25 | 102.61 | 1.00 |
| 16 | 1 worker, 4 threads, batched | 364.5 | 41.35 | 66.03 | 16.00 |
| 16 | 4 workers, 1 thread, unbatched | 415.9 | 36.59 | 52.25 | 1.00 |
| 16 | 4 workers, 1 thread, batched | 112.6 | 136.59 | 159.92 | 16.00 |
| 32 | 1 worker, 4 threads, unbatched | 187.6 | 163.96 | 196.78 | 1.00 |
| 32 | 1 worker, 4 threads, batched | 376.1 | 82.05 | 105.64 | 16.00 |
| 32 | 4 workers, 1 thread, unbatched | 431.3 | 72.12 | 92.74 | 1.00 |
| 32 | 4 workers, 1 thread, batched | 223.8 | 137.02 | 158.25 | 16.00 |
| 64 | 1 worker, 4 threads, unbatched | 181.2 | 354.61 | 385.95 | 1.00 |
| 64 | 1 worker, 4 threads, batched | 336.3 | 182.78 | 222.43 | 16.00 |
| 64 | 4 workers, 1 thread, unbatched | 392.8 | 155.78 | 190.60 | 1.00 |
| 64 | 4 workers, 1 thread, batched | 401.8 | 151.26 | 187.36 | 15.99 |

| Clients | max_wait ms | Requests/s | p50 ms | p95 ms | Mean batch |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 0 | 150.9 | 6.07 | 9.22 | 1.00 |
| 1 | 1 | 130.7 | 7.03 | 10.62 | 1.00 |
| 1 | 2 | 100.8 | 9.11 | 14.41 | 1.00 |
| 1 | 3 | 101.2 | 9.70 | 11.99 | 1.00 |
| 1 | 4 | 77.4 | 11.90 | 19.99 | 1.00 |
| 1 | 5 | 79.5 | 12.05 | 14.79 | 1.00 |
| 16 | 0 | 365.2 | 41.86 | 56.39 | 16.00 |
| 16 | 1 | 350.1 | 42.68 | 66.09 | 16.00 |
| 16 | 2 | 342.0 | 43.15 | 67.53 | 16.00 |
| 16 | 3 | 342.0 | 44.26 | 68.58 | 16.00 |
| 16 | 4 | 326.8 | 44.90 | 69.87 | 16.00 |
| 16 | 5 | 330.7 | 44.16 | 71.31 | 16.00 |

Batching starts to win at 4 clients: from there up to 64, one batched worker
does more requests/s than one unbatched worker. Below that it loses, which is
the point the proposal makes about a lone client paying the whole wait.

What the tables say beyond that:

- Batching is a way of using threads, not of saving work. One worker on four
  threads goes from 188 to 376 requests/s when it batches, because four
  threads can't be kept busy by a single 32-token sentence.
- Four unbatched workers of one thread each, on the same four cores, beat that
  batched worker nearly everywhere: 431 against 376 at 32 clients. If you have
  cores to spare, handing each core a whole sentence beats making four cores
  cooperate on one batch.
- A batch that is too big starves workers. Four workers batching 16 need 64
  clients in flight before all four can fill a batch, which is why that row
  sits at 224 requests/s with 32 clients and jumps to 402 with 64. With 32
  clients only two workers had work at any moment.
- `max_wait` costs almost nothing once there is a queue: at 16 clients, 0 to
  5 ms moves throughput from 365 to 331 and the batch is full either way. At
  1 client it costs about a millisecond of latency per millisecond of limit,
  plus the millisecond the host adds to every sleep.

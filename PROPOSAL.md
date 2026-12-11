# Lab 6: Dynamic Batching for Model Inference

## Partners

- Adam Abdalla, abdal213
- Srijit Iyer, iyersrij

Practical section: PRA0102

## The Problem

We're building a model server in C for Linux, where client threads submit sentences and a batcher thread decides when to group the waiting ones into a single call to the model. That decision is a scheduling problem: a bigger batch finishes more requests per second, but every request in it waits for the slowest one to arrive, so batching wins under load and loses when a client is alone. The server is a producer-consumer queue with a mutex, condition variables and semaphores; the model (all-MiniLM-L6-v2, through ONNX Runtime) is an opaque workload we don't change.

## Done Means

In the course devcontainer, from a fresh clone. `get_model.sh` fetches the model and ONNX Runtime once, and does nothing when they're already there, so the demo doesn't wait on a download:

```
$ cd dynbatch && tools/get_model.sh
$ meson setup build && meson compile -C build
$ tools/test.sh                          # last line: ALL LAB 6 TESTS PASSED
$ build/bench --clients 32 --max-batch 1                    # A
$ build/bench --clients 32 --max-batch 16 --max-wait-ms 2   # B
$ build/bench --clients 1  --max-batch 1                    # C
$ build/bench --clients 1  --max-batch 16 --max-wait-ms 2   # D
```

Each run sends sentences from `--clients` threads for 10 s, then prints requests per second, median and 95th-percentile latency, average batch size, and refused requests.

- With 32 clients, batching helps: B's average batch size is above 1, and B does more requests per second than A.
- With 1 client, batching hurts: D's median latency is higher than C's by the 2 ms wait limit, plus however much the host rounds a 2 ms sleep up by. Under Docker on a laptop that rounding is about 1 ms, so the gap we see is about 3 ms. Running D again with `--max-wait-ms 0`, `1`, `3` and `5` walks the median up with the limit, which is what shows the deadline is the thing a lone client is paying for.

Two runs fail on purpose. `build/bench --clients 32 --max-batch 8 --queue 8` prints a nonzero refused count, because the queue is too small for 32 clients. `build/bench --max-batch 0` prints a usage message and exits with status 1.

## Design

All of the code is new, in a `dynbatch/` directory built with meson. No existing file changes. `server.c` has the queue, batcher and workers, `model.c` calls ONNX Runtime (a C library that runs a trained model on a whole batch in one call), and `bench.c` is the benchmark.

```
clients ---> queue ---> batcher ---> worker ---> model
   ^                                   |
   +---------- answer, sem_post -------+
```

A client calls `server_submit`, which queues its request, signals the batcher, and waits on the request's semaphore. The batcher sleeps until a request is queued and a worker is idle, then waits until `max_batch` requests are queued or the oldest has waited `max_wait`, whichever comes first, and hands that worker up to `max_batch` of them. The worker runs the model once on the batch, copies each answer into its request, posts each semaphore, and reports itself idle.

```c
struct request {
    int64_t ids[32]; int len;   // the sentence, as tokens
    float emb[384];             // the answer
    int err;                    // 0, EIO or ECANCELED
    sem_t done;                 // worker posts, client waits
};
```

`struct server` has one mutex, `mu`, guarding a fixed-size queue, a `stopping` flag, and each worker's batch and busy flag; the batcher sleeps on a condition variable and each worker on its own. Each queue slot holds its request's arrival time, so the deadline is measured from the oldest request waiting rather than from the moment the batcher looked. Every worker opens its own model session and the batcher hands batches out round-robin, so one worker can't take them all. `server_getstats` returns the counters a test or `bench` reports: requests completed, batches run, the largest batch, refusals, batches per worker, and how often `mu` was found held. `bench --fake-model` runs the whole server against a stand-in that only sleeps, which is how we time the server without the model in the way.

| Function | What it does | Errors |
| --- | --- | --- |
| `server_start(s, cfg)` | Opens a model per worker, allocates the buffers, starts the threads. | `EINVAL`: `max_batch` not in 1 to 64, `max_wait` not in 0 to 1 s, `queue` or `threads` under 1, `workers` not in 1 to 8. `ENOENT`: no model file. `EIO`: ONNX Runtime can't load it. `ENOMEM`. Whatever `pthread_create` reports when a thread can't start, which is `EAGAIN` when the process is out of them. |
| `server_submit(s, r)` | Queues `r`, blocks until its answer is ready. | `EINVAL`: bad token. `EAGAIN`: queue full. `ECANCELED`: server stopped. `EIO`: model failed. |
| `server_stop(s)` | Cancels queued requests, finishes running batches, joins the threads. | none |

## What Can Go Wrong

| Problem | What we do |
| --- | --- |
| A wakeup is lost or comes early: a request arrives as the batcher goes to sleep, a worker posts before its client waits, or a timed wait returns early. | The batcher checks the queue holding `mu`, and `pthread_cond_wait` releases `mu` and sleeps in one step. A semaphore keeps its count, so a late `sem_wait` returns at once. Every wakeup re-checks the count, the deadline and `stopping`, and deadlines use `CLOCK_MONOTONIC`. |
| The queue is full. | `server_submit` returns `EAGAIN`, and `bench` counts it as refused. Buffers are allocated up front, so no request calls `malloc`. |
| The server stops midway. | Queued requests get `ECANCELED`, running batches finish, and all threads are joined. A failed model run gives its batch `EIO`. |
| Bad arguments. | Every limit in the function table is checked. `bench` prints its usage and exits with status 1. |

## An Alternative

We considered a lock-free queue, added to with compare-and-swap and checked by the batcher in a loop. Submitting would never block, but the batcher still has to sleep until a batch fills or a deadline passes, and spinning for that takes a core from the model while sleeping needs a condition variable and mutex anyway. So we counted instead: `server_submit` tries the lock before it waits for it, and a failed try is a client that arrived while another thread held the queue. In `test_fail`, with 32 clients against a queue of 8, that happens on about one submit in ten, and the model call it is competing with takes milliseconds. The lock isn't what limits us, so the lock-free queue would buy nothing.

## Testing

`tools/test.sh` builds the code normally and with ThreadSanitizer, runs the tests with a 20 s timeout so a hang counts as a failure, and prints `ALL LAB 6 TESTS PASSED` if they all pass. The sanitized build runs `test_queue` and `test_fail`, which drive the server against the fake model and are where a race of ours would be. It leaves `test_correct` out, since ThreadSanitizer reports races inside ONNX Runtime's own thread pool that we can't do anything about.

1. `test_queue`: against a fake model whose answer comes from its input, 64 clients send 100 requests each. Every request gets its own answer exactly once, no batch is over `max_batch`, and with one client and a 5 ms `max_wait` no request leaves early.
2. `test_correct`: 200 sentences through the real model one at a time, then in batches of 16, matching to within 1e-4, which catches an answer copied into the wrong request.
3. `test_fail`: `max_batch` 0 or 65 and a bad token give `EINVAL`; a queue of 8 with 32 clients gives some `EAGAIN`, and the count the server kept matches the one the clients saw; a model told to fail gives its whole batch `EIO` and the server answers the next request normally; `server_stop` with 32 clients waiting gives each 0 or `ECANCELED`, and every thread exits within 1 s; and with four workers, all four run batches.

We measure with `tools/sweep.sh`, which runs `bench` with 1 to 64 clients, with and without batching, and with `max_wait` from 0 to 5 ms. The result is the number of clients at which batching starts to win, which on our laptop is 4: below that a client is better off unbatched. With 32 clients, one worker on four threads does 376 sentences/s in batches of 16 against 188 one at a time, and the reason is thread use: four threads are only 1.7 times one thread on a single sentence, but 3.2 times on a batch of 16. We also compare against four unbatched workers of one thread each, on the same four cores: those do 431/s, which beats the batched worker, and batching them drops them to 224/s, because a sentence is padded to 32 tokens whichever way it runs, so a one-thread batch saves only the fixed cost of the call. Batching earns its keep when a request can't fill the threads it already has, not whenever there is a queue. The tables behind these numbers are in NOTES.md.

Baseline: we start from the starter and don't copy Lab 3's files in, since this project doesn't change xv6. On it, `usertests -q` passes, `cowtest` fails (no Lab 3 code) and `fattest` fails (it needs Lab 5). All three will give the same results at the demo.

## Fallback

This is a medium project (about 15 to 20 hours for the two of us), so a fallback isn't required. If we're behind on Friday, November 27, we demo Done Means against the fake model with one worker, which still shows the batcher and its deadline, and drop the sweep and the four-worker comparison.

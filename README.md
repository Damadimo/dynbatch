# dynbatch

A model server in C and pthreads that groups waiting requests into one call to the model. Client threads submit sentences, and the server returns an embedding for each one from [all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2), run through the ONNX Runtime C API.

Batching is a tradeoff: a bigger batch finishes more requests per second, but early requests wait for it to fill. dynbatch makes that tradeoff with two settings, a batch size and a wait limit, and includes the benchmarks that show when it pays off. With 32 clients, batching takes one worker from 290 to 486 requests per second.

## How it works

```
clients ---> queue ---> batcher ---> worker ---> model
   ^                                   |
   +---------- answer, sem_post -------+
```

- **Clients** call `server_submit`, which queues the request and blocks on the request's own semaphore. A full queue returns `EAGAIN` at once.
- **The batcher** sends a batch when it reaches `max_batch`, or when its oldest request has waited `max_wait_ms`. Deadlines use `CLOCK_MONOTONIC`.
- **Workers** each have their own model session and condition variable. No lock is held while the model runs, so clients can keep queueing.
- **Failures stay contained.** A failed model call gives only its own batch `EIO`. Stopping the server cancels queued requests, finishes running batches and joins every thread.

## Results

Requests per second, by number of clients. Batched runs use `max_batch` 16 and a 2 ms wait limit.

| Setup | 1 | 2 | 4 | 8 | 16 | 32 | 64 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 worker, 4 threads, unbatched | 292 | 293 | 292 | 291 | 282 | 290 | 293 |
| 1 worker, 4 threads, batched | 137 | 245 | 337 | 402 | 483 | 486 | 487 |
| 4 workers, 1 thread, unbatched | 149 | 294 | 541 | 534 | 535 | 536 | 536 |
| 4 workers, 1 thread, batched | 108 | 125 | 138 | 143 | 152 | 295 | 530 |

- **Batching wins from 4 clients up.** At 32 clients, one worker goes from 290 to 486 requests/s (1.7x), and median latency drops from 109 ms to 66 ms.
- **It hurts a lone client.** The batch never fills, so every request waits out the limit, and the median rises from 3.4 ms to 7.3 ms.
- **The gain comes from keeping threads busy.** Four threads run one sentence 2x faster than one thread does, but a batch of 16 runs 3.2x faster.
- **Four unbatched one-thread workers beat one batched worker** from 4 clients up: 536 against 486 requests/s at 32 clients, using the same four model threads.
- **The wait limit matters only under light load.** Raising it from 0 to 5 ms takes a lone client's median from 3.5 ms to 10.8 ms. With 16 clients, throughput changes by less than 4%.

Each number is the median of three 5-second runs from `tools/sweep.sh`, in a 6-CPU Linux container on an Apple M5 Pro laptop. Other machines will give different numbers.

## Build and run

You need Linux on x86-64 or arm64. On a Mac, use a Linux container such as `debian:trixie`. On Debian, as root:

```sh
apt install build-essential meson curl git python3
```

Then:

```sh
git clone https://github.com/Damadimo/dynbatch && cd dynbatch
tools/get_model.sh                        # downloads ONNX Runtime and the model once
meson setup build && meson compile -C build
tools/test.sh                             # runs the tests, also under ThreadSanitizer
build/bench --clients 32 --max-batch 16 --max-wait-ms 2
```

`build/bench` with a bad option prints every option. `tools/sweep.sh` reruns the measurements above in about 10 minutes.

If the ThreadSanitizer tests exit with status 66, run `sudo sysctl -w vm.mmap_rnd_bits=28` on the Linux host and try again.

## Tests

- `test_queue`: 64 clients send 100 requests each, and each gets its own answer. No batch is over the limit, and a lone request waits out its deadline.
- `test_correct`: 200 sentences give the same embeddings batched as they do alone, to within 1e-4.
- `test_fail`: bad arguments, a full queue, a failing model, and stopping with clients still waiting.

## Credits

Built by Adam Abdalla and Srijit Iyer.

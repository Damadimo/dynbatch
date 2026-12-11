// dynbatch: a model server that groups the requests waiting for it into
// one call to the model.
//
// Client threads call server_submit, which queues a request and blocks on
// the request's own semaphore. A batcher thread takes requests off the
// queue, either when it has max_batch of them or when the oldest has
// waited max_wait_ms, and hands them to an idle worker. A worker runs the
// model once on the whole batch and posts each request's semaphore.

#ifndef SERVER_H
#define SERVER_H

#include <pthread.h>
#include <semaphore.h>
#include <stdint.h>
#include <time.h>

#define MAX_TOKENS  32    // tokens in one sentence
#define EMB_DIM     384   // numbers in one answer (all-MiniLM-L6-v2)
#define VOCAB_SIZE  30522 // tokens the model knows, so an ID is 0 to 30521
#define MAX_BATCH   64    // the largest batch the server accepts
#define MAX_WORKERS 8     // the most model sessions it will run

// One sentence, and the answer to it. The caller owns the memory and fills
// in ids and len; everything else belongs to the server until submit
// returns.
struct request {
  int64_t ids[MAX_TOKENS]; // the sentence, as tokens
  int len;                 // tokens in it, 1 to MAX_TOKENS
  float emb[EMB_DIM];      // the answer
  int err;                 // 0, EIO, or ECANCELED

  sem_t done;                            // the worker posts, the client waits
  struct timespec arrive, dispatch, done_at; // for bench's latencies
};

struct server_config {
  int max_batch;   // requests in one call to the model, 1 to MAX_BATCH
  int max_wait_ms; // how long the oldest request waits, 0 to 1000
  int queue;       // requests that can be waiting at once
  int workers;     // model sessions running batches, 1 to MAX_WORKERS
  int threads;     // threads inside each model session
  int fake_model;  // run the fake model instead of ONNX Runtime
};

// What the server has done so far. bench and the tests read these rather
// than timing the model, since a count is the same on every machine.
struct server_stats {
  uint64_t completed;  // requests answered
  uint64_t batches;    // calls to the model
  uint64_t batched;    // requests in them, so batched / batches is the mean
  uint64_t refused;    // submits that got EAGAIN
  uint32_t max_batch;  // the largest batch actually run
  uint64_t lock_held;  // times a client found mu already held
  uint64_t worker_batches[MAX_WORKERS]; // batches each worker ran
};

struct server;

// Start the threads and open a model for each worker. On success returns 0
// and sets *out; on failure returns an errno and leaves *out alone: EINVAL
// for a config out of range, ENOENT when the model isn't there, EIO when it
// can't be loaded, ENOMEM, or whatever pthread_create reports when a thread
// can't be started, which is EAGAIN when the process is out of them.
int server_start(struct server **out, const struct server_config *cfg);

// Queue a request and wait for its answer. Returns 0, or an errno: EINVAL
// for a sentence that isn't 1 to MAX_TOKENS tokens or has a token the model
// doesn't know, EAGAIN when the queue is full, ECANCELED when the server is
// stopping, EIO when the model failed.
int server_submit(struct server *s, struct request *r);

// Cancel what's queued, let running batches finish, join every thread, and
// free the server. A client already waiting inside server_submit gets
// ECANCELED and returns, but no new submit may start once this is called:
// the server is gone when it returns.
void server_stop(struct server *s);

void server_getstats(struct server *s, struct server_stats *out);

// Fill in a request's sentence. Tokens past len are zeroed, so a request
// can be reused.
void request_set(struct request *r, const int64_t *ids, int len);

#endif

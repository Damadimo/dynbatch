// Everything the server is supposed to refuse or survive: a config out of
// range, a sentence that isn't one, a full queue, a model that fails, and
// a stop with clients still waiting.

#include "model.h"
#include "server.h"

#include <errno.h>
#include <pthread.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define CLIENTS 32

static int failed;
static pthread_mutex_t failmu = PTHREAD_MUTEX_INITIALIZER;

static void
fail(const char *fmt, ...)
{
  va_list ap;

  pthread_mutex_lock(&failmu);
  failed = 1;
  va_start(ap, fmt);
  vfprintf(stderr, fmt, ap);
  va_end(ap);
  fprintf(stderr, "\n");
  pthread_mutex_unlock(&failmu);
}

static double
ms_since(const struct timespec *t0)
{
  struct timespec now;

  clock_gettime(CLOCK_MONOTONIC, &now);
  return (double)(now.tv_sec - t0->tv_sec) * 1000.0 +
         (double)(now.tv_nsec - t0->tv_nsec) / 1000000.0;
}

static void
sleep_ms(int ms)
{
  struct timespec ts = {ms / 1000, (long)(ms % 1000) * 1000000L};

  while (nanosleep(&ts, &ts) == -1 && errno == EINTR)
    ;
}

static struct server_config
goodconfig(void)
{
  struct server_config cfg = {
    .max_batch = 8,
    .max_wait_ms = 2,
    .queue = 32,
    .workers = 1,
    .threads = 1,
    .fake_model = 1,
  };

  return cfg;
}

// A config the server must refuse, with nothing started.
static void
badstart(const char *what, struct server_config cfg)
{
  struct server *s = NULL;
  int err = server_start(&s, &cfg);

  if (err != EINVAL)
    fail("%s gave %s, expected EINVAL", what, strerror(err));
  if (err == 0)
    server_stop(s);
}

static void
test_config(void)
{
  struct server_config cfg;
  int err;

  // Nowhere to put the server. Worth its own case because the check short
  // circuits before anything has looked at the config, so this is the one
  // path through server_start that never reaches checkconfig.
  cfg = goodconfig();
  if ((err = server_start(NULL, &cfg)) != EINVAL)
    fail("server_start with no out pointer gave %s, expected EINVAL",
         strerror(err));

  cfg = goodconfig();
  cfg.max_batch = 0;
  badstart("max_batch 0", cfg);
  cfg = goodconfig();
  cfg.max_batch = MAX_BATCH + 1;
  badstart("max_batch 65", cfg);
  cfg = goodconfig();
  cfg.max_wait_ms = -1;
  badstart("max_wait_ms -1", cfg);
  cfg = goodconfig();
  cfg.max_wait_ms = 1001;
  badstart("max_wait_ms 1001", cfg);
  cfg = goodconfig();
  cfg.queue = 0;
  badstart("a queue of 0", cfg);
  cfg = goodconfig();
  cfg.workers = 0;
  badstart("0 workers", cfg);
  cfg = goodconfig();
  cfg.workers = MAX_WORKERS + 1;
  badstart("too many workers", cfg);

  // The real model: either it opens, or it says why it can't. It must not
  // pretend to work.
  struct server *s = NULL;

  cfg = goodconfig();
  cfg.fake_model = 0;
  err = server_start(&s, &cfg);

  if (err == 0)
    server_stop(s); // the model is downloaded
  else if (err != ENOENT)
    fail("the real model gave %s, expected ENOENT", strerror(err));
}

static void
test_badsentence(void)
{
  struct server_config cfg = goodconfig();
  struct server *s;
  struct request r;
  int64_t ids[MAX_TOKENS] = {7, 8, 9};
  int err;

  if ((err = server_start(&s, &cfg)) != 0) {
    fail("server_start failed with %s", strerror(err));
    return;
  }
  request_set(&r, ids, 3);
  r.len = 0;
  if ((err = server_submit(s, &r)) != EINVAL)
    fail("a sentence of no tokens gave %s, expected EINVAL", strerror(err));
  request_set(&r, ids, 3);
  r.len = MAX_TOKENS + 1;
  if ((err = server_submit(s, &r)) != EINVAL)
    fail("%d tokens gave %s, expected EINVAL", MAX_TOKENS + 1, strerror(err));
  request_set(&r, ids, 3);
  r.ids[2] = -5;
  if ((err = server_submit(s, &r)) != EINVAL)
    fail("a negative token gave %s, expected EINVAL", strerror(err));
  if ((err = server_submit(s, NULL)) != EINVAL)
    fail("a null request gave %s, expected EINVAL", strerror(err));

  // A good one still works afterwards: a refusal doesn't break the server.
  request_set(&r, ids, 3);
  if ((err = server_submit(s, &r)) != 0)
    fail("a good request after the bad ones gave %s", strerror(err));
  server_stop(s);

  // The real model knows only VOCAB_SIZE tokens. Skipped when it isn't
  // downloaded. Only the refusal is checked, which never runs the model:
  // running it is test_correct's job, and under ThreadSanitizer it would
  // report ONNX Runtime's own races.
  cfg.fake_model = 0;
  if (server_start(&s, &cfg) == 0) {
    request_set(&r, ids, 3);
    r.ids[2] = VOCAB_SIZE;
    if ((err = server_submit(s, &r)) != EINVAL)
      fail("token %d gave %s, expected EINVAL", VOCAB_SIZE, strerror(err));
    server_stop(s);
  }
}

// More clients than the queue can hold: some of them must be turned away
// rather than queued or dropped.
struct fullarg {
  struct server *s;
  int refused;
  int other;
};

static void *
full_client(void *arg)
{
  struct fullarg *a = arg;

  for (int k = 0; k < 20; k++) {
    struct request r;
    int64_t ids[4] = {1, 2, 3, 4};
    int err;

    request_set(&r, ids, 4);
    err = server_submit(a->s, &r);
    if (err == EAGAIN) {
      a->refused++;
      sleep_ms(1);
    } else if (err != 0) {
      a->other++;
    }
  }
  return NULL;
}

static void
test_queuefull(void)
{
  struct server_config cfg = goodconfig();
  struct server *s;
  pthread_t th[CLIENTS];
  struct fullarg args[CLIENTS];
  struct server_stats st;
  int refused = 0, other = 0, err;

  cfg.queue = 8; // 32 clients, room for 8
  if ((err = server_start(&s, &cfg)) != 0) {
    fail("server_start failed with %s", strerror(err));
    return;
  }
  for (int i = 0; i < CLIENTS; i++) {
    args[i] = (struct fullarg){.s = s};
    if (pthread_create(&th[i], NULL, full_client, &args[i]) != 0) {
      fail("pthread_create failed");
      return;
    }
  }
  for (int i = 0; i < CLIENTS; i++) {
    pthread_join(th[i], NULL);
    refused += args[i].refused;
    other += args[i].other;
  }
  server_getstats(s, &st);
  if (refused == 0)
    fail("a queue of 8 with %d clients refused nothing", CLIENTS);
  if (other != 0)
    fail("%d submits failed with something other than EAGAIN", other);
  if (st.refused != (uint64_t)refused)
    fail("the server counted %llu refusals, the clients saw %d",
         (unsigned long long)st.refused, refused);
  printf("  %d refused, lock found held %llu times\n", refused,
         (unsigned long long)st.lock_held);
  server_stop(s);
}

// A model that fails gives its whole batch EIO, and the server keeps going
// once it works again.
static void
test_modelfails(void)
{
  struct server_config cfg = goodconfig();
  struct server *s;
  struct request r;
  int64_t ids[3] = {4, 5, 6};
  int err;

  if ((err = server_start(&s, &cfg)) != 0) {
    fail("server_start failed with %s", strerror(err));
    return;
  }
  model_fake_setfail(1);
  request_set(&r, ids, 3);
  if ((err = server_submit(s, &r)) != EIO)
    fail("a failed model run gave %s, expected EIO", strerror(err));
  model_fake_setfail(0);
  request_set(&r, ids, 3);
  if ((err = server_submit(s, &r)) != 0)
    fail("the server didn't recover after a failed run: %s", strerror(err));
  server_stop(s);
}

// Stopping with clients waiting: each one is answered or cancelled, and
// nobody is left blocked.
static struct server *stopping_server;
static int stop_results[CLIENTS];

static void *
stop_client(void *arg)
{
  int i = (int)(long)arg;
  struct request r;
  int64_t ids[2] = {11, 12};

  request_set(&r, ids, 2);
  stop_results[i] = server_submit(stopping_server, &r);
  return NULL;
}

static void
test_stop(void)
{
  struct server_config cfg = goodconfig();
  pthread_t th[CLIENTS];
  struct timespec t0;
  double ms;
  int err;

  // A batch big enough to hold everyone and a long wait, so all 32 are
  // still sitting in the queue when the stop comes.
  cfg.max_batch = MAX_BATCH;
  cfg.max_wait_ms = 500;
  cfg.queue = CLIENTS;
  if ((err = server_start(&stopping_server, &cfg)) != 0) {
    fail("server_start failed with %s", strerror(err));
    return;
  }
  for (long i = 0; i < CLIENTS; i++) {
    if (pthread_create(&th[i], NULL, stop_client, (void *)i) != 0) {
      fail("pthread_create failed");
      return;
    }
  }
  sleep_ms(50); // let them all reach the queue

  clock_gettime(CLOCK_MONOTONIC, &t0);
  server_stop(stopping_server);
  for (int i = 0; i < CLIENTS; i++)
    pthread_join(th[i], NULL);
  ms = ms_since(&t0);

  for (int i = 0; i < CLIENTS; i++) {
    if (stop_results[i] != 0 && stop_results[i] != ECANCELED)
      fail("client %d got %s, expected 0 or ECANCELED", i,
           strerror(stop_results[i]));
  }
  if (ms > 1000.0)
    fail("stopping with %d clients waiting took %.0f ms, over 1 s", CLIENTS,
         ms);
  printf("  stopped with %d clients waiting in %.0f ms\n", CLIENTS, ms);
}

// Several workers, each with its own model session: every one of them runs
// batches, rather than the first taking them all.
static void *
busy_client(void *arg)
{
  struct server *s = arg;

  for (int k = 0; k < 40; k++) {
    struct request r;
    int64_t ids[3] = {21, 22, 23};
    int err;

    request_set(&r, ids, 3);
    while ((err = server_submit(s, &r)) == EAGAIN)
      sleep_ms(1);
    if (err != 0) {
      fail("submit failed with %s", strerror(err));
      return NULL;
    }
  }
  return NULL;
}

static void
test_workers(void)
{
  struct server_config cfg = goodconfig();
  struct server *s;
  pthread_t th[CLIENTS];
  struct server_stats st;
  int err;

  cfg.workers = 4;
  cfg.max_batch = 4;
  cfg.queue = 64;
  if ((err = server_start(&s, &cfg)) != 0) {
    fail("server_start failed with %s", strerror(err));
    return;
  }
  for (int i = 0; i < CLIENTS; i++) {
    if (pthread_create(&th[i], NULL, busy_client, s) != 0) {
      fail("pthread_create failed");
      return;
    }
  }
  for (int i = 0; i < CLIENTS; i++)
    pthread_join(th[i], NULL);

  server_getstats(s, &st);
  for (int i = 0; i < cfg.workers; i++) {
    if (st.worker_batches[i] == 0)
      fail("worker %d ran no batches: the batcher isn't spreading them", i);
  }
  printf("  batches per worker: %llu %llu %llu %llu\n",
         (unsigned long long)st.worker_batches[0],
         (unsigned long long)st.worker_batches[1],
         (unsigned long long)st.worker_batches[2],
         (unsigned long long)st.worker_batches[3]);
  server_stop(s);
}

int
main(void)
{
  test_config();
  test_badsentence();
  test_queuefull();
  test_modelfails();
  test_stop();
  test_workers();
  if (failed) {
    printf("test_fail: FAILED\n");
    return 1;
  }
  printf("test_fail: ok\n");
  return 0;
}

// The queue, the batcher and a worker, against the fake model.
//
// Checks three things: every request gets its own answer and gets it
// exactly once, no batch is bigger than max_batch, and a request that is
// alone waits out max_wait before it comes back.

#include "model.h"
#include "server.h"

#include <errno.h>
#include <pthread.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define CLIENTS    64
#define PER_CLIENT 100
#define MAXB       16
#define WAIT_MS    5

static struct server *server;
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

// A sentence nothing else will send: the client's id and the request's
// number are in every token.
static int
sentence(int64_t *ids, int client, int k)
{
  int len = 1 + k % 8;

  for (int i = 0; i < len; i++)
    ids[i] = (int64_t)client * 1000000 + (int64_t)k * 100 + i;
  return len;
}

static void *
client_main(void *arg)
{
  int client = (int)(long)arg;

  for (int k = 0; k < PER_CLIENT; k++) {
    struct request r;
    int64_t ids[MAX_TOKENS];
    int len = sentence(ids, client, k);
    int err;

    request_set(&r, ids, len);
    while ((err = server_submit(server, &r)) == EAGAIN)
      sleep_ms(1);
    if (err != 0) {
      fail("client %d request %d: submit failed with %s", client, k,
           strerror(err));
      return NULL;
    }
    // The fake model's answer is a function of the sentence, so this
    // catches an answer that was copied into the wrong request.
    for (int j = 0; j < EMB_DIM; j++) {
      float want = model_fake_answer(ids, len, j);

      if (r.emb[j] != want) {
        fail("client %d request %d: emb[%d] is %f, expected %f", client, k, j,
             (double)r.emb[j], (double)want);
        return NULL;
      }
    }
  }
  return NULL;
}

// 64 clients at once: every answer is the right one, and no batch is over
// the limit.
static void
test_load(void)
{
  struct server_config cfg = {
    .max_batch = MAXB,
    .max_wait_ms = 2,
    .queue = 128,
    .workers = 1,
    .threads = 1,
    .fake_model = 1,
  };
  pthread_t th[CLIENTS];
  struct server_stats st;
  int err;

  if ((err = server_start(&server, &cfg)) != 0) {
    fail("server_start failed with %s", strerror(err));
    return;
  }
  for (long i = 0; i < CLIENTS; i++) {
    if (pthread_create(&th[i], NULL, client_main, (void *)i) != 0) {
      fail("pthread_create failed");
      return;
    }
  }
  for (int i = 0; i < CLIENTS; i++)
    pthread_join(th[i], NULL);

  server_getstats(server, &st);
  if (st.completed != (uint64_t)CLIENTS * PER_CLIENT)
    fail("the server answered %llu requests, expected %d",
         (unsigned long long)st.completed, CLIENTS * PER_CLIENT);
  if (st.max_batch > MAXB)
    fail("a batch held %u requests, over the limit of %d", st.max_batch, MAXB);
  if (st.batches == 0)
    fail("the server ran no batches at all");
  else {
    double mean = (double)st.batched / (double)st.batches;

    // With 64 clients and a model that takes milliseconds, requests must
    // pile up: a mean of 1 would mean the batcher never grouped anything.
    if (mean <= 1.0)
      fail("the mean batch was %.2f requests, so nothing was batched", mean);
    printf("  %llu batches, mean %.2f, largest %u\n",
           (unsigned long long)st.batches, mean, st.max_batch);
  }
  server_stop(server);
  server = NULL;
}

// One client, nothing to batch with: each request waits out max_wait.
static void
test_deadline(void)
{
  struct server_config cfg = {
    .max_batch = MAXB,
    .max_wait_ms = WAIT_MS,
    .queue = 16,
    .workers = 1,
    .threads = 1,
    .fake_model = 1,
  };
  int err;

  if ((err = server_start(&server, &cfg)) != 0) {
    fail("server_start failed with %s", strerror(err));
    return;
  }
  for (int k = 0; k < 10; k++) {
    struct request r;
    int64_t ids[MAX_TOKENS];
    int len = sentence(ids, 999, k);
    struct timespec t0;
    double ms;

    request_set(&r, ids, len);
    clock_gettime(CLOCK_MONOTONIC, &t0);
    if ((err = server_submit(server, &r)) != 0) {
      fail("submit failed with %s", strerror(err));
      break;
    }
    ms = ms_since(&t0);
    if (ms < WAIT_MS)
      fail("a request with nothing to batch with came back in %.2f ms, "
           "before the %d ms limit",
           ms, WAIT_MS);
  }
  server_stop(server);
  server = NULL;
}

// A request the server must refuse before it reaches the model.
static void
test_badinput(void)
{
  struct server_config cfg = {
    .max_batch = 4,
    .max_wait_ms = 1,
    .queue = 4,
    .workers = 1,
    .threads = 1,
    .fake_model = 1,
  };
  struct request r;
  int64_t ids[MAX_TOKENS] = {1, 2, 3};
  int err;

  if ((err = server_start(&server, &cfg)) != 0) {
    fail("server_start failed with %s", strerror(err));
    return;
  }
  request_set(&r, ids, 3);
  r.len = 0;
  if ((err = server_submit(server, &r)) != EINVAL)
    fail("a sentence of no tokens gave %s, expected EINVAL", strerror(err));
  request_set(&r, ids, 3);
  r.len = MAX_TOKENS + 1;
  if ((err = server_submit(server, &r)) != EINVAL)
    fail("a sentence of too many tokens gave %s, expected EINVAL",
         strerror(err));
  request_set(&r, ids, 3);
  r.ids[1] = -1;
  if ((err = server_submit(server, &r)) != EINVAL)
    fail("a negative token gave %s, expected EINVAL", strerror(err));
  server_stop(server);
  server = NULL;
}

int
main(void)
{
  test_badinput();
  test_deadline();
  test_load();
  if (failed) {
    printf("test_queue: FAILED\n");
    return 1;
  }
  printf("test_queue: ok\n");
  return 0;
}

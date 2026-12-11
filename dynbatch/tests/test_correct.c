// The real model has to give a sentence the same answer however it is
// batched. 200 sentences go through one at a time, then again from 16
// clients in batches of up to 16, and the two answers to each sentence have
// to match. An answer copied into the wrong request, or one that depends on
// the other sentences in its batch, shows up as a mismatch.

#include "sentences.h"
#include "server.h"

#include <errno.h>
#include <math.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define COUNT     200
#define CLIENTS   16
#define TOLERANCE 1e-4f

static struct sentence *sentences;
static float alone[COUNT][EMB_DIM];
static float batched[COUNT][EMB_DIM];

struct client {
  struct server *s;
  int first; // sends sentences first, first + CLIENTS, and so on
  int err;
};

// Submit sentence i and copy its answer out. Returns 0 or an errno.
static int
embed(struct server *s, int i, float *emb)
{
  struct request r;
  int err;

  request_set(&r, sentences[i].ids, sentences[i].len);
  if ((err = server_submit(s, &r)) == 0)
    memcpy(emb, r.emb, sizeof(r.emb));
  return err;
}

static void *
client_main(void *arg)
{
  struct client *c = arg;

  for (int i = c->first; i < COUNT && c->err == 0; i += CLIENTS)
    c->err = embed(c->s, i, batched[i]);
  return NULL;
}

static struct server *
start(int max_batch, int max_wait_ms)
{
  struct server_config cfg = {
    .max_batch = max_batch,
    .max_wait_ms = max_wait_ms,
    .queue = 2 * CLIENTS,
    .workers = 1,
    .threads = 4,
    .fake_model = 0,
  };
  struct server *s;
  int err;

  if ((err = server_start(&s, &cfg)) != 0) {
    fprintf(stderr, "server_start failed with %s\n", strerror(err));
    exit(1);
  }
  return s;
}

static void
run_alone(void)
{
  struct server *s = start(1, 0);
  int err;

  for (int i = 0; i < COUNT; i++) {
    if ((err = embed(s, i, alone[i])) != 0) {
      fprintf(stderr, "sentence %d alone: %s\n", i, strerror(err));
      exit(1);
    }
  }
  server_stop(s);
}

static void
run_batched(void)
{
  // The wait is long enough that every client is back in the queue before
  // it runs out, so the batches fill.
  struct server *s = start(CLIENTS, 50);
  struct client clients[CLIENTS];
  pthread_t threads[CLIENTS];
  struct server_stats st;

  for (int i = 0; i < CLIENTS; i++) {
    clients[i] = (struct client){.s = s, .first = i};
    if (pthread_create(&threads[i], NULL, client_main, &clients[i]) != 0) {
      fprintf(stderr, "cannot create client %d\n", i);
      exit(1);
    }
  }
  for (int i = 0; i < CLIENTS; i++) {
    pthread_join(threads[i], NULL);
    if (clients[i].err != 0) {
      fprintf(stderr, "client %d: %s\n", i, strerror(clients[i].err));
      exit(1);
    }
  }
  server_getstats(s, &st);
  server_stop(s);

  // Without full batches the comparison below would prove nothing.
  if (st.max_batch != CLIENTS) {
    fprintf(stderr, "the largest batch was %u, expected %d\n",
            (unsigned)st.max_batch, CLIENTS);
    exit(1);
  }
}

static float
distance(const float *a, const float *b)
{
  float worst = 0;

  for (int j = 0; j < EMB_DIM; j++)
    worst = fmaxf(worst, fabsf(a[j] - b[j]));
  return worst;
}

int
main(void)
{
  int n = sentences_load(SENTENCES_FILE, &sentences);
  int mismatched = 0;

  if (n < COUNT) {
    fprintf(stderr, "need %d sentences in %s\n", COUNT, SENTENCES_FILE);
    return 1;
  }
  run_alone();
  run_batched();

  // If two sentences had the same answer, swapping them would go unnoticed.
  for (int i = 1; i < COUNT; i++) {
    if (distance(alone[i - 1], alone[i]) <= TOLERANCE) {
      fprintf(stderr, "sentences %d and %d got the same answer\n", i - 1, i);
      return 1;
    }
  }
  for (int i = 0; i < COUNT; i++) {
    float d = distance(alone[i], batched[i]);

    // Written this way round so that a NaN counts as a mismatch.
    if (!(d <= TOLERANCE)) {
      if (mismatched++ < 5)
        fprintf(stderr, "sentence %d: batched answer is off by %g\n", i,
                (double)d);
    }
  }
  free(sentences);
  if (mismatched > 0) {
    fprintf(stderr, "%d of %d sentences differ\n", mismatched, COUNT);
    printf("test_correct: FAILED\n");
    return 1;
  }
  printf("test_correct: ok\n");
  return 0;
}

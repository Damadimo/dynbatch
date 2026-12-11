// The fake model. It takes about as long as the real one, so the batcher's
// timing behaves the same way, and its answer is a function of the sentence
// it was given, so a test can tell whether an answer came back to the
// request that asked for it.

#include "model.h"

#include <errno.h>
#include <stdatomic.h>
#include <stdlib.h>
#include <time.h>

// Roughly what all-MiniLM-L6-v2 costs on four threads: a fixed cost per
// call, and a smaller one per sentence. That shape is the whole reason
// batching wins.
#define FAKE_FIXED_NS   1000000L // 1 ms per call
#define FAKE_PER_REQ_NS 500000L  // 0.5 ms per sentence

struct fake {
  struct model base;
};

// Set by a test, read by the worker threads, so it has to be atomic: it is
// the one piece of the fake model two threads touch at once.
static atomic_int fake_fails;

void
model_fake_setfail(int fail)
{
  atomic_store(&fake_fails, fail);
}

// The answer to a sentence: every number is derived from the tokens, so a
// test can recompute what it should have got. The sum is taken mod
// 1,000,003, a prime, so a token's high digits still count (test_queue puts
// the client number there), and the result is small enough to be exact in a
// float. Two different sentences can still get the same answer, but rarely.
float
model_fake_answer(const int64_t *ids, int len, int j)
{
  long long sum = len;

  for (int i = 0; i < len; i++)
    sum += (long long)(i + 1) * ids[i];
  return (float)(sum % 1000003) + (float)j;
}

static int
fake_run(struct model *m, struct request *const *reqs, int n)
{
  struct timespec ts = {0, 0};
  long ns = FAKE_FIXED_NS + FAKE_PER_REQ_NS * n;

  (void)m;
  if (atomic_load(&fake_fails))
    return -1; // the whole batch gets EIO
  ts.tv_sec = ns / 1000000000L;
  ts.tv_nsec = ns % 1000000000L;
  while (nanosleep(&ts, &ts) == -1 && errno == EINTR)
    ;

  for (int i = 0; i < n; i++) {
    struct request *r = reqs[i];

    for (int j = 0; j < EMB_DIM; j++)
      r->emb[j] = model_fake_answer(r->ids, r->len, j);
  }
  return 0;
}

static void
fake_close(struct model *m)
{
  free(m);
}

int
model_fake_open(struct model **out, int threads)
{
  struct fake *f = calloc(1, sizeof(*f));

  (void)threads; // the fake model sleeps; the thread count is the real
                 // model's business
  if (f == NULL)
    return ENOMEM;
  f->base.run = fake_run;
  f->base.close = fake_close;
  *out = &f->base;
  return 0;
}

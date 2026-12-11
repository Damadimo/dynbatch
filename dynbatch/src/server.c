// The server: a queue of waiting requests, a batcher that decides when to
// send a batch, and workers that run the model.
//
// One mutex, mu, guards the queue, the stopping flag, and each worker's
// batch and busy flag. The batcher sleeps on s->work; each worker sleeps
// on its own ready. Nothing holds mu while the model runs, which is the
// whole point: a batch takes milliseconds, and clients have to be able to
// queue requests while it does.
//
// Every wait is a loop that re-checks its condition, since a condition
// variable may wake for no reason, and the timed wait uses CLOCK_MONOTONIC
// so that a change to the clock can't move a deadline.

#include "server.h"

#include "model.h"

#include <errno.h>
#include <stdlib.h>
#include <string.h>

// One waiting request, with the time it arrived: the batcher's deadline is
// measured from the oldest request in the queue, not from when it looked.
struct slot {
  struct request *r;
  struct timespec arrive;
};

struct worker {
  struct server *s;
  int id;
  pthread_t thread;
  int started;

  pthread_cond_t ready; // the batcher signals when this worker has a batch
  int busy;
  struct request *batch[MAX_BATCH];
  int n;

  struct model *model; // one session per worker
  uint64_t batches;
};

struct server {
  struct server_config cfg;

  pthread_mutex_t mu;
  pthread_cond_t work; // a request arrived, or a worker went idle
  int stopping;

  pthread_t batcher;
  int batcher_started;

  struct slot *q;
  int qcap, qhead, qlen;

  struct worker w[MAX_WORKERS];
  int nworkers;
  int nextworker; // where the search for an idle worker starts

  struct server_stats st;
};

static void
addms(struct timespec *t, int ms)
{
  t->tv_sec += ms / 1000;
  t->tv_nsec += (long)(ms % 1000) * 1000000L;
  if (t->tv_nsec >= 1000000000L) {
    t->tv_sec += 1;
    t->tv_nsec -= 1000000000L;
  }
}

void
request_set(struct request *r, const int64_t *ids, int len)
{
  memset(r, 0, sizeof(*r));
  if (len > MAX_TOKENS)
    len = MAX_TOKENS;
  if (len > 0)
    memcpy(r->ids, ids, (size_t)len * sizeof(ids[0]));
  r->len = len;
}

// A worker with nothing to run, or NULL. Called with mu held. The search
// starts where the last one left off, so that under a light load the
// batches are spread over the workers instead of all landing on worker 0.
static struct worker *
idleworker(struct server *s)
{
  for (int i = 0; i < s->nworkers; i++) {
    struct worker *w = &s->w[(s->nextworker + i) % s->nworkers];

    if (!w->busy) {
      s->nextworker = (w->id + 1) % s->nworkers;
      return w;
    }
  }
  return NULL;
}

// Take up to max_batch requests off the front of the queue. Called with mu
// held.
static void
fillbatch(struct server *s, struct worker *w)
{
  int n = s->qlen < s->cfg.max_batch ? s->qlen : s->cfg.max_batch;

  for (int i = 0; i < n; i++) {
    w->batch[i] = s->q[s->qhead].r;
    s->qhead = (s->qhead + 1) % s->qcap;
    s->qlen--;
  }
  w->n = n;
  w->busy = 1;
}

static void *
batcher_main(void *arg)
{
  struct server *s = arg;

  pthread_mutex_lock(&s->mu);
  while (!s->stopping) {
    struct worker *w = idleworker(s);
    struct timespec deadline;

    // Nothing to send, or nowhere to send it: sleep until that changes.
    if (s->qlen == 0 || w == NULL) {
      pthread_cond_wait(&s->work, &s->mu);
      continue;
    }

    // There is a request and a free worker, so the batch is going out. The
    // only question is when: once it is full, or once the oldest request
    // has waited long enough.
    deadline = s->q[s->qhead].arrive;
    addms(&deadline, s->cfg.max_wait_ms);
    while (!s->stopping && s->qlen < s->cfg.max_batch) {
      if (pthread_cond_timedwait(&s->work, &s->mu, &deadline) == ETIMEDOUT)
        break;
    }
    if (s->stopping)
      break;

    // Only the batcher takes requests out of the queue and only it hands
    // out batches, so the worker it picked is still idle and the requests
    // it waited for are still there.
    fillbatch(s, w);
    pthread_cond_signal(&w->ready);
  }
  pthread_mutex_unlock(&s->mu);
  return NULL;
}

static void *
worker_main(void *arg)
{
  struct worker *w = arg;
  struct server *s = w->s;

  pthread_mutex_lock(&s->mu);
  for (;;) {
    while (!w->busy && !s->stopping)
      pthread_cond_wait(&w->ready, &s->mu);
    if (!w->busy)
      break; // stopping, with nothing left to run

    int n = w->n;
    struct timespec now;

    clock_gettime(CLOCK_MONOTONIC, &now);
    for (int i = 0; i < n; i++)
      w->batch[i]->dispatch = now;

    // The model runs without mu: it takes milliseconds, and clients have
    // to be able to queue requests meanwhile.
    pthread_mutex_unlock(&s->mu);
    int rc = w->model->run(w->model, w->batch, n);
    clock_gettime(CLOCK_MONOTONIC, &now);
    for (int i = 0; i < n; i++) {
      struct request *r = w->batch[i];

      r->err = (rc == 0) ? 0 : EIO;
      r->done_at = now;
      // Everything the client reads is written before this post. After it,
      // the request belongs to the client again.
      sem_post(&r->done);
    }
    pthread_mutex_lock(&s->mu);

    w->busy = 0;
    w->n = 0;
    w->batches++;
    s->st.worker_batches[w->id]++;
    s->st.batches++;
    s->st.batched += (uint64_t)n;
    s->st.completed += (uint64_t)n;
    if ((uint32_t)n > s->st.max_batch)
      s->st.max_batch = (uint32_t)n;
    pthread_cond_signal(&s->work); // a worker is free again
  }
  pthread_mutex_unlock(&s->mu);
  return NULL;
}

static int
checkconfig(const struct server_config *cfg)
{
  if (cfg == NULL)
    return EINVAL;
  if (cfg->max_batch < 1 || cfg->max_batch > MAX_BATCH)
    return EINVAL;
  if (cfg->max_wait_ms < 0 || cfg->max_wait_ms > 1000)
    return EINVAL;
  if (cfg->queue < 1)
    return EINVAL;
  if (cfg->workers < 1 || cfg->workers > MAX_WORKERS)
    return EINVAL;
  if (cfg->threads < 1)
    return EINVAL;
  return 0;
}

int
server_start(struct server **out, const struct server_config *cfg)
{
  pthread_condattr_t attr;
  struct server *s;
  int err = 0;

  if (out == NULL || (err = checkconfig(cfg)) != 0)
    return err == 0 ? EINVAL : err;

  if ((s = calloc(1, sizeof(*s))) == NULL)
    return ENOMEM;
  s->cfg = *cfg;
  s->qcap = cfg->queue;
  if ((s->q = calloc((size_t)s->qcap, sizeof(*s->q))) == NULL) {
    free(s);
    return ENOMEM;
  }

  pthread_mutex_init(&s->mu, NULL);
  // Deadlines come from CLOCK_MONOTONIC, so the condition variables have
  // to measure their timeouts on the same clock.
  pthread_condattr_init(&attr);
  pthread_condattr_setclock(&attr, CLOCK_MONOTONIC);
  pthread_cond_init(&s->work, &attr);
  for (int i = 0; i < cfg->workers; i++)
    pthread_cond_init(&s->w[i].ready, &attr);
  pthread_condattr_destroy(&attr);

  // Every buffer and every model session is in place before a single
  // thread starts, so nothing allocates while requests are running.
  for (int i = 0; i < cfg->workers; i++) {
    struct worker *w = &s->w[i];

    w->s = s;
    w->id = i;
    err = cfg->fake_model ? model_fake_open(&w->model, cfg->threads)
                          : model_real_open(&w->model, cfg->threads);
    if (err != 0) {
      s->nworkers = i;
      server_stop(s);
      return err;
    }
    s->nworkers = i + 1;
  }

  // pthread_create returns the error instead of setting errno, so its own
  // return value is the only thing that says what went wrong. Reading errno
  // here would report whatever happened last, and when that is nothing,
  // server_start would claim to have succeeded without ever setting *out.
  for (int i = 0; i < s->nworkers; i++) {
    if ((err = pthread_create(&s->w[i].thread, NULL, worker_main,
                              &s->w[i])) != 0) {
      server_stop(s);
      return err;
    }
    s->w[i].started = 1;
  }
  if ((err = pthread_create(&s->batcher, NULL, batcher_main, s)) != 0) {
    server_stop(s);
    return err;
  }
  s->batcher_started = 1;

  *out = s;
  return 0;
}

int
server_submit(struct server *s, struct request *r)
{
  if (s == NULL || r == NULL)
    return EINVAL;
  if (r->len < 1 || r->len > MAX_TOKENS)
    return EINVAL;
  // ONNX Runtime fails the whole batch over one token past the end of the
  // vocabulary, so it is refused here, where it costs only this request.
  // The fake model takes any token, and test_queue counts on that to give
  // every sentence its own answer.
  for (int i = 0; i < r->len; i++) {
    if (r->ids[i] < 0 || (!s->cfg.fake_model && r->ids[i] >= VOCAB_SIZE))
      return EINVAL;
  }

  r->err = 0;
  if (sem_init(&r->done, 0, 0) != 0)
    return errno;
  clock_gettime(CLOCK_MONOTONIC, &r->arrive);

  // Try first, so that a failed try is a measurement: how often a client
  // arrives while another thread holds the queue.
  int held = pthread_mutex_trylock(&s->mu) != 0;

  if (held)
    pthread_mutex_lock(&s->mu);
  s->st.lock_held += (uint64_t)held;
  if (s->stopping) {
    pthread_mutex_unlock(&s->mu);
    sem_destroy(&r->done);
    return ECANCELED;
  }
  if (s->qlen == s->qcap) {
    s->st.refused++;
    pthread_mutex_unlock(&s->mu);
    sem_destroy(&r->done);
    return EAGAIN;
  }
  int tail = (s->qhead + s->qlen) % s->qcap;
  s->q[tail].r = r;
  s->q[tail].arrive = r->arrive;
  s->qlen++;
  pthread_cond_signal(&s->work);
  pthread_mutex_unlock(&s->mu);

  // The semaphore keeps its count, so a post that happens before this
  // wait is not lost.
  while (sem_wait(&r->done) == -1 && errno == EINTR)
    ;
  sem_destroy(&r->done);
  return r->err;
}

void
server_stop(struct server *s)
{
  if (s == NULL)
    return;

  pthread_mutex_lock(&s->mu);
  s->stopping = 1;
  // Nothing will run these now, so let their clients go.
  while (s->qlen > 0) {
    struct request *r = s->q[s->qhead].r;

    s->qhead = (s->qhead + 1) % s->qcap;
    s->qlen--;
    r->err = ECANCELED;
    sem_post(&r->done);
  }
  pthread_cond_broadcast(&s->work);
  for (int i = 0; i < s->nworkers; i++)
    pthread_cond_signal(&s->w[i].ready);
  pthread_mutex_unlock(&s->mu);

  // A worker in the middle of a batch finishes it and answers those
  // clients before it sees the flag.
  if (s->batcher_started)
    pthread_join(s->batcher, NULL);
  for (int i = 0; i < s->nworkers; i++) {
    if (s->w[i].started)
      pthread_join(s->w[i].thread, NULL);
  }

  for (int i = 0; i < s->nworkers; i++) {
    if (s->w[i].model != NULL)
      s->w[i].model->close(s->w[i].model);
  }
  // Every worker got a condition variable before any model was opened, so
  // all of them are destroyed, including those belonging to the workers a
  // start that failed partway never reached.
  for (int i = 0; i < s->cfg.workers; i++)
    pthread_cond_destroy(&s->w[i].ready);
  pthread_cond_destroy(&s->work);
  pthread_mutex_destroy(&s->mu);
  free(s->q);
  free(s);
}

void
server_getstats(struct server *s, struct server_stats *out)
{
  pthread_mutex_lock(&s->mu);
  *out = s->st;
  pthread_mutex_unlock(&s->mu);
}

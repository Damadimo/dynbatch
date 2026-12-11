// bench: start a server, send it sentences from several client threads for a
// while, and print one line of results.
//
// Each client sends a sentence, waits for the answer, and sends the next, so
// --clients is also how many requests can be in flight. A refused request
// (the queue was full) is counted, and the client waits 1 ms before it tries
// again. Latency is from the moment a request is submitted to the moment its
// answer is ready.

#include "sentences.h"
#include "server.h"

#include <errno.h>
#include <getopt.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define MAX_CLIENTS 1024

struct options {
  struct server_config cfg;
  int clients;
  int seconds;
};

struct client {
  struct server *s;
  pthread_t thread;
  struct timespec stop; // send nothing after this
  int next;             // the sentence to send next
  double *latency;      // in ms, one for every answered request
  size_t n, cap;
  long refused;
  int err;
};

// Loaded before the clients start, and only read after that.
static struct sentence *sentences;
static int nsentences;

static void
usage(FILE *f)
{
  fprintf(f,
          "usage: bench [options]\n"
          "  --clients N      client threads, 1 to %d (32)\n"
          "  --max-batch N    requests in one model call, 1 to %d (16)\n"
          "  --max-wait-ms N  longest wait for a full batch, 0 to 1000 (2)\n"
          "  --queue N        requests that can wait at once, 1 to 65536 (128)\n"
          "  --workers N      model sessions, 1 to %d (1)\n"
          "  --threads N      threads in each session, 1 to 64 (4)\n"
          "  --seconds N      how long to run, 1 to 3600 (10)\n"
          "  --fake-model     use a stand-in that only sleeps\n",
          MAX_CLIENTS, MAX_BATCH, MAX_WORKERS);
}

// Parse s as a whole number from lo to hi. Returns 0, or -1.
static int
number(const char *s, int lo, int hi, int *out)
{
  char *end;
  long v;

  errno = 0;
  v = strtol(s, &end, 10);
  if (end == s || *end != '\0' || errno != 0 || v < lo || v > hi)
    return -1;
  *out = (int)v;
  return 0;
}

// Fill in o from the command line. Returns 0, or -1 after saying what's
// wrong with it.
static int
parse(int argc, char **argv, struct options *o)
{
  static const struct option longopts[] = {
    {"clients", required_argument, NULL, 'c'},
    {"max-batch", required_argument, NULL, 'b'},
    {"max-wait-ms", required_argument, NULL, 'w'},
    {"queue", required_argument, NULL, 'q'},
    {"workers", required_argument, NULL, 'n'},
    {"threads", required_argument, NULL, 't'},
    {"seconds", required_argument, NULL, 's'},
    {"fake-model", no_argument, NULL, 'f'},
    {"help", no_argument, NULL, 'h'},
    {NULL, 0, NULL, 0},
  };
  int c, which;

  while ((c = getopt_long(argc, argv, "", longopts, &which)) != -1) {
    int bad = 0;

    switch (c) {
    case 'c':
      bad = number(optarg, 1, MAX_CLIENTS, &o->clients);
      break;
    case 'b':
      bad = number(optarg, 1, MAX_BATCH, &o->cfg.max_batch);
      break;
    case 'w':
      bad = number(optarg, 0, 1000, &o->cfg.max_wait_ms);
      break;
    case 'q':
      bad = number(optarg, 1, 65536, &o->cfg.queue);
      break;
    case 'n':
      bad = number(optarg, 1, MAX_WORKERS, &o->cfg.workers);
      break;
    case 't':
      bad = number(optarg, 1, 64, &o->cfg.threads);
      break;
    case 's':
      bad = number(optarg, 1, 3600, &o->seconds);
      break;
    case 'f':
      o->cfg.fake_model = 1;
      break;
    case 'h':
      usage(stdout);
      exit(0);
    default: // getopt_long has printed the reason
      return -1;
    }
    if (bad) {
      fprintf(stderr, "bench: bad value for --%s: %s\n", longopts[which].name,
              optarg);
      return -1;
    }
  }
  if (optind < argc) {
    fprintf(stderr, "bench: unexpected argument: %s\n", argv[optind]);
    return -1;
  }
  return 0;
}

static double
ms_between(const struct timespec *from, const struct timespec *to)
{
  return (double)(to->tv_sec - from->tv_sec) * 1000.0 +
         (double)(to->tv_nsec - from->tv_nsec) / 1000000.0;
}

static int
record(struct client *c, double ms)
{
  if (c->n == c->cap) {
    size_t cap = c->cap == 0 ? 4096 : 2 * c->cap;
    double *bigger = realloc(c->latency, cap * sizeof(*bigger));

    if (bigger == NULL)
      return ENOMEM;
    c->latency = bigger;
    c->cap = cap;
  }
  c->latency[c->n++] = ms;
  return 0;
}

static void *
client_main(void *arg)
{
  struct client *c = arg;

  while (c->err == 0) {
    const struct sentence *sentence = &sentences[c->next];
    struct timespec now;
    struct request r;
    int err;

    clock_gettime(CLOCK_MONOTONIC, &now);
    if (ms_between(&now, &c->stop) <= 0)
      break;
    request_set(&r, sentence->ids, sentence->len);
    err = server_submit(c->s, &r);
    if (err == EAGAIN) {
      struct timespec ms = {0, 1000000L};

      c->refused++;
      nanosleep(&ms, NULL);
      continue;
    }
    c->err = err != 0 ? err : record(c, ms_between(&r.arrive, &r.done_at));
    c->next = (c->next + 1) % nsentences;
  }
  return NULL;
}

static int
ascending(const void *a, const void *b)
{
  double x = *(const double *)a, y = *(const double *)b;

  return (x > y) - (x < y);
}

// The smallest value that at least percent of the sorted values don't exceed.
static double
percentile(const double *sorted, size_t n, int percent)
{
  return sorted[(n * (size_t)percent + 99) / 100 - 1];
}

// Print the results of a run that took elapsed_ms. Returns 0, or -1.
static int
report(const struct client *clients, int nclients, double elapsed_ms,
       const struct server_stats *st)
{
  double *all, mean_batch = 0;
  size_t n = 0, at = 0;
  long refused = 0;

  for (int i = 0; i < nclients; i++) {
    n += clients[i].n;
    refused += clients[i].refused;
  }
  if (n == 0) {
    fprintf(stderr, "bench: no request was answered\n");
    return -1;
  }
  if ((all = malloc(n * sizeof(*all))) == NULL) {
    perror("bench");
    return -1;
  }
  for (int i = 0; i < nclients; i++) {
    if (clients[i].n > 0)
      memcpy(all + at, clients[i].latency, clients[i].n * sizeof(*all));
    at += clients[i].n;
  }
  qsort(all, n, sizeof(*all), ascending);
  if (st->batches > 0)
    mean_batch = (double)st->batched / (double)st->batches;

  printf("requests/s %.1f, p50 %.2f ms, p95 %.2f ms, mean batch %.2f, "
         "refused %ld\n",
         (double)n * 1000.0 / elapsed_ms, percentile(all, n, 50),
         percentile(all, n, 95), mean_batch, refused);
  free(all);
  return 0;
}

int
main(int argc, char **argv)
{
  struct options o = {
    .cfg = {.max_batch = 16, .max_wait_ms = 2, .queue = 128, .workers = 1,
            .threads = 4},
    .clients = 32,
    .seconds = 10,
  };
  struct client *clients;
  struct server *s;
  struct server_stats st;
  struct timespec start, end;
  int err, started, status = 0;

  if (parse(argc, argv, &o) != 0) {
    usage(stderr);
    return 1;
  }
  if ((nsentences = sentences_load(SENTENCES_FILE, &sentences)) < 0) {
    perror("bench: " SENTENCES_FILE);
    return 1;
  }
  if ((clients = calloc((size_t)o.clients, sizeof(*clients))) == NULL) {
    perror("bench");
    return 1;
  }
  if ((err = server_start(&s, &o.cfg)) != 0) {
    fprintf(stderr, "bench: cannot start the server: %s%s\n", strerror(err),
            err == ENOENT ? " (run tools/get_model.sh)" : "");
    return 1;
  }

  clock_gettime(CLOCK_MONOTONIC, &start);
  for (started = 0; started < o.clients; started++) {
    struct client *c = &clients[started];

    c->s = s;
    c->stop = start;
    c->stop.tv_sec += o.seconds;
    // Start each client at its own place, so they send different sentences.
    c->next = (int)((long)started * nsentences / o.clients);
    if ((err = pthread_create(&c->thread, NULL, client_main, c)) != 0) {
      fprintf(stderr, "bench: cannot create a client: %s\n", strerror(err));
      status = 1;
      break;
    }
  }
  for (int i = 0; i < started; i++) {
    pthread_join(clients[i].thread, NULL);
    if (clients[i].err != 0) {
      fprintf(stderr, "bench: client %d: %s\n", i, strerror(clients[i].err));
      status = 1;
    }
  }
  clock_gettime(CLOCK_MONOTONIC, &end);
  server_getstats(s, &st);
  server_stop(s);

  if (status == 0 &&
      report(clients, o.clients, ms_between(&start, &end), &st) != 0)
    status = 1;
  for (int i = 0; i < o.clients; i++)
    free(clients[i].latency);
  free(clients);
  free(sentences);
  return status;
}

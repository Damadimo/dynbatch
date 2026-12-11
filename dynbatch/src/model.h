// The model, behind one interface so the server doesn't know which it is
// running: the real one through ONNX Runtime, or the fake one the tests
// use. A backend puts struct model first in its own struct and fills in
// these two function pointers.

#ifndef MODEL_H
#define MODEL_H

#include "server.h"

struct model {
  // Run the model once on n requests, filling in each one's emb. Returns 0,
  // or -1, which gives the whole batch EIO.
  int (*run)(struct model *m, struct request *const *reqs, int n);
  void (*close)(struct model *m);
};

// The fake model: model_fake.c. Sleeps for about as long as the real one
// would and computes each answer from its own sentence, so a test can tell
// whether an answer reached the request that asked for it.
int model_fake_open(struct model **out, int threads);

// The fake model's answer to one sentence, so a test can work out what it
// should have got back.
float model_fake_answer(const int64_t *ids, int len, int j);

// Make every later run of the fake model fail, so a test can see what the
// server does with a batch the model couldn't run.
void model_fake_setfail(int fail);

// The real model: model.c, ONNX Runtime running all-MiniLM-L6-v2 on threads
// threads. Returns 0, or an errno: ENOENT when the model file isn't there,
// EIO when ONNX Runtime can't load it, ENOMEM.
int model_real_open(struct model **out, int threads);

#endif

// The real model: all-MiniLM-L6-v2, run on the CPU by ONNX Runtime. A batch
// of n sentences is one n x MAX_TOKENS tensor, so the whole batch is one
// call. The model puts out a vector for every token, and a sentence's
// embedding is the mean of the vectors of its own tokens, padding left out.

#include "model.h"

#include <errno.h>
#include <onnxruntime_c_api.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#define INPUTS 3

struct real {
  struct model base;
  const OrtApi *ort;
  OrtEnv *env; // one per process: ONNX Runtime counts the references
  OrtSession *session;
  OrtMemoryInfo *memory;

  // The tensors, sized for the largest batch and reused by every run.
  int64_t ids[MAX_BATCH * MAX_TOKENS];
  int64_t mask[MAX_BATCH * MAX_TOKENS];  // 1 on a real token, 0 on padding
  int64_t types[MAX_BATCH * MAX_TOKENS]; // all 0: one sentence, not a pair
  float hidden[MAX_BATCH * MAX_TOKENS * EMB_DIM];
};

// Print and free an ONNX Runtime error. Returns -1 if there was one.
static int
check(const OrtApi *ort, OrtStatus *status)
{
  if (status == NULL)
    return 0;
  fprintf(stderr, "onnxruntime: %s\n", ort->GetErrorMessage(status));
  ort->ReleaseStatus(status);
  return -1;
}

static int
real_run(struct model *m, struct request *const *reqs, int n)
{
  static const char *const in_names[INPUTS] = {"input_ids", "attention_mask",
                                               "token_type_ids"};
  static const char *const out_names[] = {"last_hidden_state"};
  struct real *re = (struct real *)m;
  const OrtApi *ort = re->ort;
  int64_t *in_data[INPUTS] = {re->ids, re->mask, re->types};
  int64_t in_shape[] = {n, MAX_TOKENS};
  int64_t out_shape[] = {n, MAX_TOKENS, EMB_DIM};
  size_t in_bytes = (size_t)n * MAX_TOKENS * sizeof(int64_t);
  size_t out_bytes = (size_t)n * MAX_TOKENS * EMB_DIM * sizeof(float);
  OrtValue *in[INPUTS] = {NULL};
  OrtValue *out = NULL;
  int rc = -1;

  for (int i = 0; i < n; i++) {
    for (int t = 0; t < MAX_TOKENS; t++) {
      int real_token = t < reqs[i]->len;

      re->ids[i * MAX_TOKENS + t] = real_token ? reqs[i]->ids[t] : 0;
      re->mask[i * MAX_TOKENS + t] = real_token;
    }
  }

  // The tensors are views of our own arrays, so ONNX Runtime reads the
  // inputs from them and writes the output straight into hidden.
  for (int k = 0; k < INPUTS; k++) {
    if (check(ort, ort->CreateTensorWithDataAsOrtValue(
                     re->memory, in_data[k], in_bytes, in_shape, 2,
                     ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64, &in[k])) != 0)
      goto done;
  }
  if (check(ort, ort->CreateTensorWithDataAsOrtValue(
                   re->memory, re->hidden, out_bytes, out_shape, 3,
                   ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, &out)) != 0)
    goto done;
  if (check(ort, ort->Run(re->session, NULL, in_names,
                          (const OrtValue *const *)in, INPUTS, out_names, 1,
                          &out)) != 0)
    goto done;

  for (int i = 0; i < n; i++) {
    struct request *r = reqs[i];
    const float *token = &re->hidden[(size_t)i * MAX_TOKENS * EMB_DIM];

    memset(r->emb, 0, sizeof(r->emb));
    for (int t = 0; t < r->len; t++, token += EMB_DIM) {
      for (int j = 0; j < EMB_DIM; j++)
        r->emb[j] += token[j];
    }
    for (int j = 0; j < EMB_DIM; j++)
      r->emb[j] /= (float)r->len;
  }
  rc = 0;

done:
  for (int k = 0; k < INPUTS; k++)
    ort->ReleaseValue(in[k]);
  ort->ReleaseValue(out);
  return rc;
}

static void
real_close(struct model *m)
{
  struct real *re = (struct real *)m;

  // ONNX Runtime's release functions accept NULL, so this also cleans up
  // after an open that failed partway.
  re->ort->ReleaseMemoryInfo(re->memory);
  re->ort->ReleaseSession(re->session);
  re->ort->ReleaseEnv(re->env);
  free(re);
}

// Create the environment, the session, and the memory description. Returns
// 0, or -1 after printing what ONNX Runtime objected to.
static int
load(struct real *re, int threads)
{
  const OrtApi *ort = re->ort;
  OrtSessionOptions *options = NULL;
  int rc = -1;

  // FATAL keeps ONNX Runtime from logging the errors check already prints.
  if (check(ort, ort->CreateEnv(ORT_LOGGING_LEVEL_FATAL, "dynbatch",
                                &re->env)) != 0 ||
      check(ort, ort->CreateSessionOptions(&options)) != 0)
    goto done;
  // Idle ONNX Runtime threads spin by default, which would take cores from
  // the clients, the batcher, and the other workers.
  if (check(ort, ort->SetIntraOpNumThreads(options, threads)) != 0 ||
      check(ort, ort->SetInterOpNumThreads(options, 1)) != 0 ||
      check(ort, ort->AddSessionConfigEntry(
                   options, "session.intra_op.allow_spinning", "0")) != 0)
    goto done;
  if (check(ort, ort->CreateSession(re->env, MODEL_FILE, options,
                                    &re->session)) != 0 ||
      check(ort, ort->CreateCpuMemoryInfo(OrtArenaAllocator,
                                          OrtMemTypeDefault,
                                          &re->memory)) != 0)
    goto done;
  rc = 0;

done:
  ort->ReleaseSessionOptions(options);
  return rc;
}

int
model_real_open(struct model **out, int threads)
{
  const OrtApi *ort = OrtGetApiBase()->GetApi(ORT_API_VERSION);
  struct real *re;

  if (ort == NULL)
    return EIO; // the library is older than the header we built against
  if (access(MODEL_FILE, R_OK) != 0)
    return errno;
  if ((re = calloc(1, sizeof(*re))) == NULL)
    return ENOMEM;
  re->ort = ort;
  re->base.run = real_run;
  re->base.close = real_close;
  if (load(re, threads) != 0) {
    real_close(&re->base);
    return EIO;
  }
  *out = &re->base;
  return 0;
}

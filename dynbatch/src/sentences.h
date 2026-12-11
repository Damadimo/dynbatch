// The sentences bench and the tests send: data/sentences.tok, written by
// tools/tokenize.py, has one sentence per line as all-MiniLM-L6-v2 token IDs
// separated by spaces.

#ifndef SENTENCES_H
#define SENTENCES_H

#include "server.h"

struct sentence {
  int64_t ids[MAX_TOKENS]; // the tokens, then 0 ([PAD]) to the end
  int len;                 // tokens in it, 1 to MAX_TOKENS
};

// Read path into a new array at *out, which the caller frees, and return how
// many sentences it holds. Returns -1 with errno set: by fopen when the file
// can't be opened, EINVAL when it's empty or a line isn't a sentence, ENOMEM,
// or EIO.
int sentences_load(const char *path, struct sentence **out);

#endif

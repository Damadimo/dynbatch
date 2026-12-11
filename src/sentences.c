#include "sentences.h"

#include <errno.h>
#include <stdio.h>
#include <stdlib.h>

// Parse one line of token IDs into s. Returns 0, or -1 when the line is
// empty, has more than MAX_TOKENS IDs, or has anything else in it.
static int
parse_line(const char *line, struct sentence *s)
{
  const char *p = line;

  *s = (struct sentence){0};
  for (;;) {
    char *end;
    long id;

    while (*p == ' ')
      p++;
    if (*p == '\n' || *p == '\0')
      break;
    if (s->len == MAX_TOKENS)
      return -1;
    errno = 0;
    id = strtol(p, &end, 10);
    if (end == p || errno != 0 || id < 0 || id >= VOCAB_SIZE)
      return -1;
    if (*end != ' ' && *end != '\n' && *end != '\0')
      return -1;
    s->ids[s->len++] = id;
    p = end;
  }
  return s->len > 0 ? 0 : -1;
}

int
sentences_load(const char *path, struct sentence **out)
{
  FILE *f = fopen(path, "r");
  struct sentence *sentences = NULL;
  int n = 0, capacity = 0, err = 0;
  char *line = NULL;
  size_t line_size = 0;

  if (f == NULL)
    return -1;
  while (getline(&line, &line_size, f) != -1) {
    if (n == capacity) {
      int more = capacity == 0 ? 1024 : 2 * capacity;
      struct sentence *bigger = realloc(sentences, more * sizeof(*bigger));

      if (bigger == NULL) {
        err = ENOMEM;
        break;
      }
      sentences = bigger;
      capacity = more;
    }
    if (parse_line(line, &sentences[n]) == -1) {
      err = EINVAL;
      break;
    }
    n++;
  }
  if (err == 0 && !feof(f))
    err = EIO;
  if (err == 0 && n == 0)
    err = EINVAL;
  free(line);
  fclose(f);

  if (err != 0) {
    free(sentences);
    errno = err;
    return -1;
  }
  *out = sentences;
  return n;
}

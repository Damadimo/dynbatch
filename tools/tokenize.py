#!/usr/bin/env python3
"""Picks 1,000 sentences from Pride and Prejudice and tokenizes them for
all-MiniLM-L6-v2.

    pip install tokenizers
    curl -o book.txt https://aleph.pglaf.org/1/3/4/1342/1342-0.txt
    tools/tokenize.py book.txt

writes data/sentences.txt, one sentence per line, and data/sentences.tok, the
same sentences as token IDs from [CLS] to [SEP]. Each sentence is 8 to 32
tokens, so none is cut short. The book is public domain, from Project
Gutenberg. The output is committed, so building the project doesn't need the
tokenizers package.
"""

import pathlib
import re
import sys

from tokenizers import Tokenizer

# The same model revision that tools/get_model.sh downloads.
MODEL = "sentence-transformers/all-MiniLM-L6-v2"
REVISION = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"

COUNT = 1000
MIN_TOKENS = 8
MAX_TOKENS = 32
CLS, SEP = 101, 102

FIRST_SENTENCE = "It is a truth universally acknowledged"
ABBREVIATIONS = ["Mr.", "Mrs.", "Dr.", "St."]
ASCII = str.maketrans({"“": '"', "”": '"', "‘": "'", "’": "'", "_": None})


def without_illustrations(text):
    """Removes the [Illustration: ...] blocks, which can hold brackets of
    their own and span several paragraphs."""
    out = []
    i = 0
    while (start := text.find("[Illustration", i)) != -1:
        out.append(text[i:start])
        depth = 0
        for j in range(start, len(text)):
            depth += {"[": 1, "]": -1}.get(text[j], 0)
            if depth == 0:
                break
        i = j + 1
    out.append(text[i:])
    return "".join(out)


def sentences(book):
    """Yields the novel's sentences in order, each on one line."""
    text = book[book.index(FIRST_SENTENCE):book.index("*** END OF")]
    text = without_illustrations(text).translate(ASCII)
    for paragraph in re.split(r"\n\s*\n", text):
        paragraph = " ".join(paragraph.split())
        if paragraph.isupper():  # CHAPTER II., THE END
            continue
        for abbreviation in ABBREVIATIONS:
            paragraph = paragraph.replace(abbreviation, abbreviation[:-1] + "\0")
        # A sentence ends at . ! or ?, and any closing quote, when the next
        # one starts with a capital letter or an opening quote.
        for sentence in re.split(r"(?<=[.!?])\s+(?=[\"'A-Z])|(?<=[.!?][\"'])\s+(?=[\"'A-Z])", paragraph):
            sentence = sentence.replace("\0", ".")
            if re.fullmatch(r"[\"']?[A-Z].*[.!?][\"']?", sentence):
                yield sentence


def main():
    if len(sys.argv) != 2:
        sys.exit("usage: tools/tokenize.py BOOK.txt")
    book = pathlib.Path(sys.argv[1]).read_text(encoding="utf-8")

    tokenizer = Tokenizer.from_pretrained(MODEL, revision=REVISION)
    tokenizer.no_truncation()
    tokenizer.no_padding()

    candidates = []
    seen = set()
    for sentence in sentences(book):
        ids = tokenizer.encode(sentence).ids
        if sentence not in seen and MIN_TOKENS <= len(ids) <= MAX_TOKENS:
            assert ids[0] == CLS and ids[-1] == SEP
            seen.add(sentence)
            candidates.append((sentence, ids))
    if len(candidates) < COUNT:
        sys.exit(f"only {len(candidates)} sentences fit, need {COUNT}")

    # Take them evenly from the whole book.
    picked = [candidates[i * len(candidates) // COUNT] for i in range(COUNT)]

    data = pathlib.Path(__file__).resolve().parent.parent / "data"
    with open(data / "sentences.txt", "w") as txt, open(data / "sentences.tok", "w") as tok:
        for sentence, ids in picked:
            txt.write(sentence + "\n")
            tok.write(" ".join(map(str, ids)) + "\n")
    print(f"wrote {COUNT} of {len(candidates)} sentences to {data}")


if __name__ == "__main__":
    main()

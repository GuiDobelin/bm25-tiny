# Changelog

All notable changes to this project are documented here.
The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the project uses
[Semantic Versioning](https://semver.org/).

## [Unreleased]

## [0.1.1] - 2026-12-26

### Added

- `ids` argument on `BM25.search` and `BM25.scores` to restrict a query to some documents
  (unknown ids are ignored; scores are the same as without the filter).
- `BM25.add_many` accepts `(id, text, metadata)` tuples, and `BM25.metadata(id)` returns a
  document's metadata.
- `bm25-tiny index` warns when several inputs share an id (the last one wins).
- `examples/scoped_search.py`: per-team search over one shared index, with its output checked
  against the README by a test.

### Fixed

- `bm25-tiny index` rejects JSONL ids that are not strings or integers (`null` used to become
  the id `"None"`).
- Search snippets start and end on whole words.

## [0.1.0] - 2026-11-04

### Added

- `BM25` index with Okapi BM25 and BM25+ scoring, incremental `add`/`remove`, metadata,
  and atomic JSON `save`/`load`.
- Unicode-aware `tokenize` (case folding, accent stripping for Latin/Greek/Cyrillic, CJK
  per character, combining vowel signs kept) and `make_tokenizer` with stopwords.
- `bm25-tiny index` for files, folders and JSONL, and `bm25-tiny search` with snippets and
  `--json` output.

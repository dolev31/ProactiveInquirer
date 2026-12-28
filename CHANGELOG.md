# Changelog

Releases of this repository. The research code and the service have their own version numbers: the service
and its Python client are "Q&D Seek", and their number is in `pyproject.toml` and `clients/python`.

## Unreleased: Q&D Seek 0.2.0

The first public version of **Q&D Seek**, the questioner and drafter as a service for your own agent and
your own documents. The research code, the trained questioner and the paper's results are unchanged.

### Added

- **The service** (`src/pinq_service`, the `pinq-seek` command). An agent sends what it needs to find out.
  Seek asks the questions behind it, searches the sources and returns a cited answer with its evidence.
  It is read-only. It speaks HTTP, server-sent events and MCP. Start with
  [the quick start](docs/SEEK_QUICKSTART.md).
- **One command to try it:** `pinq-seek up ./my-docs` publishes a folder (`.txt`, `.md`, `.jsonl`, `.html`,
  `.pdf`), checks your model provider, starts the service and prints the configuration to paste.
- **The dossier** (`format=dossier`): the answer, and what else the documents require in this person's
  situation although nobody asked. [Guide](docs/SEEK_DOSSIER.md).
- **A Python client** (`clients/python`) with typed results, streaming and an async version, and Seek as a
  tool for LangChain, the OpenAI Agents SDK and LlamaIndex. [Guide](docs/SEEK_CLIENT.md).
- **One line for a CUGA agent:** `agent = proactive(CugaAgent(...))` tells people, below the agent's reply,
  the rules of its own documents that the reply left out. [Guide](docs/SEEK_CUGA.md).
- **More to turn on when you need it:** hybrid search by words and meaning
  ([guide](docs/SEEK_HYBRID.md)), passages without an answer ([guide](docs/SEEK_EVIDENCE_FORMAT.md)),
  documents that the evidence names ([guide](docs/SEEK_LINKED.md)), and an index of whom a passage applies
  to ([guide](docs/SEEK_APPLIES.md)).
- **What an operator needs** (`deploy/`): a container image, Compose files, a Kubernetes base, hash-locked
  requirements, tenants with their own keys and limits, metrics, and `pinq-seek doctor`.
  [Operator guide](docs/SEEK.md).
- **What was measured, with the limits and the negative results:** [docs/SEEK_RESULTS.md](docs/SEEK_RESULTS.md).
- **An acceptance test, smoke tests of the container and of the Kubernetes base, and a load test** for your own deployment:
  [docs/SEEK_EVALUATION.md](docs/SEEK_EVALUATION.md).

### Changed

- `duckdb` is held below version 2. Version 2 drops a filter on NaN when it reads Parquet, so a value that
  is not a number was counted in a mean (`tests/test_suites_range.py` fails with it).
- A fifth import contract: the service never imports the evaluation, run or training packages.
- The τ²-bench figure of the README draws one standard error over tasks, with a note on the difference from
  the paper's figure.

## 1.0.0 (September 2026)

The code of [the paper](https://arxiv.org/abs/2609.37236): the agent loop, the need-graph metrics, the
experiment arms, the training ladder and the trained questioner.

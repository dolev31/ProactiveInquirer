# Q&D Seek: hybrid retrieval (BM25 + dense, fused)

Seek searches by words: a passage is found when it shares words with the question (the method is BM25). *Hybrid* search
also compares meanings, with a small model that turns a text into a vector (an *embedder*; this side is called *dense*).
It then finds a rule that is written in other words than the question.

- **Use it** for a larger folder, roughly a hundred pages or more. In a smaller one the search by words is enough.
- **The shortest way:** `.venv-seek/bin/python -m pip install fastembed`, then `pinq-seek up` as always. It turns hybrid
  search on by itself for a larger folder ([below](#with-pinq-seek-up)).
- **What it costs:** a model of 67 MB that runs on your machine, about 30 ms a search, and once some minutes of computing
  for a large folder. No paid model is used unless you name one.
- **What it gains:** more of the right passages among the first ten ([measured](#does-it-retrieve-better)). That answers
  get better was not measured.

It is chosen one collection at a time, when the collection is published. Search by words stays the default of
`pinq-seek index`.

## What it is

For a query, the service takes the first 100 passages by words and the first 100 by meaning (cosine > 0). It
fuses the two rankings by reciprocal rank: `1 / (60 + rank)` summed, equal weights, ties by the passage's id. It
returns the top k, each with its fused score rounded to 6 decimals. Nothing is tuned: 60 and 100 are the usual
defaults, chosen before any measurement.

The modules, for a developer:

| module | what it does | what it does not do |
|---|---|---|
| `retrieval/embedder.py` | The `Embedder` protocol: `identity()` (canonical JSON of backend, model, model files or version, dimension, normalisation, prefixes), `embed_documents`, `embed_query`; L2-normalised float32. Three backends. `FastEmbedEmbedder` is a local ONNX model; the default is `BAAI/bge-small-en-v1.5` with its model card's query instruction. `LiteLLMEmbedder` reaches any provider litellm reaches: it batches, retries transport errors, has a per-call timeout, and reports usage with cost through a callback. `HashingEmbedder` is a deterministic test fake. `embedder_from_spec` turns an operator's spec into an embedder. `embedder_for_identity` rebuilds the embedder a manifest records and refuses any other identity. `EmbedderPool` keeps one embedder per identity per process | cache vectors, pick a model, fall back to another backend |
| `retrieval/dense.py` | `DenseIndex`: exact brute-force cosine, ties by uid, bit-identical scores for identical vectors. Its file is self-describing (magic, version, n, d, embedder identity, sha256 of the units, little-endian float32, trailing sha256); `load` refuses it unless it was made for these units by this embedder | approximate search, pickle |
| `retrieval/fusion.py` | `rrf(rankings, k=60)`: pure, order-independent (`math.fsum`) | weights |
| `retrieval/hybrid.py` | `HybridRetriever(bm25, dense, embedder)`, a `pinq.protocols.Retriever`; `document_text(unit)` = `title + " " + text`, the text BM25 indexes and the dense side embeds | fall back to BM25 when the embedder fails: it raises |
| `sources/hosted.py` | Hybrid collections: the dense file, the manifest option, verified loading, cache key, memory estimate, identity, GC (below) | change the request schema: hybrid is a property of the collection, not of the request |

## Using it

Install fastembed (it brings onnxruntime and tokenizers) in the service's environment, and publish the collection with
`--embed`. The caller `acme` must exist ([how to add one](SEEK_QUICKSTART.md#step-by-step-without-docker)).

```bash
.venv-seek/bin/python -m pip install fastembed
export PINQ_SEEK_EMBED_CACHE_DIR="$PWD/var/seek/models"   # where fastembed keeps the model (about 67 MB)
.venv-seek/bin/pinq-seek index ./my-docs --tenant acme --name kb --embed fastembed
#   indexed acme/kb: ... sha256 ...
#   hybrid: dense file emb-<docs sha256>-<embedder digest>.f32 (... bytes), RRF k 60, depth 100
```

Set the same `PINQ_SEEK_EMBED_CACHE_DIR` for `serve`. `EXTRAS=hybrid sh deploy/install.sh .venv-seek .` installs the
package from a hash-checked list instead. In a development environment it is the extra `hybrid`
(`pip install ".[hybrid]"`); that also installs this repository's research packages, so do not use it for a service.

The service sets `ORT_DISABLE_TELEMETRY=1` before it loads fastembed: onnxruntime 1.32 otherwise connects to Microsoft
and writes a device id under the home directory. A value you set yourself stands.

- **Specs**: `fastembed` (bge-small-en-v1.5), `fastembed:<model>` (a model whose prefixes the module
  knows), `litellm:<model>@<dimension>` (with `PINQ_SEEK_EMBED_API_BASE` and
  `PINQ_SEEK_EMBED_API_KEY_ENV`, which NAMES the variable that holds the key), `none` (by words only).
  `PINQ_SEEK_EMBEDDER` sets the default for `index`; when it is not set, `index` publishes for search by words.
- **Refusals before anything is written**: a spec that names no embedder, or a missing `hybrid`
  extra, exits 2 and names the problem.
- **`--sync`**: a change of retrieval counts as a change (from words to hybrid, or another embedder).
  Unchanged documents with the same embedder reuse the dense file: nothing is embedded again.
- **`--dry-run`**: names the embedder and builds none.
- **Search**: the request is unchanged (`{"type": "hosted", "collection": "kb"}`). The tool's
  description says "Hybrid (BM25 and dense, fused) search".

### With `pinq-seek up`

`up` makes the choice for you, and one line says what was chosen:

| the folder | the search |
|---|---|
| small: at most as many passages as one `dossier` request can judge (`PINQ_SEEK_DOSSIER_MAX_PASSAGES`, 300), roughly a hundred pages | by words. A `dossier` request sees nearly all of the passages, however they are ranked |
| larger, and fastembed is installed | hybrid, with the model on your machine |
| larger, without fastembed | by words, and a line with what hybrid would add and the command that installs it |
| the collection is hybrid already | stays hybrid, with the same model |

- `up --embed none`, `fastembed` or `litellm:<model>@<dimension>` decides instead. So does `PINQ_SEEK_EMBEDDER`.
- The gain was measured on collections of 2,650 paragraphs and more (below). Between a small folder and
  that, nothing was measured. Hybrid is on there because it costs little: the model runs once over the passages, and a
  search takes about 30 ms more.
- Before the model is downloaded (67 MB, once, into `var/seek/models`) `up` says so. It never uses a paid
  embedder by itself. When you name one, it first says where the text goes.
- To serve such a collection with `pinq-seek serve`, set `PINQ_SEEK_EMBED_CACHE_DIR=var/seek/models`. Without it
  fastembed looks in a temporary directory and downloads the model again.
- A long embedding prints how much is left, once a minute, here and with `index --embed`.

### In the container image

The default image does not hold the extra. It is a build argument, and the model is either on a
volume or baked into the image:

| image | build arguments | size (arm64: unpacked / compressed) |
|---|---|---|
| default | none | 575 MB / 121 MB |
| hybrid, model on a volume | `EXTRAS=hybrid` | 705 MB / 156 MB, plus 65 MB on the volume |
| hybrid, model baked in | `EXTRAS=hybrid`, `EMBED_MODEL=fastembed` | 833 MB / 217 MB |

`EMBED_MODEL` takes what `--embed` takes (`fastembed` or `fastembed:<model>`). The image keeps the model
in `/var/lib/pinq-seek/models` (`PINQ_SEEK_EMBED_CACHE_DIR`). With Compose, after the steps of
[SEEK_QUICKSTART.md, With Docker Compose](SEEK_QUICKSTART.md#with-docker-compose):

```bash
export SEEK_IMAGE_EXTRAS=hybrid                 # read by deploy/compose.yaml's build arguments
export SEEK_IMAGE_EMBED_MODEL=fastembed         # optional: bake the model in; leave unset to use the volume
docker compose -f deploy/compose.yaml build
docker compose -f deploy/compose.yaml run --rm -v "$PWD/my-docs:/docs:ro" api index /docs --tenant dev --name my-docs --default --embed fastembed
docker compose -f deploy/compose.yaml up -d
```

- **Without internet at run time.** Both variants load the model from the directory and serve with no
  internet (checked on an internal Docker network). With the model on a volume, the first `index --embed`
  downloads it from Hugging Face, so that one command needs internet; without it, it fails after about
  40 s of retries. With a baked model, indexing needs no internet either.
- **The model's revision is not pinned.** The download takes what Hugging Face serves that day. The
  collection records the model files' sha256, and a service holding other files refuses the collection.
- **Kubernetes.** The base mounts no model volume: bake the model in. Its CPU limit (4) is also the number of threads
  ([Threads](#threads)).
- **A volume made by another image** keeps its own content: Docker copies the image's baked model only
  into an empty volume.

### Threads

onnxruntime starts one thread for each core of the machine, also where the process may use fewer, and they wait for each
other by spinning. So a local embedder is told how many: the smallest of the process's CPU set and the CPU limit of its
container or service (control groups, version 1 or 2, those above it included; part of a core counts as one). When neither
limits it, onnxruntime chooses, as before. `pinq-seek doctor` prints the number and where it comes from.

`PINQ_SEEK_EMBED_THREADS` sets it. **Do that on a shared machine whose batch system gives you cores without enforcing
them**: then no file says how many are yours.

**The vectors do not depend on the number.** 51 texts and 20 queries with 1, 2, 4 and 8 threads and with onnxruntime's own
number, on an arm64 Mac and on an x86 server of 128 cores: equal byte for byte, so no ranking and no embedder identity
changes.

**What it saves.** One query's embedding, the median, and 48 queries sent 8 at once (`bge-small-en-v1.5`,
23 December 2026; other work ran on both machines, so read the ratios and not the milliseconds):

| where | onnxruntime's own number | with the limit |
|---|---|---|
| container, `--cpus=1`, on 8 cores | 194 ms; 2.50 s | 1 thread: 15 ms; 0.77 s |
| container, `--cpus=2`, on 8 cores | 87 ms; 0.99 s | 2 threads: 9 ms; 0.52 s |
| container, `--cpus=4`, on 8 cores | 16 ms; 0.48 s | 4 threads: 7 ms; 0.38 s |
| busy server of 128 cores, nothing limits the process | 57 to 72 ms; 0.87 s | set to 8 by hand: 8 ms; 0.13 s |

With many queries at once, one thread was faster still in the two larger containers (0.35 s with `--cpus=2`, 0.18 s with
`--cpus=4`), and slower for a single query with 2 CPUs (13 ms). A service that is always busy may set 1.

**Other libraries** need no setting. numpy's OpenBLAS starts its threads at import, one for each core that the CPU set
allows whatever the CPU limit is, but the service calls nothing that uses them: they sleep. The tokenizer keeps to both
limits by itself.

## What is on disk and how it is served

- **Files.** `emb-<docs sha256>-<embedder digest>.f32` sits next to `docs-<sha256>.jsonl`. The manifest
  gains `retrieval: {"mode": "hybrid", "embedder": <identity>, "artifact": <file>, "artifact_bytes",
  "artifact_sha256", "rrf_k": 60, "depth": 100}`. The docs sha256 covers the documents only.
- **Publishing.** The windows are embedded before the collection's lock is taken. A valid dense file
  already present for these units and this embedder is reused and never rewritten, because a reader
  may be loading it.
- **Loading.** The service reads the file the manifest names. It checks the file's size and sha256
  against the manifest, then its header against the units and the embedder.
  - The stored vectors are the index. Serving never rebuilds them to compare: re-embedding does not
    reproduce their bytes ([below](#does-it-retrieve-better)).
  - The query embedder comes from an `EmbedderPool` built from settings. It refuses an embedder whose
    identity differs from the recorded one (other model files, library versions or prefixes).
  - Any failure here is a source problem naming the embedder, never a silent BM25. An embedder that
    fails on a query fails that search (`search failed: EmbeddingError`).
- **Cache.**
  - Key `(tenant, collection, <docs sha256>+<dense file>@<its sha256>)`; a BM25 collection keeps
    `(tenant, collection, <docs sha256>)`.
  - Memory estimate: the BM25 estimate plus the dense file's bytes.
- **Identity** (a run's corpus_hash): `hosted:<tenant>/<collection>@<docs sha256>`, followed for a
  hybrid collection only by `+hybrid:<embedder digest>:<dense file sha256 prefix>:rrf_k=60:depth=100`.
  Two rankings of one docs version therefore never share it.
  - **The stored request does not say which ranking ran.** A hosted source's `retrieval` field in the
    request (and so in the stored run's request echo) accepts only `"bm25"` and defaults to it; it is
    the caller's input, not a report, and a run over a hybrid collection echoes `"bm25"` there. Read
    the ranking from the run's `corpus_hash` suffix (`+hybrid:...`), not from the echo.
- **GC and delete.** A superseded dense file is stamped and collected after `hosted_gc_grace_s`, like a
  superseded docs file. `collections delete` removes it with everything else.

## Cost

Measured on 18,771 passages (those of 2WikiMultiHopQA below) with vectors of 384 numbers, on an arm64 Mac that also did
other work, in December 2026. Expect other times on your machine.

- **Search**, p50 / p95 over 200 queries:
  - query embedding: 20 / 62 ms;
  - dense top 100: 10 / 23 ms;
  - BM25 top 100: 0.7 / 2.6 ms;
  - fusion: 0.1 / 0.4 ms;
  - a whole hybrid search: 33 / 73 ms (BM25 alone: 0.5 / 1.4 ms).
- **Memory.** 1,536 bytes per unit for the vectors, plus the file's header.
- **Publishing.** Embedding the 18,771 units took 1,866 s on the CPU.

The dense search is exact brute force, so it grows linearly with the units. That is the price of
scores that do not depend on a BLAS kernel.

## Does it retrieve better?

Yes: on three public question sets more of the right passages were among the first ten than with the search by words.

- **What was measured** (December 2026). The text of each question was searched, once, in the collection of all
  paragraphs of its question set. Each set marks the paragraphs that hold the answer. Recall at 10 is the share of
  those that were among the first ten found.
- **On what.** MuSiQue (212 questions), StrategyQA (581) and 2WikiMultiHopQA (3,063).
- **How to read it.** The brackets are 95% intervals of the difference, paired by question. "Decided" means that the
  interval excludes zero, also when it is computed again with other seeds.

| question set | recall at 10: words / dense / hybrid | hybrid − words | hybrid − dense |
|---|---|---|---|
| MuSiQue | 0.449 / 0.560 / 0.558 | +0.109 [0.081, 0.140], decided | -0.002 [-0.033, 0.030], not decided |
| StrategyQA | 0.660 / 0.757 / 0.747 | +0.087 [0.071, 0.106], decided | -0.009 [-0.027, 0.009], not decided |
| 2WikiMultiHopQA | 0.691 / 0.699 / 0.713 | +0.021 [0.016, 0.027], decided | +0.014 [0.008, 0.019], decided |

Among the first 5 and the first 20 the difference to the search by words is decided on every set too.

- **Hybrid is not better than dense alone on MuSiQue or StrategyQA**, among the first 5, 10 or 20. On 2WikiMultiHopQA,
  where dense alone is barely above the search by words, hybrid is above dense by a small margin (+0.009 to +0.017).
- **This is retrieval, not answers.** An agent sends several queries and reads what comes back. Whether its answers
  get better was not measured.
- **The marked paragraphs may favour the search by words**: those that share words with the question may have been
  marked more often. One embedder and one fusion were measured, and nothing was tuned.
- **The stored file is the index.** Embedding a sample of 500 passages again, one at a time, gave the same bytes for 124
  to 143 of them; the largest difference was 6.5e-4. That is why serving never rebuilds the file.

## Not verified

- An embedder at a provider (`litellm:...`) was checked against one real provider only, behind an
  OpenAI-compatible gateway, with a model of 768 dimensions: `pinq-seek index --embed
  litellm:openai/<model>@768` over three files, then three searches that share no word with the document
  they are about; each found it. A wrong dimension and an unknown model were refused with an error that
  names them. Its retries and its cost report were not exercised. Other providers are untested.
- Bit-identical scores for identical vectors are guaranteed by construction (float64 products, one row
  reduction per unit). This was tried with one numerical library (BLAS) only.
- `FastEmbedEmbedder`'s vectors depend on fastembed, onnxruntime and the model files, all three in its
  identity. A service with other versions refuses a collection embedded with these rather than mixing
  them. Embedding the same text again does not give the same bytes even on one machine.
- Whether answers get better.

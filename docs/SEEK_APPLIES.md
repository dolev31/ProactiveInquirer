# Q&D Seek: the applicability index (whose situation a passage applies to)

This index helps the [`dossier` format](SEEK_DOSSIER.md) find rules that bind a person although their words are not the
rule's words. A *collection* is a set of documents that you published with `pinq-seek index` or `up`; each can have such an
index of its own. `pinq-seek up --format dossier` makes it for you. With `pinq-seek index` you ask for it with
`--applies-to`. It is off by default, and a collection published without it has no trace of it.

## What it is

A person describes their situation in their own words: "there are abbey ruins on my field". The rule that
binds them uses other words: "scheduled monument". A search for the person's words does not find the rule.

When the collection is indexed, a model reads each passage and writes a few short phrases: the
circumstances that bring a person under it, and what such a person would say about themselves. These
phrases are indexed beside the text, in a field of their own. At question time the caller's situation is
looked up in that field. That lookup is a search by words (BM25); it calls no model. When the collection is
[hybrid](SEEK_HYBRID.md) (`--embed`), the phrases are embedded too, and the lookup ranks by words and by meaning, as
the text search does.

The phrases only lead to a passage. The search returns the passage's own text, title and address, exactly
as a normal search returns them, so the same passage is the same piece of evidence either way. The phrases
themselves are never returned, quoted, cited, logged or stored in a run.

## Turning it on

The caller `acme` must exist ([how to add one](SEEK_DOSSIER.md#for-a-service-that-others-call)). `pinq-seek` is
`.venv-seek/bin/pinq-seek` when you installed with `deploy/install.sh`.

```bash
export PINQ_SEEK_LLM_BASE_URL=https://your-provider.example/v1    # the service's own model settings
export LITELLM_API_KEY=...                                # or the variable PINQ_SEEK_LLM_API_KEY_ENV names
export PINQ_SEEK_MODEL_PRICES='{"a-model-it-has": {"input": 0.1, "output": 0.5}}'    # its rates, USD per million tokens
pinq-seek index ./my-docs --tenant acme --name kb --applies-to a-model-it-has --dry-run
pinq-seek index ./my-docs --tenant acme --name kb --applies-to a-model-it-has --applies-max-usd 5
pinq-seek collections show --tenant acme --name kb        # says which model wrote the index
```

| option or variable | meaning | default |
|---|---|---|
| `--applies-to MODEL` | build the index with this model; `none` for no index | `PINQ_SEEK_APPLIES_MODEL` |
| `--applies-max-usd USD` | never start a call that could bring this run's cost above this | no limit |
| `PINQ_SEEK_APPLIES_MODEL` | the model used when `--applies-to` is not given | unset: no index |
| `PINQ_SEEK_APPLIES_REASONING_EFFORT` | `none`, `low`, `medium`, `high`; `none` sends nothing | `low` |
| `PINQ_SEEK_APPLIES_CONCURRENCY` | calls in flight at once | 4 |

The model needs a price: the packaged table's, or yours in `PINQ_SEEK_MODEL_PRICES` (its rates, `"free"` or
`"unknown"`). Without one the command is refused, because an unpriced model would look free. With `"unknown"`,
`--applies-max-usd` is refused, because nothing could enforce it.

- **`--dry-run`** counts the passages and the calls. It makes no call and needs no key.
- **`--sync`** treats a change of the model, the prompt or the reasoning effort as a change. Publishing
  without `--applies-to` (and without the variable) removes the index, as `--embed` does for hybrid; the
  command says so.
- **With hybrid (recommended for a large library).** `--applies-to` and `--embed` can be given together. The
  collection then has one more file, the vectors of the phrases, and the lookup finds a rule whose phrases
  share no word with the person's. With a local embedder nothing leaves the machine. With a remote one
  (`litellm:`), the phrases are sent to it at indexing time, as the passages are, and each looked-up sentence
  of the situation is sent to it at question time.

Searching it: the collection's `search` tool takes a third argument, `{"query": "...", "k": 5,
"applies_to": true}`. Without it, or with `false`, the search is the normal one. On a collection with no
index, `true` is an error, never a silent normal search. The [`dossier` format](SEEK_DOSSIER.md) sends the
argument: it looks up the need and each sentence of the caller's situation. No other format does.

## What it costs

One call covers up to 4 passages. A passage is a window of at most `PINQ_SEEK_UNIT_CHARS` characters (1,200
by default), so a long document is several passages. The command prints the number of calls it expects before
the first one, and after the last one the calls, the tokens and the recorded cost. The recorded cost is
tokens times the price table; a failed attempt that a provider bills without reporting is not in it.

A reply in the wrong form is asked for once more, and a passage that a reply left out is asked about once
more, alone. So the number of calls can be higher than the number printed first.

**Nothing is paid for twice.** The command asks only about passages whose title and text are not already covered
by the published version, under the same model, prompt and effort. (The title of a local file's passage begins
with the file's path in the folder, so renaming a file asks about its passages again.) If the command is interrupted, or stopped by the limit, the replies already received are kept beside the collection,
and the same command asks only for the rest. Interrupting it (Ctrl-C) waits for the calls in flight, because
they are paid for; killing the process loses them, at most `PINQ_SEEK_APPLIES_CONCURRENCY`.

**The limit** is checked before each call against the most that call could cost, so it stops a little early
rather than a little late. It counts this run of the command only, not earlier ones.

At question time there is one more keyword index in memory. It is counted in the collection's memory
estimate at the same rate as the text (`PINQ_SEEK_HOSTED_CACHE_BYTES`).

## What leaves the machine

**The title and text of every passage that is not already covered are sent to the model you name**, at
`PINQ_SEEK_LLM_BASE_URL`, when you run the command. The command prints the model and the host first. For local
files the title contains the file's path within the folder, so that is sent too. Document ids and addresses
(`uri`) are not. At question time nothing is sent for this, unless the collection was embedded by a remote
embedder (see "With hybrid" above).

## When it fails

The collection is published whole or not at all. If any passage ends without its phrases, nothing is
published, the version that was there stays, and the command exits with 2 and names the passages. Five failed
calls in a row stop it.

A model may say that a passage applies to nobody (a page of numbers, an empty form). That is accepted only when
the passage was shown alone, and the command lists those passages. They are never found by situation; the normal
search still finds them.

## What is kept of a reply

The passages are untrusted text: each is fenced and cannot open or close a fence, as in the service's other
prompts. A reply is not trusted either. Before it is indexed:

- every token with a digit is removed (of "15-year-old son" the words stay), and so are letter codes such as
  AB-CD, currency signs, web and mail addresses;
- a phrase that copies more than 48 characters of its passage is dropped;
- a phrase is cut to 160 characters, and at most 5 + 8 phrases and one name of an organisation are kept.

An amount written out in words is not recognised. Neither is a code that is a single word of letters.

## On disk and in the identity

- **File.** `applies-<docs sha256>-<digest>.jsonl` next to the docs file: a header, one line per passage, and a
  closing sha256. The digest names the model, the prompt's sha256, the reasoning effort and the version of the
  rules above. The manifest records its name, size and sha256 under `applies`.
- **Loading** checks the file against the manifest and the passages. A damaged file, or one made for other
  passages, makes the collection an error, never a collection without the index. As with hybrid, the server
  must use the `PINQ_SEEK_UNIT_CHARS` the collection was published with.
- **Identity** of a run's corpus: `+applies:<digest>:<file sha256 prefix>` after the docs sha256 (and after the
  hybrid suffix, when there is one).
- **With hybrid**, the vectors of the phrases are a second dense file, `emb-<digest>-<embedder digest>.f32`,
  recorded in the manifest under `applies.dense` and checked in the same way. The identity then ends with
  `:dense:<its sha256 prefix>`. The digest is of what was embedded, so other phrases are another file.
- **Cleaning up.** A superseded file is removed after `PINQ_SEEK_HOSTED_GC_GRACE_S`, like a superseded docs file.
  The replies of an unfinished build (`applies-<digest>.partial`) are removed when it is finished, or after 7
  days. `collections delete` removes everything.

## What is known, and what is not

**One small measurement, of the first version.** It was made on 41 invented cases over 417 passages, with
gpt-oss-120b writing the phrases. In 13 of the cases the rule is triggered by a detail of the person's situation.
The need and each sentence of the situation were searched separately, and the first 3 passages of each counted. That
found the needed document in 0.69 of those 13 cases, against 0.15 when the passages' own text was searched the same way. The
replies of the model, run through the present code with the removals above, give the same 0.69. These cases were used to
choose the design, so the numbers are a hint and not a result.

**One check by hand** of the command (22 December 2026, gpt-oss-120b, 7 one-paragraph passages written for it). The build took 2 calls, 1,367 prompt and 1,785 completion tokens. Of 4 situations, 3
had the intended passage in the top 2. "I rent my flat on airbnb when I am abroad" found the subletting rule
first, with no word in common with it; the normal search did not return it. The fourth did not: for "my field
has old abbey ruins and I want to put up a shed there" the model had written of stone circles, castles and Roman
walls, and the monuments rule was not in the top 2. The index finds only what the model thought to write.

Not known yet:

- how much it finds by itself on documents and situations that nobody looked at while building it, or on real ones. In the
  tests of the `dossier` format ([SEEK_RESULTS.md](SEEK_RESULTS.md)) the published collections had this index together with
  the other searches, so they do not show its own part;
- how the present prompt compares with that of the first version: its instructions are nearly the same, but it adds the
  fences and was not measured on those cases;
- how other models do at writing the phrases;
- how often a situation leads to passages that do not apply;
- anything about languages other than English.

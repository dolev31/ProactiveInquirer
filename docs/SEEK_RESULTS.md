# What was measured about Q&D Seek, and what was not

Read this page before you decide how far to trust Seek. It has the results against Seek as well as the ones for it.
These are measurements of the service (`src/pinq_service`), made in December 2026. They are not results of the
paper.

- [How to read the numbers](#how-to-read-the-numbers)
- [Rules that apply although nobody asked](#rules-that-apply-although-nobody-asked)
- [Questions that somebody asked](#questions-that-somebody-asked)
- [Search by words and by meaning](#search-by-words-and-by-meaning)
- [Load](#load)
- [What is not known](#what-is-not-known)
- [Provenance](#provenance)

## How to read the numbers

- A number such as 0.71 is a share: 71 of 100.
- **[low, high]** is a 95% interval of the difference, from a paired bootstrap over tasks (BCa). "Decided" means that the
  interval excludes zero, also when it is computed again with three other seeds. "Open" means that it does not. Open is not
  "equal".
- The intervals cover the choice of tasks, not a second run. One configuration run twice moved a share by up to 0.025.
- **Sealed** means that nobody had seen the cases, and that the rule for the verdict was written down before they were opened.
  **Development** means that we also worked on those cases, so the number is a hint and not a claim.
- Nothing is corrected for the number of comparisons.

## Rules that apply although nobody asked

A person asks one thing, and a rule in the documents that nobody mentioned decides their case. This is what the
[`dossier` format](SEEK_DOSSIER.md) is for.

### Real pages (sealed, 23 and 24 December)

ConditionalQA: people read a page of www.gov.uk, wrote a question with a person's situation, and marked the conditions under
which each answer holds. A model judged whether a reply tells a condition.

| | conditions told | the answer |
|---|---|---|
| **The default order of the dossier**, 174 questions, four agents | | |
| with Seek | **0.845** | |
| the agent's own plain search | 0.693, difference +0.166 [+0.123, +0.212] | |
| **The order before it**, 292 questions, two agents | | |
| with Seek | **0.837** | 0.882 |
| the agent's own plain search | 0.720, difference [+0.066, +0.172] | 0.837, difference [+0.010, +0.077] |
| the agent told to work out what else applies, and to search for it | 0.829, difference [-0.038, +0.054], open | 0.890, difference [-0.039, +0.017], open |

- **A thorough search of the agent's own is not shown to be worse.** It read more text (17,564 characters in 6.7 calls, against
  11,410 in one) and mentioned more rules in total (10.5 a reply, against 8.4).
- **Part of the lead over the plain search is only more text.** On development questions a search that returned as much text as Seek
  closed more than half of it. The rest stayed: 0.823 against 0.755, +0.061 [+0.026, +0.100].
- Seek costs more. On those questions a reply took about 40,900 tokens with Seek, the agent's and Seek's together, and 5,200 with
  the wide search.

### Invented cases, many agents (sealed, 22 December)

130 invented cases, 50 of them with a rule that only the person's situation implies.

| | rules told | the question itself |
|---|---|---|
| **The released code**, a service of open models only, three agents | | |
| with Seek | **0.893** | 0.982 |
| the agent's own search | 0.013, difference [+0.793, +0.927] | 0.982, difference [-0.031, +0.013] |
| told to work out what else applies, and to search for it | 0.053, difference [+0.753, +0.893] | 0.995, difference [-0.044, 0.000] |
| **The version before**, nine agents | | |
| with Seek | **0.893** | 0.989 |
| the agent's own search | 0.018, difference [+0.824, +0.911] | 0.977 |
| told to work out what else applies, and to search for it | 0.189, difference [+0.638, +0.762] | 0.997, difference [-0.020, -0.003] |

- **The question itself can suffer.** The bar was "no worse by 0.05". The averages meet it. By themselves, each of the three agents
  of the released code misses it (1, 5 and 1 lost answers of 130), and so do three of the nine agents before.
- A tenth agent was withdrawn by its provider before its Seek arm. With its missing cases counted as failures, as the first
  declaration says, the earlier test misses the same bar.
- The released code was run on cases that the version before had used, so its rows are a second look.

## Questions that somebody asked

Here the task has one asked-for answer, and nothing is hidden. Public multi-hop benchmarks, graded by comparing strings.

**Against one search with the same question, Q&D answers more.** The service alone, no agent. Claude Haiku 5.5, prompted, is the
questioner; gpt-oss-120b is the drafter and the answerer; 200 tasks and two seeds each.

| right answers, Q&D minus one-shot retrieval | MuSiQue | StrategyQA | 2WikiMultiHopQA |
|---|---|---|---|
| as each ships | +0.238 [+0.183, +0.295] | +0.155 [+0.090, +0.218] | +0.278 [+0.210, +0.348] |
| with the same amount of evidence | +0.155 [+0.103, +0.210] | +0.105 [+0.045, +0.165] | +0.205 [+0.138, +0.273] |

**Against an agent that searches for itself, Seek mostly gains nothing, and some agents do worse.** The `citing` format over MCP, 181
tasks of StrategyQA and 200 of 2WikiMultiHopQA:

| right answers, with Seek minus the agent's own search | StrategyQA | 2WikiMultiHopQA |
|---|---|---|
| gpt-oss-120b | **-0.083** [-0.144, -0.039] | **-0.065** [-0.125, -0.020] |
| Claude Haiku 5.5 | open | **-0.070** [-0.130, -0.025] |
| gpt-5-mini | open | open |
| qwen3-next | **-0.072** [-0.149, -0.006] | **+0.075** [+0.005, +0.135] |
| Claude Sonnet 5.5 | open | not run |

- **An agent with no search at all gains a lot:** +0.220 to +0.650 on 2WikiMultiHopQA for the first four agents, all decided. Its own
  search gives it as much.
- With the trained questioner in Seek, gpt-oss-120b is level with its own search on MuSiQue (0.000 [-0.065, +0.055]) and StrategyQA (-0.035
  [-0.120, +0.040]), and worse on 2WikiMultiHopQA (**-0.085** [-0.145, -0.040]).
- On MuSiQue the dossier's default order is level with the agent's own search: -0.022 [-0.051, +0.010], and +0.002 [-0.029, +0.033] in a
  second draw.
- So give Seek to an agent for what it would not think to look up, or when it has no good search of its own. Do not put it in the
  place of a search that works.
- The `brief`, `evidence` and `linked` formats and the `also_needed` block are options. None was shown to be better than the
  default for agents in general, and `also_needed` was not shown to help on these benchmarks.

## Search by words and by meaning

[Hybrid search](SEEK_HYBRID.md) against word search (BM25): how often the first ten passages contain the ones that the dataset marks.
No model answered anything here.

| recall at 10 | MuSiQue | StrategyQA | 2WikiMultiHopQA |
|---|---|---|---|
| words | 0.449 | 0.660 | 0.691 |
| meaning | 0.560 | 0.757 | 0.699 |
| both | 0.558 | 0.747 | 0.713 |
| both minus words | +0.109 [+0.081, +0.140] | +0.087 [+0.071, +0.106] | +0.021 [+0.016, +0.027] |

## Load

A stand-in for the models that replays stored delays, so this measures the service and not a provider. 24 and 25 December.

- One process, 32 requests at once for 30 minutes: the service adds 0.24 seconds at the median and 0.71 at the 95th percentile.
- Nothing of one tenant reached another: 0 hits in 1,087,099 replies.
- After a kill, every request with an idempotency key was answered when it was repeated, and no key ran twice.
- Three replicas over one shared store: 0.49 and 1.57 seconds at 32 requests at once. **At 96 at once they miss our limit** (3.22 and
  10.7 seconds).
- The container on amd64 with four processors: 0.27 and 1.24 seconds. **On machines that are crowded by other work it is much slower**
  (up to 3.31 and 6.13 seconds).

Measure your own deployment with [`scripts/seek/load.py`](SEEK_EVALUATION.md).

## What is not known

- How Seek does on the questions of a real team. Nobody has used it in production, and no person has graded the results above.
- How the trained questioner does with the formats other than `citing`.
- Kubernetes on several nodes, and with the trained questioner on a GPU. CI tries the manifests on one node, with a stand-in for
  the models.
- Load with a real model provider.
- Libraries larger than 12,800 passages in the `dossier` format.
- Answer quality over scanned, encrypted or badly formed PDFs.

## Provenance

The run records are not in this repository. Each row above was copied from a record that names its declaration, its code version and
its run ids.

| section | scorer | graph version | run ids, or their digest |
|---|---|---|---|
| Real pages, 292 questions | Gemma 4 31B as the judge; Mistral Large 3 gives the same verdict | none | `needs_cb21db86b3153e873514e2c1`, `needs_1de080980a374bfda1a967a1`, `needs_3a600b905df0ef5e8e06d544`, `needs_2e9a2816dc5b9da940570e38`, `needs_97320ffc1d953d3bd5516ad1`, `needs_6fe81cad4db628eaeb42875b` |
| Real pages, 174 questions | Gemma 4 31B as the judge, no second one | none | digest of the claims file `639d031e` |
| Invented cases, many agents | `seek-needs-grader-v1` | none | Seek arms of the released code: `94507190315b14ca`, `e936a59d88ceff1e`, `0469e8d326bc0a8c` |
| Q&D against one-shot retrieval | `scorer_hash` `e82c7458` | v1 | `32a4559d720ad1f3`, `c469e42f3893498f`, `d48c113cc37e13d2` |
| Seek against an agent's own search | `617b0d99`, for Sonnet 5.5 `e6143ccd` | v1 | with Seek and own search: gpt-oss-120b `48888919a0191c52`, `20295f757f077389`; Haiku `7720dca86c9affe4`, `617b433d2b76f6ae`; gpt-5-mini `1401fc5d7faaa7fc`, `8f986329095f1953`; qwen3-next `feabfe30cf5a28e9`, `d8ef78252592583d`; Sonnet `676dd95930ce70bf`, `23d4a36e21b222b7` |
| The same with the trained questioner | `e82c7458` | v1 | `6a33ab9884e6fb6e` |
| MuSiQue, the dossier's default order | `cd01b5d3` | v1 | second draw: `e2d7cfd9383b4a58`, `6625275098a41701`, `53b4576ffb1158c0`, `56eaea2b2b9714e0` |
| The `evidence` format ([its page](SEEK_EVIDENCE_FORMAT.md#what-was-measured)) | `32ad0a58`, for StrategyQA `e6143ccd` | v1 | gpt-oss-120b, its own search, `citing`, `evidence`: `3baa45ee9afbf4f2`, `7de5353032ba9631`, `d6d779b4a3eec26f`; Haiku `5249d27463cb61a8`, `dc9f09439042a74d`, `116ccfcf0c48bbb7`, on StrategyQA `1d07c4d9e77aeac4`, `3b1485e73e3e4454`, `e418a658a22b2efe` |
| The `linked` block ([its page](SEEK_LINKED.md)) | `seek-needs-grader-v1` | none | Haiku, `citing` and `linked`: `ace23d514dee0a0f`, `4ee4aaeeeb8bbc1d` |
| Search by words and by meaning | `hybrid-recall-v1` | v1 | `hybrid-retrieve:musique@5192e5efd2368d26`, `hybrid-retrieve:strategyqa@00f6754e4c342d82`, `hybrid-retrieve:wiki2@07b6948696c3dc8b` |
| Load | a stopwatch: seconds of one machine, no evidence about answers | none | none |

Any other figure in the guides comes from a development run or a single check by hand. Take it as a hint and not as a claim.

A 16-digit id is the start of the sha256 of a run's sorted list of run ids.

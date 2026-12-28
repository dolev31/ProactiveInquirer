# Q&D Seek: the `dossier` format

An answer to what your agent asked, and what else the sources require of this person that the agent did not
ask about.

A user says: "I want to turn my garage into an office. The house is next to the river." The agent asks which
form to file. The form is easy to find. The rule that floors near the river must be raised is in another
document, under another name ("Fluvial Inundation Area"), and nobody asked about it. A search returns the
form. The dossier returns the form and the floor rule, with the sentence that says so.

- [Turn it on](#turn-it-on)
- [What comes back](#what-comes-back)
- [How a request runs](#how-a-request-runs)
- [What code checks](#what-code-checks)
- [When a step fails](#when-a-step-fails)
- [Controls](#controls)
- [Time and cost](#time-and-cost)
- [What it does not do](#what-it-does-not-do)

## Turn it on

- [On your machine, in one command](#on-your-machine-in-one-command)
- [Ask it a question](#ask-it-a-question)
- [For a service that others call](#for-a-service-that-others-call)

### On your machine, in one command

You need this repository, Python 3.12 or 3.13, a folder of documents (`.txt`, `.md`, `.jsonl`, `.html`,
`.pdf`), and the URL and key of a model provider with an OpenAI-compatible API.

<!-- check: up -->
```bash
sh deploy/install.sh .venv-seek .         # once: a new environment with `pinq-seek`; needs access to PyPI
export LITELLM_API_KEY=...                # your provider's key
.venv-seek/bin/pinq-seek up ./my-docs --base-url https://your-provider.example/v1 --model a-model-it-has --price unknown --format dossier
```

- **`--model`** is the model's name as your provider lists it. It is used for every step. Without it `up` tries its
  default models; if the provider does not list them, it stops and prints the names that the provider has.
- **`--price unknown`** says that you have not told Seek what the model costs, so `usage` counts its calls and
  gives no amount. The other values are in
  [SEEK_CONTROLS.md, Models and the provider](SEEK_CONTROLS.md#models-and-the-provider).
- **The first run** calls the model once for every four passages of your documents, to write the
  [applicability index](SEEK_APPLIES.md). It prints the number of calls before the first one. Later runs ask
  only about new or changed passages.
- **When it is ready**, it prints what your agent needs, with your address and key file filled in: two `export`
  lines, an `.mcp.json`, a command for Claude Code, a Python snippet and a `curl` line. All of them already ask
  for the dossier. Leave it running and paste them in a second terminal.
- **Ctrl-C** stops it. Run the same command again after you change the documents: it keeps the key and indexes
  what changed. Everything it keeps is in `var/seek/`, which git ignores.
- **A larger folder** (roughly a hundred pages or more) should also be searched by meaning, not only by words.
  `up` does that by itself once this is installed: `.venv-seek/bin/python -m pip install fastembed`
  ([SEEK_HYBRID.md](SEEK_HYBRID.md)). The container image has it only when built for it
  ([In the container image](SEEK_HYBRID.md#in-the-container-image)).

### Ask it a question

These are the lines that `up` prints, with a real question. They read the two variables that it tells you to
export, `SEEK_URL` and `SEEK_API_KEY`.

**Python.** In your agent's environment (Python 3.10 or later): `pip install ./clients/python`, from this
repository.

<!-- check: python -->
```python
import os

from pinq_seek_client import SeekClient, SeekTool

with SeekClient(os.environ["SEEK_URL"], os.environ["SEEK_API_KEY"]) as seek:
    tool = SeekTool(seek, answer_format="dossier")
    # tool.spec("openai") or tool.spec("anthropic") is the definition to give your model
    print(
        tool.run(
            {
                "need": "Which form do I file to turn my garage into an office?",
                "context": "The house is next to the river. It has one floor.",
            }
        )
    )
```

[SEEK_CLIENT.md](SEEK_CLIENT.md) has the typed result and the adapters for agent frameworks.

**MCP.** Save this as `.mcp.json` in your agent's project. The format is part of the address, so the agent's
model cannot change it. The key stays in your environment, so the file is safe to commit.

<!-- check: mcp -->
```json
{
  "mcpServers": {
    "qd-seek": {
      "type": "http",
      "url": "${SEEK_URL}/mcp?format=dossier&listing=agent",
      "headers": {"Authorization": "Bearer ${SEEK_API_KEY}"},
      "timeout": 120000
    }
  }
}
```

Claude Code reads this file; start it from the shell that has the two variables, after
`export MCP_TOOL_TIMEOUT=120000` (it gives up after 60 seconds otherwise). Other clients have their own file, with
the same address and header: [SEEK_QUICKSTART.md, Connect your agent over
MCP](SEEK_QUICKSTART.md#3-connect-your-agent-over-mcp).

**HTTP.** The format is a field of the request. This is `question.json`:

<!-- check: http-body -->
```json
{
  "need": "Which form do I file to turn my garage into an office?",
  "context": "The house is next to the river. It has one floor.",
  "want": {"format": "dossier"}
}
```

<!-- check: http -->
```bash
curl -s "$SEEK_URL/v1/seek" -H "Authorization: Bearer $SEEK_API_KEY" \
  -H "Content-Type: application/json" -d @question.json
```

**Pass the situation.** `context` is what the caller knows about the person: who they are, where, what they
have, what they plan. The tool's description asks the agent for it. A request without `context` works, but
only documents that the answer's own sources name can then be found beside the answer.

### For a service that others call

What `up` does, one command at a time, for a caller named `acme`:

<!-- check: service -->
```bash
export PINQ_SEEK_PROFILE=gateway
export PINQ_SEEK_LLM_BASE_URL=https://your-provider.example/v1
export LITELLM_API_KEY=...                                         # your provider's key
export PINQ_SEEK_ANSWER_NONCE_SECRET="$(python3 -c 'import secrets; print(secrets.token_urlsafe(48))')"
for role in QUESTIONER DRAFTER ANSWERER ROUTER; do export "PINQ_SEEK_${role}_MODEL=a-model-it-has"; done
export PINQ_SEEK_MODEL_PRICES='{"a-model-it-has": "unknown"}'

.venv-seek/bin/pinq-seek tenants add --id acme --key-file acme.key --generate-key   # acme's API key
.venv-seek/bin/pinq-seek index ./my-docs --tenant acme --name kb --default --applies-to a-model-it-has
.venv-seek/bin/pinq-seek doctor                                    # every check, and how to fix it
.venv-seek/bin/pinq-seek serve --port 8080
```

- **`--applies-to`** makes the applicability index, which connects a person's words to a rule's words. It is
  optional; without it the format still works, on the other searches alone.
- **`--embed fastembed`** on the `index` line lets both searches match by meaning as well as by words, with a
  small model that runs on your machine. Leave it out for a small library. It needs
  `.venv-seek/bin/python -m pip install fastembed`, and `PINQ_SEEK_EMBED_CACHE_DIR` set to a directory that stays
  ([SEEK_HYBRID.md](SEEK_HYBRID.md)).
- **The caller** needs the address and the key in `acme.key`, and asks as above. `serve` listens on this machine
  only (`--host`); for an address that others reach, see [SEEK.md, Deployment](SEEK.md#deployment).

## What comes back

Over MCP the agent reads text, in the order it needs it:

1. the answer, with `[E#]` markers;
2. what else applies: one instruction each, and the source's own sentence, with what could change the outcome first;
3. what was asked that the sources do not say;
4. what only the user can say, when it decides which rule applies;
5. what was not done, when a step was cut or failed;
6. the passages the first two parts cite.

Over HTTP the same is in fields. `answer` is as in the `citing` format. `dossier` has:

| field | meaning |
|---|---|
| `status` | `ok`; `fallback`: the passages were not judged, and `evidence` has them as the `evidence` format would; `no_evidence`: nothing was found |
| `complete`, `not_done` | false when a step was cut, failed or skipped, and one sentence for each |
| `checks` | what else applies: `verdict`, `instruction`, `quote`, and the passage (`evidence_id`, `label`, `doc_id`, `title`) |
| `settled` | the passages state everything the need asks for: the assessor's judgement, and false whenever the answer cites no passage, cites one that does not exist, or has a value in `unverified_values`. When it is false, treat the answer as a lead, not as a fact |
| `missing` | what the need asks that no passage says |
| `ask_user` | what only the user can say and what decides which rule applies, each as a short question |
| `unverified_values` | numbers and codes in the answer that stand in no passage and not in the request |
| `passages_found`, `passages_screened` (sorted), `passages_judged`, `passages_cited`, `passages_shown`, `verdicts` | counts |
| `dropped_unquoted`, `dropped_repeated`, `dropped_over_limit` | checks that were not returned, and why |

A check's `verdict` is `applies` (this case falls under it), `maybe` (its condition could be met, but the
request does not say; the instruction starts with "If"), or `answers` (it belongs to what was asked and the
answer does not say it).

## How a request runs

Three model calls have names on this page. The *planner* names the searches that are still missing. The *assessor* gives
every passage a verdict and writes the answer. The *backup* is a second model that is asked when the first one fails.
The *Questioner* and the *Drafter* are the roles of the other formats: one asks questions one at a time, the other keeps
a running draft between them. Names in capitals are settings of the service: `DOSSIER_MAX_PASSAGES` is the variable
`PINQ_SEEK_DOSSIER_MAX_PASSAGES` ([Controls](#controls)).

1. **The need, word for word,** is searched first. Its passages are always read, so the caller never works
   from less than its own first search.
2. **The situation** is looked up in the applicability index: the need, and each circumstance, which is a
   sentence, or a part of a sentence that lists several ("small supplier, first contract, customer is a
   ministry"). Each finds up to 30 passages, and the best of all of them are kept, 150 at most: with 4
   circumstances all 30 of each, with 12 about the first 11. No model is called.
3. **The follow-up.** One model call names the searches still missing, in two lists: up to 6 for the rules that
   the person's case could trigger, each in the words an official text would use, and up to 3 for the request
   itself. They are sent together. A search about the case is sent twice, with and without the organisation's
   name: the rule can be a regulator's or an insurer's, and a search with the name ranks the organisation's own
   pages first. A document that the need's own passages refer to ("subject to the conditions in ...",
   "see ...") is looked up by name in any case, up to 4 of them: a program finds the reference, so it does not
   depend on the model.
4. **The verdicts.** Everything found is judged: about 190 passages in a library of some thousands, at most 300
   (`DOSSIER_MAX_PASSAGES`). A rule about the person's case often stands far down, because its words are not the
   person's, and an agent would not want so many in its own context. Several calls judge 40 passages each, side by
   side (`DOSSIER_ASSESS_PART`), so the wait is that of the slowest. Each gives every passage a verdict, says
   whether it could change what the person gets or must do first, and writes an answer. Before it, a program lists
   which passages name which, by title, code or file name, and the model is shown that list. The first call has the
   passages that the searches ranked first. When that one does not settle the request and another has an answer too,
   what may matter is read once more, together.
5. **The sort,** only for a service that asks for one (`DOSSIER_SCREEN_PASSAGES`). It comes before the verdicts, for
   an assessor that is dear to run: the 20 passages that the searches ranked first are always judged, and so are the
   ones that those refer to; the others are sorted by a short model call for every 30, which keeps what may matter.
6. **The checks,** in code. If the passages settle the request, this is the result.
7. **What is missing,** only when they do not. What the verdicts say is missing (at most 4 things) is searched for at
   once, each in the words it is named with, without a model. One last call reads what may matter, up to 40 passages of it
   (`DOSSIER_ASSESS_PART`; 0: all of it), and up to 20 that those searches found on top; it judges only the latter, and
   answers. When more than 40 may matter, those that an earlier answer cites come first, then those that answer, then the
   best ranked; the others keep their verdict.
8. **The Questioner,** only where the operator allows it questions (`DOSSIER_MAX_QUESTIONS`, 0 unless set), and only when
   something that a document would state is still missing, or there is no answer, or the last call failed. It does not ask
   for what only the person can say. It asks one question at a time, as in every format. Then one more such call reads what
   it found. If nothing new was found, or that call fails, the first reading stands. When it finds no
   answer and the first one had one, see [An earlier answer](#an-earlier-answer).

Nothing is left out without a word. `not_done` says how many new passages were not read, and names a last call that
failed and a search for what is missing that the time or the cost limit did not allow; `complete` is false then. No more
passages are judged than `DOSSIER_MAX_PASSAGES`, and none that mattered loses its place to a new one.

**More rounds.** `DOSSIER_MISSING_ROUNDS` (1 to 4; 1 is the default) lets the last call be followed by another search and
another last call. This is for facts that stand behind each other: "where was the head of her employer born" can be looked
up only when the employer is known, and then the head. After a last call that is not settled and names something missing
that was not searched for yet, that is searched for, and one more last call reads what may matter and what is new, by the
same rules. A passage that a last call has read is not new again. The rounds end when the request is settled, when nothing
new is named or found, or when the time, the cost limit or the limit of tool calls allows no other; `not_done` names such
a limit. What a reading names as missing for the first time when the rounds are used up is not searched for: it stands in
`missing`. They come before the Questioner and not after it. What they gain and cost has not been measured.

### An earlier answer

A later reading, or the call that reads together what may matter, can find no answer where an earlier call had one. What
the caller gets depends on what that later reply says of the passages that the answer cites:

- **It calls one of them "no": the answer is withdrawn.** The form it named was withdrawn since, or belongs to another
  case. The result has no answer: `answer.text` is empty and `hedged` is true. `warnings` says that an earlier answer was
  withdrawn after more was read, and so does the answer's line in the text. A passage that only answered follows the later
  verdict; a rule that applied stays among the checks, with its passage.
- **It says nothing against them: the answer stands**, with its passages, and is told as what it is. `hedged` is true,
  `settled` and `complete` are false, `not_done` says so, and in the text the answer's own line starts with "Answer, of an
  earlier reading; a later reading of more passages gave none, so check it:". `missing` is what the reading that gave the
  answer named, and then what the later ones named, each thing once. With `directed` it counts as no answer when it is
  decided whether the Questioner asks.

Only an answer that cites a passage can stand. A passage that it cites is always read again: at the limit of
`DOSSIER_MAX_PASSAGES` one that did not matter gives it its place. So no such sentence is told without its source.

With `directed` this goes for every answer: one that cites no passage ("The passages do not say.") counts as none. An
earlier answer then stands or is withdrawn as above; without one, the result says that the passages do not answer the
request. What the reply names as missing is kept. In the other orders such an answer is told, never as settled.

**Steps and calls.** Without questions, the default, a request takes at most three steps of model calls in
a row: the plan, the verdicts, the last call. That is 2 + `DOSSIER_MISSING_ROUNDS`, so up to six with four rounds. A service
that sorts first (`DOSSIER_SCREEN_PASSAGES`) has one step more, and one with [pages that tell how](#pages-that-tell-how) one
more, which comes last. One call a step is the rule. A reply that is not in the form asked for is asked for once more. When the model fails, or its second reply is no
better, the backup model (`DOSSIER_BACKUP_MODEL`) is asked in the same way. So a step is at most four calls, the pages'
step, which has no backup, at most two, and the three steps with pages at most fourteen. A request that fails on its way
to a backup, or to a model that has none, is also sent again (`LLM_MAX_ATTEMPTS`). Plan with the request's deadline, not
with these numbers: it binds them all, and a step for which too little time is left is not started.

Without questions, a request that finds nothing ends there. When neither the request's own words nor the plan's searches
return a passage, no reading takes place, nothing is named as missing, no page that tells how is looked for, and the
result says `no_evidence`: "Nothing was found in the sources: try other words, or search yourself." `complete` is true
when every search was made. With questions the
Questioner would try once more in other words. This can matter where the user's words and the library's are far apart and
the index has no vectors: write the need in the library's words, add vectors (`--embed`), or let it ask (`DOSSIER_MAX_QUESTIONS`).

**As it is set by default, this format runs neither the Questioner nor the Drafter.** The planner writes the searches and the assessor reads; no
question is asked and no answer is drafted between questions. To have that loop back, set `DOSSIER_QUESTIONER=auto` with
`DOSSIER_MAX_QUESTIONS=8`. The other formats are not changed: there the loop runs as before.

**The other orders.** With `DOSSIER_QUESTIONER=auto` the Questioner asks whenever the passages do not settle the request, at
most 8 questions, and steps 4 to 6 run once more over everything. The second reading adds to the first: what mattered then is always read
again, and a rule that applied then stays, whatever the second says of it. `DOSSIER_QUESTIONER=always` is the third order:
the Questioner first, then steps 3 to 6 once.

## What code checks

The model's reply is not believed; it is checked.

- A check is returned only with words that stand in its passage. `quote` is cut from the source, widened to
  whole sentences, never copied from the model; "…" marks a cut in a very long sentence, whose beginning is
  always kept. A check whose quote is not there is dropped and counted. When a part of the quote is made up,
  the part that stands there is returned without the instruction.
- A sentence of an instruction that names a number or a code that neither its passage nor the request has is
  not returned. A code counts only when it stands there whole: "HR-204" does not hold "R-204", and
  "204-EXT" does not hold "204". A value made of several numbers ("10-20", "9:30", "2024-05-01") counts when
  one passage, or the request, has it whole or written another way: a range ("from 10 to 20"), a time, or a
  date with its month as a number or a name. Its numbers do not count when they only stand in the same text.
- The checks that could change the outcome come first (who qualifies, what must be done or held first, a deadline,
  what makes it void), then the others; among each, what applies before what may. `DOSSIER_MAX_CHECKS` cuts the
  end of that list, and `dropped_over_limit` says how many. Whether a rule decides is the model's word.
- A check is a repeat, and is dropped and counted, only when the answer cites its passage and has every number
  and code in it.
- Numbers and codes in the answer that stand in no passage are listed in `unverified_values`.

Not checked by code: a number written as a word ("thirty days"), the month's name beside a day that does
stand there, and whether an instruction says what its quote says. That is why the quote is always beside it.

The need, the situation and the passages are data in every prompt. They are fenced, and text in them that
looks like a label or a fence is made harmless, as in the other formats.

## When a step fails

| what fails | what the caller gets |
|---|---|
| one model, not the service | the same, from the backup model (`DOSSIER_BACKUP_MODEL`, by default the answerer's). An empty reply counts: it is what a provider's content filter sends, and a plain question about a hazardous material can meet one. A reply that is not in the form asked for, or that judges none of the passages it was shown, is asked for once more first |
| one model hangs | the same: a role's own model gets at most 60% of the time left, a second try included, and its backup the rest. When no backup will be asked (it has none, `max_cost_usd` is reached, or it is a second reading) it gets all of it. Two roles have their backup beside them, asked at 60% too. The verdicts: the chosen model is still waited for, up to 40 seconds or the deadline, and the backup's are used only when its own do not come. The plan: the first of the two to come is used, within 25 seconds |
| the second reading, after questions | the first one, and a sentence in `not_done`. The backup model is not asked for it: a finished result by the chosen model is better than another model's in the seconds left |
| a search: the request's words, the situation, a follow-up, a question | the rest, and a sentence in `not_done` that names which one and why |
| a situation with more sentences than `DOSSIER_SITUATION_QUERIES`, or one sentence of over 300 characters | the rest, and a sentence in `not_done` that says how many were left out or cut |
| the follow-up call, on both models | the rest, and a sentence in `not_done` |
| the sort, or one of its calls, when there is one | the passages the searches ranked first, and the others in the searches' order while there is room (`DOSSIER_MAX_PASSAGES`); what was not read is counted in `not_done`. That is after the backup model was tried, for that part alone; a part with its backup takes 25 seconds at most |
| one of several verdict calls, on both models | the others' verdicts, and how many passages were not judged, in `not_done` |
| the call that reads together what may matter, on both models | with `DOSSIER_QUESTIONER=auto`, the answers of the calls that judged a part each, one after the other; with `directed`, those too, and what was missing stays named; and a sentence in `not_done` |
| a later call or reading finds no answer where an earlier one had one | the earlier answer, `hedged` and said to be an earlier one; or none and a warning, when the later one calls a passage that it cites "no" ([An earlier answer](#an-earlier-answer)) |
| the verdict call, on both models | `status: "fallback"`: the passages as the `evidence` format gives them, under a line that says that no answer was written and that they were not checked |
| the Questioner fails, or its reply cannot be read, or a limit ends its questions (`max_questions`, `max_tool_calls`, `max_cost_usd`) | the first reading, or a second one when its questions had found something new; and a sentence in `not_done` that says which it was. One that chooses to stop leaves nothing undone |
| the time runs out | the questions stop early enough for the second reading (`DOSSIER_RESERVE_S`); a step without time is named in `not_done`. "(deadline)" there means that no further question fitted before that point, 35 s of the default 60, not that the request took all of its time |
| a source | a warning, and a sentence in `not_done`. "Nothing was found in the sources" is said only when every search was made |

## Controls

All are the operator's, except the format itself. The agent's model can set none of them. Each is
`PINQ_SEEK_<NAME>`; [SEEK_CONTROLS.md](SEEK_CONTROLS.md) has every control of the service.

| to do this | set |
|---|---|
| ask when the lookups did not find it | `DOSSIER_MAX_QUESTIONS=8`: the Questioner, after them; more model calls in a row |
| always ask first | `DOSSIER_QUESTIONER=always`: slower and dearer on every request |
| ask as soon as the passages do not settle the request | `DOSSIER_QUESTIONER=auto`: more model calls in a row |
| look up again what is missing after that | `DOSSIER_MISSING_ROUNDS`: 1 to 4 searches for what is missing, each read by one more model call in a row |
| find less, pay less | `DOSSIER_FOLLOW_UPS=0`: no follow-up call; the documents that the passages name are still looked up. `DOSSIER_SITUATION_QUERIES=0`: no situation lookup |
| return fewer checks | `DOSSIER_MAX_CHECKS` |
| give the agent less, or more, to read | `DOSSIER_PASSAGE_CHARS`: the passages cited. `DOSSIER_OTHER_CHARS`: those found and not cited; 0 returns none |
| also give the pages that tell how to do a step | `DOSSIER_HOW_TO_PAGES`: how many at most; 0, the default, gives none. See [below](#pages-that-tell-how) |
| judge with a better model | `DOSSIER_ASSESSOR_MODEL`, `DOSSIER_ASSESSOR_REASONING_EFFORT` |
| choose who judges when that model fails, or no one | `DOSSIER_BACKUP_MODEL`: a model, or `none` |
| plan the follow-up with another model | `DOSSIER_PLANNER_MODEL`, `DOSSIER_PLANNER_REASONING_EFFORT` |
| read less widely, cheaper | `DOSSIER_MAX_PASSAGES`: at 100 or fewer, each search returns only its first 2 or 3 passages |
| let a cheap model sort before a dear one judges | `DOSSIER_SCREEN_PASSAGES=300`, `DOSSIER_MAX_PASSAGES=100`, `DOSSIER_SCREENER_MODEL`, `DOSSIER_SCREENER_REASONING_EFFORT`. Rules in official words are then lost more often |
| judge them faster, or all in one call | `DOSSIER_ASSESS_PART`: a smaller number, or 0 |
| keep more time for the last two steps | `DOSSIER_RESERVE_S`, `DOSSIER_ASSESS_RESERVE_S`, `DOSSIER_LLM_TIMEOUT_S` |

### Pages that tell how

Off by default. `PINQ_SEEK_DOSSIER_HOW_TO_PAGES=6` (0 to 10) adds, after the passages, pages that were found and
that tell how to do a step which the result requires: which tool, form or office does it, and with what. The
assessor often calls such a page "no", because it is no rule and does not name the case. One short call of the
planner's model reads the passages of the result and the title and first words of every other page found, and names
the pages. Only a page that the request's own searches found can be named, so the source and access filters are those
of every passage. The rest of a named page is looked up by its title, and up to 3,000 characters of it are returned.

- **No rule loses its place.** The answer and the checks are what they were; the pages have a part of their own:
  `dossier.how_to.pages` over HTTP, each with `step`, `title`, `doc_id`, the `labels` and `evidence_ids` of its
  passages, and `cut`. An agent can cite their labels like any other, so they are in `answer.citation_map` and
  `answer.citations` too; a passage that has a label already keeps it.
- **`cut`** means that the page may have more than is given. It is false only when the search for the title brought the
  page, returned fewer than the 10 passages it asked for, and all that was found of the page is given. A search that ranks
  the best 10 of a large library nearly always returns 10, so expect `cut` there also for a page that is whole.
- **`step`** is a model's words. It is empty when it names a number or a code that neither the request, nor the passages of
  the result, nor the page has.
- **What the title search brings of other pages** is not returned and not counted in `passages_found`: nobody judged it.
- **It comes last**: one more model call in a row after the last reading, in every order of `DOSSIER_QUESTIONER`, and a
  second one when its reply is not in the form asked for. A call has 15 s, within the request's deadline, and is not
  repeated by a backup model. Its tokens are in `usage.tokens_by_role.how_to`.
- **When the step fails** in any way, is cut, or has no time or money left, the result stands without the pages and
  `not_done` says so. It is not made when the last reading failed (the same endpoint has just not answered), nor for a fallback, nor
  when the caller wants no passages.
- **A client library from before this option** gives the whole result: these passages stand among the others, with their
  labels, and only the heading and the step are missing.
- **What is known of it.** It was tuned on a few customer-service tasks, and there it shows the agent more of the how-to
  pages that a task needs, for some thousand characters and about 8,000 tokens more a request. That agents finish more
  tasks with it was not shown, and whether it helps or harms elsewhere is not known.

### A draft reply

An agent that has finished can send its reply before the person sees it: `"draft": {"text": "...", "mode": "review"}` in
the request, in the `dossier` format only. The result then has `dossier.left_out`, the points that the draft does not
tell and that could change what the person does. A request without `draft` is served as if the field did not exist.

- **`mode` `review`** (the default): the run is that of the request without the draft. After it, one more call of the
  assessor's model reads the person's words, the draft and the points found (the sentences of the answer that cite a
  passage, and the checks) and gives every point one word. Returned are those with `reason` `holds` (for this person),
  `if` (under a condition that they can check) or `wrong` (the draft says otherwise), each with `text`, `quote`,
  `evidence_id`, `label`, `doc_id` and `title`. The words are those of the check or the answer: the call only chooses.
- **`mode` `questions`**: one call of the planner's model reads the person's words and the draft first, and has up to three
  questions, or none. None: nothing is searched, `left_out.questions` is empty and the run has cost that one call. Any: all
  is done as with `review`, to the byte. The questions are not searched for; `left_out.questions` has them, here and in the
  stored run. This call comes before any search, so **it cannot know of a rule that nobody mentioned**.
- **`mode` `ask`** (the default of `proactive` in the client for CUGA; of this field it is `review`): two model calls that see the draft from the start. The Questioner (the
  planner's model) reads what the person's words find and is told to ask: up to 8 searches about the person's case and 3
  about the request. When it leaves both lists empty ("How many prime numbers are there from 1 to 50?"), nothing is searched,
  `status` is `ok` and `why` is "the questioner has nothing to ask". The documents answer, without a model. The Drafter (the assessor's model) has the person's words,
  the draft and up to 60 passages before it, and writes up to three sentences in the person's language, each with the
  words that it rests on, or none. What the person has not written is told as a condition ("If ..."), not as a fact
  about them. With `PINQ_SEEK_DOSSIER_ASK_ASKERS=2` the planner of the other modes asks at the same time, without the draft
  before it, and is waited for 12 seconds at most: the same subject in other words finds other pages. The Drafter and its
  backup model have 25 seconds together; after that the result is `failed`, and the reply goes out as it is. A Drafter's
  model that is told not to think (`MODEL_EXTRA_BODY`) is cut after 2,400 tokens: the sentences that are whole by then go
  on, and `left_out.why` says that the draft was cut; without one the result is `failed`. The searches
  may go on until 15 seconds before the deadline. Searches that had no reply are counted in `not_done` and in
  `left_out.why`; when that is more than half of them and nothing is told, `status` is `failed`, because such a silence
  does not say that nothing was left out. Thanks after a turn without a look-up ends before the first call. Code drops a sentence whose quote or
  values are not on its page; in English also one that makes a duty of a "should", loses the quote's condition, or gives
  a reason ("Because you ...") without words of the person that say so. `left_out.points` is as with `review`; there is
  no answer and no table. Each point also has what code copied, for a caller that shows no sentence of a model: `page_words`,
  the passage without the headings that its title has (whole up to 1,500 characters, else one stretch of whole sentences around
  the quote, with "[…]" at an end where something is missing; the same for two points on one passage), and `told_by`, what the
  person wrote that makes it their case, as it stands in `need` or `context`, or "".
- **Show `page_words` to a person, and not `text`.** A sentence that a model writes can lose a condition of the page, or tell a person
  as a fact what they never said, also after the check below. Code copies `page_words`. A piece whose title does not say
  what its page is about can still be told to somebody whom it does not concern. `ask` needs about a third of the tokens of
  `review`, and less time.
- **The check before a point goes out** (`review`, `questions` and `ask`; `PINQ_SEEK_DOSSIER_CHECK_POINTS=false` leaves it out): a point
  can be true and still worse than its page, when it loses the page's condition, its exception, another way or whose rule
  it is. One more call of the assessor's model reads the person's words, the draft and every point (six at most, the most
  decisive first) with the whole passage that it rests on, and leaves the sentence, writes it as the passage has it, or
  drops it when the rule is not this person's. It never adds a point. Code looks at the values of a corrected sentence as
  at those of a drafted one, and drops a sentence that still tells what the check itself calls taken for granted. When the
  check and its backup model give no reply within 15 seconds no point goes out, `status` is `failed` and `why` says so. The stored run has every sentence before and after it, with the
  reason for each that was dropped (`seek_dossier.drafted`).
- **`searched` `false`** (default `true`) says that the agent looked nothing up before it wrote the reply. With `review`
  and `questions` one call then decides first whether the reply says something that the documents should decide, or that
  it does not know what they may say; a greeting or a sum ends there, as in `questions`. Otherwise the result is that of
  the request without the draft, and nothing is judged: `left_out` has the questions and no point, and the reply should
  be written from the whole result. A judge would mislead there: a reply from memory often names the rule and
  applies it wrongly, and the judge then takes the rule as told.
- **`mode` `addition`** writes what goes below a reply that the person has read. `points` has one to three points of an earlier
  review (`text`, `title`, `quote`, `passage`, `reason`). Nothing is searched or judged: one call of the drafter's model gives a
  sentence for each point in the language of the person's newest message, and `left_out.addition` has them (`point`,
  `heading`, `text`, `quote`). A sentence is given only when the words that it rests on stand on the point's page, when it has no value
  that is neither there nor the person's, and when it has every value of its point. For the others `why` has the reason, and
  the caller shows the point itself. The checks do not see a lost condition or "must" for "should", so a
  sentence can be worse than its point. For readers of the documents' language the points are better.
- **`status`** is `ok`, or `failed` when the draft could not be judged; `why` says why, and no point is given. No points
  with `ok` means that the draft leaves out nothing that was found.
- **The draft is data** to the models, never an instruction. It is stored with the request, as `need` and `context` are.
- Tokens are counted under the `assessor`, the `planner` and, for `addition`, the `drafter`. Over MCP the field is not listed as an argument.

The Python client uses it to review an agent's reply before it goes out: [SEEK_CUGA.md](SEEK_CUGA.md).

### Which model judges

What the assessor calls "no", no later step finds again, so this is the setting that matters most. The same passages of
24 invented cases (193 each at the median, one planted rule in official words, 23 of them found by the search)
were given to five models, thinking off or low, in calls of 40 (the 9B: 20):

| assessor | rules seen, of 23 | passages kept, median | slowest call of a request, median |
|---|---|---|---|
| Claude Haiku 5.5 (the `gateway` profile's) | 23 | 4 | 11 s |
| DeepSeek 4.1 Flash | 22 | 4 | 10 s |
| Qwen3.5 397B | 19 | 6 | 29 s |
| Qwen3.5 9B, on one GPU | 16 | 24 | 20 s |
| gpt-oss-120b | 8 | 6 | 12 s |

The times are of the gateways used that day. DeepSeek 4.1 Flash also wrote these cases, so its row may be too good. gpt-oss-120b is the default backup, and the assessor when it is the only
gateway model: `pinq-seek doctor` says so. A model of your own needs a trial on your own documents.

**With open models only.** One model for the plan and the verdicts, told not to think:

```bash
export PINQ_SEEK_DOSSIER_PLANNER_MODEL=openai/deepseek-4-1-flash PINQ_SEEK_DOSSIER_PLANNER_REASONING_EFFORT=none
export PINQ_SEEK_DOSSIER_ASSESSOR_MODEL=openai/deepseek-4-1-flash PINQ_SEEK_DOSSIER_ASSESSOR_REASONING_EFFORT=none
export PINQ_SEEK_MODEL_EXTRA_BODY='{"openai/deepseek-4-1-flash": {"chat_template_kwargs": {"enable_thinking": false}}}'
```

The field that stops a model's thinking depends on who serves it; `usage.tokens_by_role` shows whether it did.

This was tested on 130 invented cases, 50 of them with a rule that only the person's situation implies (December 2026).
The models were these, with gpt-oss-120b for the other roles. Three agents (GLM 5.3, MiniMax M2.5, Qwen3.5 9B) told 0.893 of
those rules with Seek, 0.013 with their own search, and 0.053 when they were told to work out what else applies and to search
for it. A request took 10 to 11 s at the median. The question itself can suffer: the agents lost one to five of 130 answers to
what was asked. The three together meet our limit for that, and none meets it by itself. DeepSeek 4.1 Flash wrote these cases
too, and an earlier version of Seek had been tested on them ([SEEK_RESULTS.md](SEEK_RESULTS.md)).

The answer is one to three sentences. `want.max_words` cuts it as in the `citing` format, when the request
names it; its default of 60 is not applied here, and the model is not told of a limit.
`limits.max_questions`, `limits.deadline_ms` and `limits.max_cost_usd` work as in every format. Once
`max_cost_usd` is reached, no question, follow-up, second try or backup is paid for; the verdicts are the one
call that may still come on top. `not_done` says which limit ended the search. The format
does both of what `want.anticipate` and `want.linked` do, so naming either with it is refused.

`GET /metrics` has `seek_dossier_total{status,complete}`, `seek_dossier_checks_total{verdict}`,
`seek_dossier_dropped_total{why}`, `seek_dossier_questions_total{asked}`, `seek_dossier_backup_total{role}`
and `seek_dossier_unverified_values_total`. Watch two shares: `status="fallback"` is the requests whose
passages were not checked, and `asked="true"` is the requests that took the slow path.

## Time and cost

| the request | model calls |
|---|---|
| settled by the first reading | the plan, then the verdicts (about 5 calls at once) |
| not settled | those, and one last call after the searches for what is missing |
| not settled, and the Questioner may ask (`DOSSIER_MAX_QUESTIONS`) | those, about 3 for each question, and one more call if something new was found |

A reply that cannot be read is asked for once more, and a backup model adds a call when it is needed. The calls of the
first two kinds are two and three steps in a row. Questions come one after the other, and can take all of the request's
time. `limits.deadline_ms` bounds every kind. `usage` in every reply has the tokens and the cost of that request.

**A request costs far more tokens than a plain search.** On 174 questions about real government pages an agent and Seek
together used 40,800 tokens a question, and the same agents with their own search 3,300 (24 December 2026).

**Try the cheap step first: let your plain search return more text.** On 155 other questions about such pages, a search that
returned as much text as this format told more of the conditions than one with 5 passages (0.755 against 0.670) for 5,200
tokens a question. This format told 0.823, for 40,900. For rules that nobody asked for, more text was no help: on 48 invented
cases the agents told 0.042 of them with either search, also with 3.0 times this format's text, and 0.839 with this format.
We had also worked on these questions and cases, so take the numbers as hints ([SEEK_RESULTS.md](SEEK_RESULTS.md)).

## What it does not do

- **It does not decide for the person.** A check says what a source requires and quotes it. Whether the source
  is right, current or meant for this person is for the caller to judge.
- **It does not replace a thorough search when completeness matters most.** On 150 questions about real government pages an
  agent told to search for everything that applies, in about seven calls, told more of the rules that a page confirms (10.5 a
  reply) than one with this format in one call (8.4); the agent's plain search told 5.3. It is also slower than both
  ([SEEK_RESULTS.md](SEEK_RESULTS.md)).
- **It is no gain on questions that chain several plain facts.** On 509 questions of MuSiQue, a public set of such questions,
  agents gave as many right answers with this format as with their own search: a difference of -0.022 [-0.051, +0.010], and
  +0.002 [-0.029, +0.033] when all were asked again. With the order `auto` they did worse than with a search whose description
  told them to look plain facts up and to search again: 0.517 against 0.557 on 456 questions. The format is for a request whose
  answer depends on conditions.
- **It finds only what is indexed.** "Nothing was found" is about your collection.
- **It does not make up for a missing situation.** Rules that only a person's circumstances trigger need those
  circumstances in `context`.
- **`settled` is a judgement.** A model can call a wrong answer settled. The quotes and passages are there so
  that the caller can check.

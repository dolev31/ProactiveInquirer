# Q&D Seek inside CUGA

A person asks one thing, and a rule that nobody asked about decides the outcome. One line lets a CUGA agent find such
rules in **its own documents**, the files uploaded in this conversation included, and tell them below its reply. It works with
cuga 0.4.7 and 0.4.5. No real team has used it yet: [begin with `deliver="watch"`](#before-people-see-it).

## Start

**1. The service**, in a shell of its own. It needs a model provider's key and no documents
([installation, flags](SEEK_QUICKSTART.md#one-command)):

<!-- not-run: it needs a provider -->
```bash
export LITELLM_API_KEY=...
.venv-seek/bin/pinq-seek up --agent --base-url https://your-provider.example/v1 --model a-model-it-has --price unknown
```

It prints what your application's shell needs: `SEEK_URL`, `SEEK_API_KEY`, CUGA's own `DYNACONF_KNOWLEDGE__ENABLED=true`, and
`pip install './clients/python[cuga]'` for the client (in this repository; Python 3.11 or later).

**2. One line in your application:**

```python
from cuga import CugaAgent
from pinq_seek_client.adapters.cuga import proactive

agent = proactive(CugaAgent(tools=my_tools, enable_knowledge=True))


async def reply(text, thread_id):
    result = await agent.invoke(text, thread_id=thread_id)  # nothing else changes
    return result.answer
```

The agent answers as always. Then Seek reads the person's messages and the reply, and searches the agent's knowledge base.
What holds for this person and is missing comes below the reply, [in the page's own words](#a-sentence-or-the-pages-own-words): at most
three passages, each with its page's title, first the one that says otherwise than the reply, if there is one.

**3. Better in a chat:** `proactive(..., on_addition=send)` returns the reply at once, and calls your `async def
send(addition)` when there is something to add: `await chat.post(addition.thread_id, str(addition))` makes it a message of its
own. `agent.stream` works the same way; without `on_addition` it ends with one update more, like the one that had the reply.

The addition is saved in the conversation. A point is told once in it, unless a later reply contradicts it. `await
agent.aclose()` waits for the reviews.

## Before people see it

1. **Watch first.** With `deliver="watch"` nobody but your `on_addition` sees an addition. Read about 50 on your own documents: useful,
   harmless or wrong.
2. **Then show them,** below the reply or as a message of their own. When more than one of the 50 misleads, keep watching and tell us.
3. **Off again** in one step: take `proactive` away. When Seek is down or late the reply goes out as it is.

For the service, the [operator's guide](SEEK.md) and the [measured load](SEEK_RESULTS.md#load).

## When nothing is added

The reply goes out as it is. `on_review(record)` and `result.hook_events` get a record without any text. Its `outcome` is
`spoke`, or why it was quiet: `nothing_to_ask` (a greeting, say), `nothing_left_out`,
`told_already`, `no_source`, `nothing_looked_up`, `timeout`, `failed` (Seek), `run_failed` (the agent), `waits_for_approval`,
`guarded` (CUGA's guard wrote it), `formatted` (its formatter did), `state_unknown`.

**A reply from memory:** a model decides first whether the documents should decide what it says; a greeting ends there. If so,
the addition begins "I wrote that without the documents. They say:".

**Not reviewed:** a list of messages, a run after an approval, `CugaSupervisor`, and agents that CUGA's own server runs.

## What to change, and why

| | default | change it when |
|---|---|---|
| `deliver="rewrite"` | `"add"` | the reply must be one text: the agent gets the points and writes it again |
| `deliver="watch"` | | only `on_addition` should get the additions |
| `show="sentence"` | `"page"` | people should read a sentence and not [the page's own words](#a-sentence-or-the-pages-own-words): shorter, and written by a model |
| `mode="review"` | `"ask"` | the agent writes the points itself (`deliver="rewrite"` takes it by itself): about 8 model calls instead of 3, shown as sentences |
| `mode="questions"` | | a search for every reply is too much: one call decides before it |
| `drafter=True` | `False` | with `mode="review"`: one more call writes the points in the person's language |
| `check_unsearched=False` | `True` | replies from memory should be left alone |
| `timeout_s=` | 60 | the person should wait less: 20 at least |
| `send_draft=False` | `True` | the reply must stay with you: only words are compared then |
| `port=`, `host=`, `url=` | 8440 on 127.0.0.1 | the port is taken, or Seek is on another machine |

**Another port or machine.** Give `up --agent HOST:PORT` the same host and port. Across machines put TLS in front:
`url="https://a.example/search"` and `up --agent a.example:443`.

## A sentence, or the page's own words

The models only choose the passage, and code copies it:

```text
Also in your documents, and not in the answer above:
- travel-policy.pdf, page 4: Hired cars › Insurance
  You wrote: “I pick up a hired car in Lyon”
  > The excess is covered if:
  >
  > - the car is hired for more than three days
  > - nobody under 25 drives it
```

- **First comes** what the documents say otherwise than the reply, under "The page says otherwise than the answer above:".
- **"You wrote"** has the person's own words, those that make it their case. When a rule holds under a condition that they have not
  told, "This depends on something you have not written:" stands there.
- **A passage is shown whole**, and once in a conversation. One of more than 1,500 characters is one stretch around the rule,
  with "[…]" at an end where something is missing. So this form is longer than a sentence, and it reads as the page does.
- **Nothing on a page can pass for a part of the reply:** its links, images and HTML are shown as text, inside the quotation.
- **When the person writes another language than the page,** they get the sentence in theirs, which a model has written, and
  the page's words below it as the original. The lines of our own are in English, German, French or Spanish.

With `show="sentence"` a point is a sentence that a model has written for this person: short, and in their language. Like every
summary it can lose something that its page says. `addition.points` has both: `text` is the sentence, `page_words` and
`told_by` are the copies.

## Who reads what, and what it costs

**The documents** are searched at an address in the agent's process, on this machine only, that does nothing but search. Every
request to Seek has a new random key: it opens the agent's documents and that conversation's files until the request ends.
**Seek** gets the person's messages in this conversation, the reply and the passages that it finds, not the agent's steps or its
tools' results. It stores the messages, the reply and what it cites. **A review** is 3 model calls, and
about 8 with `mode="review"`.

## What is not known

How it does on the questions of a real team, and with your model as the agent. It can miss a rule, and it can show one that is
somebody else's. So read what it adds on your own documents before people see it.

A demo with a small HR handbook: [examples/cuga_hr](../examples/cuga_hr/run.py).

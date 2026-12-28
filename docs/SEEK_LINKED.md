# Seek `linked`: the documents that the evidence names (opt-in)

Documents often name other documents whose conditions bind: "subject to the conditions in
<Title>", "except as provided in <Title>", "see <Title>". An agent that reads only the first
document misses the conditions. `linked` is an extra block of the result. It finds such
references in the evidence that the run already read, looks each named document up in the run's own
sources, and returns the beginning of that document's text word for word, or says that the sources do not
hold it.

**To turn it on:**
- over HTTP, per request: `"want": {"linked": "on"}`;
- over MCP, per connection: `/mcp?format=citing&listing=agent&linked=on`;
- in Python: `SeekTool(client, linked=True)`.

It costs up to 12 searches a request and no model call. The [`dossier` format](SEEK_DOSSIER.md) follows such references
by itself, so the two are not used together.

**Will it find your documents?** It looks for a document whose title or id is exactly the name in the text. A Markdown or
HTML section that `pinq-seek index` published has the title `<path>: <heading>`, so "see Refund Policy" does not find the
section `refunds.md: Refund Policy`. It works for collections whose titles are the names that your documents use, such as a
JSONL file with a `title` per row.

- [What was measured](#what-was-measured)
- [Surfaces](#surfaces-the-same-as-also_needed): how it is asked for, and what it changes
- [The scan](#the-scan-only-the-evidence), [the cue list](#the-frozen-cue-list-linked-v1) and [the
  grammar](#the-designator-grammar): what counts as a reference
- [Resolution](#resolution-exact-or-not-at-all): how a name becomes a document
- [Volume](#volume-the-block-must-not-overwhelm-its-reader): how much is shown
- [What is returned](#what-is-returned)
- [With the evidence format](#with-the-evidence-format)
- [Deadline](#deadline)
- [What it does not cover](#what-it-does-not-cover)

## What it does

It is deterministic and calls no model. It is a pure function of the evidence units the run read
and of what the run's sources return for a title (so, given deterministic sources, of the
collection). The same evidence and the same collection give the same block, in the same order.

**Its limit.** It follows pointers and nothing more. It shows a document only when one that the run read
names it. It cannot find a need that is implied by the caller's situation, by what a person in that role usually
needs, or by anything that the text does not name. For that there is the [`dossier` format](SEEK_DOSSIER.md).

**The version.** The cue list, the grammar and the limits below are version `linked-v1`, and they are frozen. A change is a
new version (`linked-v2`) with a section of its own here. A test compares the cue list with the code and with the hashes on
this page.

## What was measured

One test, on invented cases that nobody had seen before: 90 with a rule that the question does not mention, asked of three
agents once (9 December 2026). A program checked whether the agent's final answer tells the rule. The difference between
`citing` with `linked` and `citing` without it:

| Claude Haiku 5.5 | rules told, with `linked` minus without |
|---|---|
| a document of the evidence names the document with the rule (40 cases) | +0.225 [+0.087, +0.362] |
| only the person's situation implies the rule (50 cases) | -0.040 [-0.130, -0.010] |

So with this agent it helped where a document names the other one, and it did a little harm where none does. For the two
other agents, gpt-oss-120b and gpt-5-mini, no difference was shown in either kind of case. The brackets are 95% intervals. The cases were made by a
model, and the comparison was one of several beside the main one, so take it as a hint. On real questions `linked` was not
measured.

## Surfaces (the same as `also_needed`)

- Off unless asked for, and off is byte for byte the service without the feature: the response,
  the stored run record, the MCP tool listing and text, the idempotency fingerprint
  (`tests/seek/test_linked_off.py`).
- Per request: `"want": {"linked": "on"}` (`off` and unset are the same). Per MCP connection:
  `/mcp?linked=on` (or `off`). The agent model never sets either: `want.linked` in the tool
  arguments is refused (422 `format`), as `want.anticipate` is. The mode is part of the idempotency
  fingerprint only when the connection names it. A research-mode server (`frozen`, `attributed`)
  refuses it. An unknown value is refused without echoing it.
- A connection with `linked=on` lists one more sentence after the description (full or agent
  listing): "It also returns linked: other documents the evidence names (for example "subject to
  the conditions in <Title>"), quoted word for word, or that the sources do not hold them; it
  follows named references only." and an output schema with the block. The example and the last clause
  are left out when the description would be over 1,024 characters. Without it, or with `off`,
  the listing is unchanged.
- It never changes the run: with it on, the answer, the evidence, the trail, `stop_reason` and
  `usage.questions` are those of the same run without it (and `usage.tool_calls`, `warnings` and
  every other field of the response too, wall times aside: they are machine artifacts and the
  phase's time is in `latency_ms_by_stage["total"]`). The phase adds one thing to the response,
  `linked`: no warning, no usage field, no latency stage. Its
  source calls are counted inside the block (`tool_calls`), not in `usage`. Its lookups are kept
  out of `trail` (the stored run keeps them apart, `seek_linked.trail`); their progress events are
  streamed like any question's.
- The stored run gains `seek_linked` only when it is on (counts, ids, statuses, the lookups' trail;
  no quote text, which is in the stored response).

## The scan: only the evidence

The scan reads the TEXT of the evidence units the run read (the response's `evidence`, in its
canonical order, the order the answer numbers them). It never reads the question trail, the answer,
the caller's context, titles, or the text of a document the phase itself looked up. The last point
is the depth limit: the phase follows a named document once. What a quoted target says is not
scanned, so a chain of references is not followed and a cycle cannot loop.

A cue inside a quotation or a negated sentence is surfaced like any other ("this does not apply
subject to <Title>" yields a link): the scan does not parse negation, and a missed condition costs
more than a surfaced one.

## The frozen cue list, `linked-v1`

A reference is a cue phrase followed by a designator that names a document. Cue phrases match
case-insensitively, on word boundaries, whitespace runs as one space (evidence is stored in that
form). Alternatives are tried longest first. The 148 phrases (the ones listed, plus the 81 that
`subject_to` composes: `subject to`, and `subject to the <noun> <prep>` for every noun and
preposition below) come in six families. A family's `strength` is its rank (below). The cue list,
the lead-ins, the vocabulary the designator grammar uses, and every limit, as the one JSON object
the tests pin:

```json
{"articles":["the","our","its","their","this","that","these","those","such","a","an"],"connectors":["of","and","for","the","in","on","to","a","an","at","by","with","or","de","la","le","du","des","von","van","der","den","di","del","et","y","und","&"],"families":[{"compose":{"after":"subject to the","nouns":["conditions","terms","terms and conditions","provisions","requirements","limitations","restrictions","exceptions","rules","limits"],"preps":["in","of","set out in","set forth in","specified in","stated in","contained in","under"]},"id":"subject_to","phrases":["subject to"],"strength":3},{"id":"except_unless","phrases":["except as provided in","except as otherwise provided in","except as set out in","except as set forth in","except as specified in","except as stated in","except as described in","except as permitted by","except as permitted under","except as allowed by","except as required by","unless otherwise provided in","unless otherwise specified in","unless otherwise stated in","unless otherwise set out in","unless otherwise permitted by","unless provided in","unless specified in","unless stated in","notwithstanding the provisions of","notwithstanding the terms of","notwithstanding the requirements of"],"strength":3},{"id":"supersession","phrases":["superseded by","replaced by","as amended by","as supplemented by"],"strength":3},{"id":"accordance","phrases":["in accordance with","in compliance with","in conformity with","pursuant to","under the terms of","under the provisions of","governed by","as required by","as required under","as mandated by","as prescribed by","as prescribed in","as per"],"strength":2},{"id":"described","phrases":["as described in","as defined in","as set out in","as set forth in","as specified in","as stated in","as detailed in","as outlined in","as documented in","as provided in","as listed in","described in","defined in","set out in","set forth in","specified in","detailed in","outlined in","documented in","read together with","read in conjunction with","in conjunction with"],"strength":1},{"id":"pointer","phrases":["see also","see","refer to","please refer to","please see","consult"],"strength":1}],"limits":{"candidates_shown":5,"caps_title_words":4,"cue_chars":200,"designator_chars":120,"max_cues":100,"min_quote_chars":80,"min_title_words":2,"scan_chars":200000,"search_cap":12,"title_chars":200,"title_words":8,"unit_scan_chars":20000},"locators":["section","sec","clause","article","paragraph","para","appendix","annex","schedule","part","chapter","table","figure","page","exhibit","attachment","item","rule","note","step"],"quotes":[["\"","\""],["“","”"],["„","“"],["‘","’"],["'","'"],["«","»"],["‹","›"],["「","」"],["『","』"],["《","》"],["〈","〉"],["`","`"],["[[","]]"],["[","]"],["<",">"]],"titled":["titled","entitled","called","named"],"version":"linked-v1"}
```

The sha256 of that object's canonical JSON (keys sorted, no spaces, `ensure_ascii` off) is
`2e80d7a0a3ec7a9ff08820b337c656e1165c72f5fabc8646c7959e108524eaa7`; the sha256 of the 148 expanded
phrases as a JSON list of `[family, strength, phrase]`, sorted by phrase, is
`15fd104a94bccc5ae04312d1cb5ba91a07dcc86cde57ec2eb07f4238f71d1afe`. The cues come from general
English conventions of legal, policy, manual and regulation writing and from invented examples;
no text from any benchmark was read or used to choose them.

**Strength** orders the families (it decides which links are shown when more are found than the cap
allows): 3, the conditions bind or the target replaces: `subject_to`, `except_unless`,
`supersession`; 2, conformity: `accordance`; 1, a pointer: `described`, `pointer`.

### The designator grammar

After a cue, in this order (a window of 400 characters, no more):

1. An optional `:`, then any number of articles (`articles`), then optionally one lowercase word
   followed by a `titled` word and an optional `,` or `:` ("the policy entitled", "named").
2. The designator, the first of:
   - a quoted span: an opening mark from `quotes`, to its closing mark within 120 characters, with
     no other opening mark inside. The span must contain a letter and begin with a character that is
     not a lowercase letter (an uppercase letter, a digit, a character of a script without case).
     So `see "Export Control Procedure"` is a reference and `subject to "reasonable" limits` is not.
     A straight `'` closes only before a character that is not a letter or digit; `<...>` must
     begin with an uppercase letter; `[...]` and `[[...]]` must contain a letter (`[12]` is not a
     reference);
   - an identifier: a letter, up to nine letters or digits, one of `-`, `_`, `.`, then a digit and up
     to 24 of `[A-Za-z0-9._-]` (`POL-104`, `SOP_2201`, `HR-12.3`; a trailing `.` or `-` is dropped);
   - a Title Case run: two or more words, each beginning with an uppercase letter or a digit, joined
     by single spaces and by the `connectors` (only between two title words), ending before the
     first lowercase word, or at a word that ends in `, ; : . ! ? )`. At most `title_words` (8) title
     words, and at most `caps_title_words` (4) when every word is uppercase (all-capitals prose
     would otherwise run on); a longer run is ignored. A single capitalised word is not a
     reference. Surplus connectors at the end are dropped.
3. A locator is not a document. A run that begins with a `locators` word and an identifier
   (`Section 4.2`, `Annex B`) and consists of nothing else is ignored (counted in `ignored`). One
   that continues with `of` (and optionally `the`) names what follows: `Section 4.2 of the Employee
   Handbook` names `Employee Handbook`. A run that merely begins with a locator word and has other
   title words (`Part Time Employment Policy`) is an ordinary title.

If the cue is followed by no designator, it names nothing and is not counted. A designator that
begins with a capital `The` has two forms (with and without it); every other designator has one.
The designator is also the text of the lookup query.

Everything this grammar accepts or rejects is exact: it chooses a string to look up, never a
document. A wrong parse can only produce a link that resolves to nothing; it cannot attach a
wrong document, because of the resolution rule below.

## Resolution: exact, or not at all

A reference is a cue phrase with the designator it names. References to the same designator
(compared as below) are one TARGET: its cue is the strongest one found (the earliest on a tie).

For each target, in rank order and until the caps below are reached, the phase sends the
designator as a query to the run's own search tools (every usable search tool of the run's
sources; the router is not used, so no model is called; the tool budget is raised for these
lookups as `also_needed`'s is; at most `search_cap` (12) lookups are made in a run; the top
`LINKED_K` results (10) of each are read, merged as the run's questions are). It matches the designator
against the returned units AND the run's own evidence units, exactly, in this order:

1. Normal form: NFKC, case-folded, whitespace runs as one space, leading and trailing quotes and
   punctuation stripped. Nothing else: no stemming, no stop words, no edit distance, no containment.
2. DOCUMENT ID first: the units whose `doc_id` has the designator's normal form. If any, they are the
   match. Otherwise 3.
3. TITLE: the units whose `title` has the designator's normal form.
4. A designator with two forms tries the form with the capital `The` first, then the one without,
   and takes the first form that matches anything.

Matches are grouped into documents by `(corpus_id, doc_id)`. Then:

| matching documents | the link | `resolved` |
|---|---|---|
| none | `not_found`: "no document with that exact title or id was among the top 10 results of the sources" | false |
| two or more | `ambiguous`: not resolved, the document ids are listed (at most 5), no document is chosen and no text is quoted | false |
| exactly one, and it is the document the cue is in | a SELF-REFERENCE: no link; counted (`self_references`) | n/a |
| exactly one, other | the link, below | true |

A target named in several documents is checked against each naming document in rank order: the link
is made from the first one that is not the target itself. A document that names itself and a second
one that names it is one link, from the second. Two documents with the same title are ambiguous,
whichever names them. A reference to a document the run also read is not a self-reference (the
documents differ): see `already_read`. Two documents that name each other are two links and no
loop: the targets' text is never scanned.

**The link.** If the matching document has a unit that is not in the run's evidence, the link is
`found` and carries a verbatim quote of the first such unit in the order the lookup returned
them (the sources' own ranking of that document's windows for its title: a judgement about nothing,
and not necessarily the window that holds a given section). If all of the document's returned
units are already in the run's evidence the link is `already_read`: it names that evidence unit and
repeats no text, so nothing the agent holds is returned twice.

The quote is the beginning of the unit's text (the unit is stored in canonical form, so the quote
is a substring of `unit.text`), cut at a word boundary to the length the volume rule allows, with
`quote_cut` set when anything was cut.

## Volume: the block must not overwhelm its reader

The cap values are operator settings, each `PINQ_SEEK_<NAME>`. The agent model cannot change them (they are not
request or tool fields), and a request cannot raise them.

| setting | default | what it bounds |
|---|---|---|
| `LINKED_MAX_LINKS` | 3 (1..10) | links shown |
| `LINKED_MAX_CHARS` | 2000 (200..20000) | the characters of `cue`, `target_title` and `quote` over all links shown |
| `LINKED_QUOTE_CHARS` | 600 (80..1200) | one quote |
| `LINKED_K` | 10 (1..50) | results read per lookup |
| `LINKED_MIN_S` | 8 (>= 0) | time that must be left before the deadline, after the answer, for lookups to start |

Why 3 and 2000, stated as arithmetic, not as a measurement: one question's evidence puts
`K` x `UNIT_CHARS` = 5 x 1,200 = 6,000 characters in front of the model; 2,000 is a third of that,
and three links is the most that fit it at 600 characters of quote each plus their cues. A bigger
block competes with the evidence the answer rests on. An operator who wants more raises the settings.

**Rank.** Targets are ranked by `strength` (3, then 2, then 1), then by position: the evidence
unit's place in the canonical order (the order the answer numbers them), then the cue's offset in
its text. No other signal enters, resolution included: ranking happens before any lookup, so the
cost of the phase is bounded by the cap. The links are shown in rank order.

**Counts and the line that says so.** The block states `found` (distinct targets named, after
`ignored` ones are set aside), `shown` (links in the block), `self_references`, and `cut` (targets
not shown because of a cap), with `found = shown + self_references + cut` always. Anything cut, or
shortened, or not done, is named in `note` (one sentence; `""` only when nothing happened) and in
the MCP text, which says "showing 3 of 7 references found" and why. The caps apply in rank order: at
the first link that does not fit (a quote needs at least `min_quote_chars` (80) of the remaining
characters), it and every lower-ranked target are cut and counted. A quote is never shortened without
`quote_cut` and a note. Nothing is cut silently. A run that finds nothing returns an explicit empty
block (`status` `ok`, `found` 0), and the text says so.

## What is returned

The block `linked` (absent from the response when off):

| field | meaning |
|---|---|
| `version` | `linked-v1` |
| `status` | `ok`; `partial` (some targets were not looked up: the deadline, the search cap, a source failure, or no search tool); `skipped_no_evidence`; `failed` (a bug in the phase; the run is unaffected) |
| `found`, `shown`, `self_references`, `cut`, `ignored` | the counts above; `ignored`: locator-only or over-long designators not followed |
| `scan_truncated` | the scan stopped at `scan_chars` (200,000 characters in all, 20,000 per unit) or `max_cues` (100 cues): `found` is then a lower bound |
| `max_links`, `max_chars`, `chars` | the caps in force and the characters used |
| `note` | what was cut, shortened or not done, in one sentence, or `""` |
| `tool_calls` | source calls the phase made |
| `links[]` | in rank order, each: `cue` (the matched text, verbatim, at most 200 characters), `kind` (the family), `target` (the designator as written), `source_evidence_id` and `source_doc_id` (where the cue is), `cue_span` (`a:b`, offsets in that unit's text: `unit.text[a:b] == cue`), `resolved`, `status` (`found`, `already_read`, `not_found`, `ambiguous`, `not_searched`), `reason`, `target_doc_id`, `target_title`, `target_evidence_id`, `target_uri`, `quote`, `quote_cut`, `candidates` (ambiguous: document ids), `source_shown` (evidence format only: see "With the evidence format"; absent otherwise) |

`not_searched` carries the reason: "the deadline came first", "no source call succeeded", "no source
offers a search tool", "the search cap was reached".

The MCP text gets a `Linked:` section after the answer (and after `Also needed:` when both are
on), always when the connection asked for it: one line per link, every dynamic string a flattened
JSON string literal as `Also needed:`'s are, then the counts line when anything was cut. Empty,
skipped and failed blocks say so in one line. The designator printed on a line that names no
document (not found, ambiguous, not looked up) drops a closing quote or bracket it never opened
(`Export Control Procedure"` prints as `Export Control Procedure`: the grammar above ends a run at
`, ; : . ! ? )` only, so one glued to the last word is part of the run). Only the printed
line changes: `target` and `cue` in the block stay as written.

## With the evidence format

`linked` is compatible with the `evidence` result format (`want.format = "evidence"`, `/mcp?format=
evidence`; [SEEK_EVIDENCE_FORMAT.md](SEEK_EVIDENCE_FORMAT.md)): it scans evidence and needs no answer, so `want.linked`
or `?linked=on` with it is allowed. (`anticipate` with it is refused: `also_needed` is built
from an answer, and this format has none.) The tests are `tests/seek/test_linked_evidence.py`. What holds:

- The response gains the `linked` block and nothing else: the `retrieval` block, the digest in
  `evidence`, the trail, `usage` and the warnings are those of the same run without `linked`; no
  answer step runs (`usage` has no `answerer` entry either way) and the phase calls no model.
- **The scan reads everything that the run found (its *pack*), never the digest.** The digest is bounded by
  `EVIDENCE_DIGEST_CHARS`; the scan is not: the same pack gives the same cues and targets, in the
  same rank order, whatever the bound (a test cuts the digest to nothing and gets the cues the
  default bound gives). What the volume caps then show can differ, since a quote takes characters
  an already-read mention does not.
- **What the caller was shown decides `already_read`.** In this format the caller is shown the
  digest, not the pack. `already_read` is therefore true only when the target passage is among the
  passages returned (`evidence[]`). A target the run read but the digest cut is an unread target
  to this caller: the link is `found` and carries its verbatim quote, like any other, and its
  `target_evidence_id` names a passage of the stored run that `evidence[]` does not hold. In the
  citing and brief formats the caller is shown everything that the run found, and
  `already_read` means "in what the run found".
- **A cue in a cut passage says so.** The link field `source_shown` is set only in this
  format: true when the passage holding the cue (`source_evidence_id`) is among the passages
  returned, false when the digest cut it (the cue text and `source_doc_id` are in the link either
  way). It is absent, not null, from every other format's block and stored record. The MCP line adds `(cue in a passage not shown)` after the cue when it is
  false.
- The MCP text is the evidence text, then (after a blank line) the `Linked:` section; a listing
  with both has the evidence tool description, then the `linked` sentence, and an output schema
  with both blocks (and no `also_needed`).

## Deadline

The phase runs after the run's answer, within the same deadline, and never fails the run. Under
`LINKED_MIN_S` left, it still scans the evidence (milliseconds, no source call) and returns the
references as `not_searched`, status `partial`, with the reason in `note`. Past the cutoff
(`deadline - ANSWER_RESERVE_S`), as the run's own questions, a lookup sends nothing; the remaining
targets are `not_searched`. A bug anywhere in the phase is contained: status `failed`, the run's
response is otherwise unchanged.

## What it does NOT cover

1. A need no document names (anticipation proper); a need implied by the caller's situation.
2. References by description rather than by title: "the earlier memo", "the privacy rules",
   a title written in lowercase and not quoted, a single capitalised word.
3. Lists: "A and B", "A, B and C" is one Title Case run (the connectors keep "Terms and Conditions"
   one title), so a list of two titles resolves as one string and is `not_found`.
4. A target the search does not return in its top `LINKED_K` results (the sources rank by their own
   rule; hosted BM25 indexes title and text, not the document id): reported `not_found` with exactly
   that reason, which is not the same as "the collection does not hold it". A document id that appears
   in no document's text is not findable.
5. Sources that return no title and no `doc_id` for a document: nothing to match.
6. A cue and its designator split across two evidence windows; references in documents the run did
   not read; a section-level pointer's section (`Section 4.2 of X` resolves `X`, not 4.2).
7. Depth beyond one: what a target names is not followed.
8. Non-English cue words (the grammar is English; a quoted or Title Case non-English title after an
   English cue is handled).
9. Negation, quotation and hypotheticals: not detected, surfaced as any cue.
10. Choosing the window of a long target that holds the condition: the first unread window in the
    sources' ranking is quoted, and that may not be it.
11. The lookups send a title found in the evidence to the same sources the run used, as queries. No
    new destination, but the sources see those strings. The service calls no model; a source's own
    server may.
12. `want.include_evidence = false` hides `evidence`, not `linked`.

"""Abstentions: answer sentences that only say the evidence is silent (seek-attribution-v5).

A sentence such as "Cannot be determined from the provided evidence." or "The evidence does
not state where Boris Yeltsin died." makes no claim about the world: no evidence item can
support it, so it must not be cited and must not sit in the claim denominator. A
diagnosis (docs/SEEK.md, "Verified attribution") found: on the frozen answers such statements
were about half of MuSiQue's and StrategyQA's claim sentences, and Claude Haiku "cited" most
of them.

The kind is decided DETERMINISTICALLY here, never by the attributor: a model must not be
able to escape citation by calling a claim an abstention. The rule prefers a false claim to
a false abstention: when in doubt a sentence stays a claim.

**The rule** (`is_abstention`). The sentence (markers removed, folded) is cut into clauses
at `;`, `:`, commas, brackets, spaced dashes and em/en dashes, and at "but", "whereas",
"although", "though", "however", "yet", "and", "because", "since", "as", "so", "while". It is
an abstention iff

1. EVERY clause is an ABSENCE clause (below), or a bare noun-phrase continuation of the one
   before it after "and" / "or" / "nor" (at most 14 words, no digit, no capitalised word, no
   auxiliary or reporting verb, no word ending in "ed": "evidence lacks home size and
   average family size information"), or empty. Any other clause asserts something (a
   verdict such as "No", an answer such as "John Ross" or "1977", a fact such as "he died in
   1901", an appositive such as "Davey Boy Smith Jr.'s mother", the content after a colon
   as in "Unknown: Berlin.", a second predicate such as "and indicates he lived in Paris")
   and makes the sentence a claim; and
2. at least one clause refers to the evidence explicitly (evidence, sources, information,
   data, passages, documents, items, context, provided, supplied, unsupported) or is a bare
   inability phrase ("Cannot determine", "Unknown").

An ABSENCE clause matches one of these WHOLE-clause templates (`_ABSENCE`; each anchored at
both ends, so a template's tail is checked too):
- the evidence as subject with a negated REPORTING verb (`_REPORTING`: state, say, mention,
  specify, provide, indicate, name, give, list, include, contain, address, confirm, report,
  identify, and support, show, explain, describe, establish, answer, record, cover, detail,
  discuss, settle, clarify, reveal, note, document, link, determine, tell): "the evidence
  does not state ...", "never mentions ...", "none of the sources specify ..."; a negated
  NON-reporting verb ("does not deny / dispute / contradict that ...") affirms and is a
  claim, and so is "does not say otherwise / the contrary"; or "the sources provide no ...",
  "evidence lacks ...", "evidence is silent ...";
- "no evidence / information / data / mention / indication / support / answer ...";
  "no <thing> is provided / specified / stated / mentioned / identified / given / found /
  listed" (the last four only with an explicit evidence reference in the clause);
- an inability phrase: "cannot be determined", "<subject> cannot be answered", "impossible
  to determine", "unknown", "unclear", "not indicated", "not determinable", "insufficient
  evidence", "it is unclear ...", "<subject> is unknown / unclear / undetermined";
- "<what> is not provided / specified / stated / mentioned / indicated / addressed /
  supported / explained [in the evidence]"; "not given / identified / named / found / listed /
  included / reported / documented / covered / available / recorded / confirmed" only with
  the evidence named in that clause, or (P-A) when another clause of the sentence is an
  absence clause that names the evidence ("Cannot be determined from the provided evidence;
  the city is not identified."); "He was not named king." is a claim, and so is "The evidence
  does not say much; he was not named king." (the template is anchored: "named king");
- "no answer can be derived / found / determined [from the evidence]";
- "<what> is unsupported [by the evidence]"; "lacks / missing ... data / information /
  details".
Inside an absence clause, names and numbers describe WHAT is missing ("where Boris Yeltsin
died"); they are not asserted. Outside one, any word asserts.

Measured against a hand classification of the 1,241 claim sentences of the
frozen answers (docs/SEEK.md, "Verified attribution"): precision and recall there.
"""

from __future__ import annotations

import re

from pinq_service import markers
from pinq_service.prompt_safety import fold

_SPLIT = re.compile(
    r"[;:()\[\]{}—–]|\s-\s|,"
    r"|\b(?:but|whereas|although|though|however|yet|and|because|since|as|so|while)\b",
    re.IGNORECASE,
)
_CONNECTIVE = re.compile(r"\b(?:and|or|nor)\b\s*$", re.IGNORECASE)
_LEAD = re.compile(r"^(?:thus|therefore|hence|which means|meaning|or|nor)\b\s*")
_REF = r"(?:evidence|sources?|information|info|passages?|documents?|items?|context|data)"
_SUBJECT = (
    r"(?:the |any |this |that |such )?(?:provided |available |given |retrieved |supplied "
    rf"|cited |listed )?{_REF}(?: provided| available| given| supplied| itself| here)?"
    r"(?: also| only| even)?"
)
_IN_REF = (
    r"(?: (?:in|by|from|within|anywhere in|among) (?:the |any of the |any |these |those )?"
    rf"(?:provided |available |given |supplied |retrieved |cited )?{_REF}"
    r"(?: provided| available| given| supplied)?)?"
)
_EXPLICIT = re.compile(
    rf"\b{_REF}\b|\b(?:provided|supplied)\b"
    r"|\bunsupported\b(?! by (?!the (?:provided |given |available |supplied )?"
    r"(?:evidence|sources?|information)))"
)
_REPORTING = (
    r"(?:state|say|mention|specify|provide|indicate|name|give|list|include|contain|address"
    r"|confirm|report|identify|support|show|explain|describe|establish|answer|record|cover"
    r"|detail|discuss|settle|clarify|reveal|note|document|link|determine|tell)"
)
_NEG = r"(?:does not|do not|doesn't|don't|did not|didn't|cannot|can't|could not|never|fails? to)"
_ADV = r"(?: (?:explicitly|directly|clearly|specifically|actually|even|further|otherwise))?"
_NOT_ABSENCE_OBJECT = re.compile(
    r"^(?:otherwise|the contrary|the opposite|anything (?:else|different|contrary))\b"
)
_SAFE = r"(?:provided|specified|stated|mentioned|indicated|addressed|supported|explained)"
_UNSAFE = (
    r"(?:given|identified|named|found|listed|included|reported|documented|covered|available"
    r"|recorded|confirmed)"
)
_OBJ = r"(?: (?P<obj>.+))?$"
_INABILITY = [
    # inability: bare, passive with a subject, or with a pronoun subject; a tail only of a
    # question form or of where it was looked for
    re.compile(
        r"^(?:cannot|can't|could not|unable to) (?:determine|answer|confirm|verify|establish"
        r"|say|tell|know)(?:$| (?:whether|if|what|which|who|whom|whose|where|when|why|how"
        r"|from|based on|with|using|the answer)\b.*$)"
    ),
    re.compile(
        r"^(?:[\w' .-]{1,60}? )?(?:cannot|can't|could not) be (?:determined|answered|confirmed"
        r"|verified|established)(?:$| (?:from|based on|with|using|given|whether|if)\b.*$)"
    ),
    re.compile(
        r"^(?:it|we|one|i|this|that) (?:cannot|can't|could not) (?:determine|answer|confirm"
        r"|verify|establish|say|tell|know)(?:$| (?:whether|if|what|which|who|whom|whose|where"
        r"|when|why|how|from|based on)\b.*$)"
    ),
    re.compile(
        r"^(?:it is )?(?:impossible|not possible) to (?:determine|answer|say|tell|know)"
        r"(?:$| (?:whether|if|what|which|who|where|when|why|how|from|based on)\b.*$)"
    ),
    re.compile(
        r"^(?:unknown|not known|unclear|undetermined|indeterminate|not indicated|not determined"
        r"|not determinable|no answer|not answerable|unanswerable|unsupported|not provided"
        r"|not stated|not specified|insufficient (?:evidence|information|data)"
        r"(?: to (?:determine|answer|say|tell|know))?)"
        rf"{_IN_REF}(?:$| (?:whether|if|from|based on|as to)\b.*$)"
    ),
    re.compile(
        r"^no answer (?:can|could) be (?:derived|found|determined|given|established)"
        r"(?: (?:from|in|with) (?:the )?(?:provided |available |given |supplied )?"
        r"(?:evidence|sources?|information|passages?|documents?))?$"
    ),
    re.compile(
        r"^it is (?:unclear|unknown|not clear|not known)(?:$| (?:whether|if|what|which|who"
        r"|where|when|why|how|from)\b.*$)"
    ),
]
_ABSENCE = [
    # the evidence as subject with a negated reporting verb, or providing / showing nothing
    re.compile(rf"^{_SUBJECT} {_NEG}{_ADV} {_REPORTING}(?:s|d)?{_OBJ}"),
    re.compile(
        rf"^{_SUBJECT} (?:lacks?|(?:is |are )?silent|(?:is |are )?insufficient"
        r"|(?:provides?|gives?|contains?|offers?|has|have|includes?|mentions?|says?|shows?"
        r"|indicates?|records?|lists?) (?:no|nothing|neither)\b)" + _OBJ
    ),
    re.compile(rf"^none of the (?:provided |available |supplied )?{_REF} {_REPORTING}s?{_OBJ}"),
    re.compile(
        r"^(?:it|they) (?:provides?|gives?|contains?|offers?|has|have) no "
        r"(?:support|information|evidence|data|details?|mention|indication)\b" + _OBJ
    ),
    # no evidence / information ... ; no <thing> is provided
    re.compile(
        r"^no (?:supporting |direct |relevant |specific |further |such |explicit )?"
        r"(?:evidence|information|info|data|details?|mention|indication|support|answer)"
        r"(?: (?:found|provided|available|given|exists?|is available))?" + _OBJ
    ),
    re.compile(
        rf"^no [\w' .-]{{1,60}}? (?:is |are |was |were )?{_SAFE}"
        rf"(?: (?:for|about|on|regarding|of) [^:]{{1,80}}?)?{_IN_REF}$"
    ),
    *_INABILITY,
    re.compile(
        r"^[\w' .-]{1,80}? (?:is |are |was |were |remains? )?"
        r"(?:unknown|unclear|unspecified|undetermined|not determinable|not known)$"
    ),
    # <what> is not provided [in the evidence]
    re.compile(
        r"^(?:[^:]{1,100}? )?(?:is |are |was |were |has been |have been )?not"
        rf"(?: explicitly| directly| clearly| specifically)? {_SAFE}{_IN_REF}"
        r"(?: (?:either|here|there|anywhere))?$"
    ),
    # <what> is unsupported [by the evidence]
    re.compile(
        r"^(?:[^:]{1,100}? (?:(?:is|are|was|were|remains?) )?)?(?:unsupported|not supported)"
        r"(?: by (?:the )?(?:provided |given |available |supplied )?"
        r"(?:evidence|sources?|information))?$"
    ),
    re.compile(r"^unsupported (?:claim|answer|statement|part|comparison)$"),
    re.compile(r"^(?:lacks?|missing) [\w' /.-]{1,80}(?:data|information|evidence|details?|info)$"),
]
# need the evidence named in the same clause
_GUARDED = [
    re.compile(rf"^no [\w' .-]{{1,60}}? (?:is |are |was |were )?{_UNSAFE}{_IN_REF}$"),
    re.compile(
        r"^(?:[^:]{1,100}? )?(?:is |are |was |were |has been |have been )?not"
        rf"(?: explicitly| directly| clearly| specifically)? {_UNSAFE}{_IN_REF}$"
    ),
]
# a bare noun-phrase continuation after "and" / "or" / "nor"
_VERBISH = re.compile(
    r"\b(?:is|are|was|were|be|been|being|has|have|had|do|does|did|will|would|can|could"
    r"|shall|should|may|might|must|that|which|who)\b|\b\w+ed\b|\b" + _REPORTING + r"s\b"
)
# the predicate a coordinated subject needs ("X and Y are not provided")
_PLURAL_ABSENCE = re.compile(
    r"\bare (?:not \w+|unknown|unclear|unspecified|undetermined|unsupported)\b"
)
_ASCII = str.maketrans({"’": "'", "‘": "'", "‑": "-", "‐": "-"})


def _clauses(sentence: str) -> list[tuple[str, str, bool]]:
    """(clause as written, lowercased, follows "and" / "or" / "nor" / "as") per clause."""
    text = fold(markers.strip(sentence)).translate(_ASCII).replace("[unsupported]", " ")
    # a short parenthesised token is part of a name, not a clause: "Olaf (II)", "director(s)"
    text = re.sub(r"\([A-Za-z]{1,4}\)", "", text)
    out: list[tuple[str, str, bool]] = []
    pos, joined = 0, False
    for m in [*_SPLIT.finditer(text), None]:
        end = m.start() if m is not None else len(text)
        part = " ".join(text[pos:end].split()).strip(" .!?\"'*")
        if part:
            starts_or = bool(re.match(r"(?:or|nor)\b", part.lower()))
            low = _LEAD.sub("", part.lower()).strip()
            if low:
                out.append((part, low, joined or starts_or))
        if m is not None:
            joined = bool(_CONNECTIVE.search(m.group())) or m.group().lower() == "as"
            pos = m.end()
    return out


def _is_absence(clause: str, licensed: bool = False) -> bool:
    """An absence clause (module docstring). `licensed`: another clause of the sentence is
    an absence clause that names the evidence, so a guarded participle ("the city is not
    identified", "no date is given") counts here without naming it again (P-A)."""
    for p in _ABSENCE:
        m = p.search(clause)
        if m is None:
            continue
        obj = m.groupdict().get("obj")
        if obj and _NOT_ABSENCE_OBJECT.search(obj):
            continue
        return True
    return bool(licensed or _EXPLICIT.search(clause)) and any(p.search(clause) for p in _GUARDED)


def _is_noun_continuation(written: str, low: str) -> bool:
    """A bare noun phrase listing more of what is missing ("... home size and average
    family size information"): short, no digit, no capitalised word, no verb-like word."""
    words = low.split()
    return (
        0 < len(words) <= 14
        and not any(ch.isdigit() for ch in low)
        and not any(w[:1].isupper() for w in written.split())
        and not _VERBISH.search(low)
    )


def is_abstention(sentence: str) -> bool:
    """True when the sentence only says the evidence is silent (module docstring); a
    sentence that asserts anything about the world, or is in doubt, is False."""
    clauses = _clauses(sentence)
    if not clauses:
        return False
    # P-A: a clause naming the evidence in an absence licenses the guarded participles of
    # the others ("...; the city is not identified")
    licensed = any(_is_absence(low) and _EXPLICIT.search(low) for _, low, _ in clauses)
    absent = [_is_absence(low, licensed) for _, low, _ in clauses]
    for i, (written, low, joined) in enumerate(clauses):
        if absent[i]:
            continue
        if i > 0 and joined and _is_noun_continuation(written, low):
            continue  # "... lacks X and Y", "... recognizes him as a saint"
        nxt = clauses[i + 1] if i + 1 < len(clauses) else None
        if (
            nxt is not None
            and nxt[2]
            and absent[i + 1]
            and _PLURAL_ABSENCE.search(nxt[1])
            and _is_noun_continuation(written, low)
        ):
            continue  # a coordinated subject: "the poverty line and the source are unspecified"
        return False
    return any(
        _EXPLICIT.search(low) or any(p.search(low) for p in _INABILITY) for _, low, _ in clauses
    )

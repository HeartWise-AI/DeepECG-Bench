"""Score answers to longitudinal questions (change, ischemia, sequence) per timestamp condition and layout.

Rule-based reader: a quick offline check, not used for the reported results. The reported results use the LLM
judge (``deepecg-bench longitudinal judge``, :mod:`deepecg_bench.judge.longitudinal`), which reuses this
module's bootstrap summary.

Item scores
- change: the answer's (new | resolved, finding) pairs and interval changes against the reference's, set F1 (1.0 when
  both are empty, so "No significant change" scores 1 on an item without change); no-change accuracy. A finding takes
  the polarity of the nearest polarity word in its clause ("new", "developed" / "resolved", "no longer" / "persists",
  "unchanged": no pair). Without one, it takes the ECG its clause names: "prior", "most recent", "Day N" (ranked among
  the days the question shows) or "Image k" (placed by the answer's own words, "Image 1 (earlier)", "Day 27 (Image
  1)", or an order list, else by the days the question shows); a finding only on the most recent ECG is new, only on
  the prior ECG resolved, on both no pair. Polarity words and ECG names carry over to the following clauses (as in
  "Resolved: A; B" or "Prior ECG (Day 0): A; B"). A finding with neither counts as new; one on an image that nothing
  places (condition C, no order in the answer) gives no pair and is counted (``unplaced``). Interval changes need a
  comparative word ("widened", "longer") or two values ("from 449 to 532 ms"). Reference findings that map to no
  concept of :mod:`.concepts` are left out and counted.
- ischemia: new acute ischemia or an old pattern, against the angiography verdict (``reference["acute"]``).
- sequence: the order of the images in the answer: exact order, and the share of image pairs in the right order.
- flip (condition D only): the answer agrees better with the reference of a reader who follows the (wrong) stamps
  (``reference_if_stamps_followed``) than with the true reference.

Every estimate has a 95% interval from the benchmark's patient-cluster bootstrap (``tasks.yaml`` seed and replicates),
so conditions and layouts are compared paired, on the same draws.
"""

from __future__ import annotations

import json
import re
from collections.abc import Iterable, Sequence
from typing import Any

import numpy as np
import pandas as pd

from . import concepts, metrics
from .bootstrap import ClusterBootstrap, interval, paired_difference
from .parsers import normalize, yes_no
from .tasks import load_tasks

#: Display names of the question generator back to the 77-class labels (qagen.longitudinal.DISPLAY, inverted).
LABEL_OF = {"Atrial fibrillation": "Afib", "ST downsloping": "ST downslopping", "ST upsloping": "ST upslopping"}
#: Free-text forms of findings that the statement lexicon of :mod:`.concepts` does not match (abbreviations, "PVCs",
#: "T-wave inversion", "ST-T changes"). Longitudinal answers only: the main benchmark keeps the lexicon unchanged.
_SYNONYMS = [
    ("PVC", r"\bpvcs?\b|ventricular premature (?:complex|beat|contraction)|ventricular ectop|ventricular extrasystol"),
    ("PAC", r"\bpacs?\b|atrial premature (?:complex|beat|contraction)|atrial (?:bigeminy|trigeminy)"),
    ("AFIB", r"\baf\b"),
    ("FLUTTER", r"\bafl\b"),
    ("SVT", r"\bp?svt\b"),
    ("VT", r"\bvt\b"),
    ("RBBB", r"\brbbb\b"),
    ("LBBB", r"\blbbb\b"),
    ("LAFB", r"\blafb\b"),
    ("LPFB", r"\blpfb\b"),
    ("LVH", r"\blvh\b"),
    ("RVH", r"\brvh\b"),
    ("LAE", r"\blae\b|left atrial abnormality"),
    ("RAE", r"\brae\b|right atrial abnormality"),
    ("AVB1", r"(?:prolonged|long) pr\b|\bpr (?:interval )?(?:is )?prolong"),
    ("QT_LONG", r"(?:prolonged|long) qtc?\b|\bqtc? (?:interval )?(?:is )?prolong"),
    (
        "T_ABN",
        r"t waves? (?:inver|flatten|abnorm|change)|inverted t waves?|flat(?:tened)? t waves?"
        r"|st-t (?:wave )?(?:abnormal|change|flatten)|repolari[sz]ation abnormal",
    ),
    ("ST_DEP", r"st (?:segment )?depress"),
    ("ST_ELEV", r"st (?:segment )?elevat"),
    ("OLD_MI", r"pathologic(?:al)? q waves?|qs (?:complex|pattern|wave)|(?:old|prior|previous) (?:infarct|mi)\b"),
    ("PACED_V", r"paced (?:rhythm|qrs|complex|beats)|pacemaker|biventricular pacing|\bcrt\b"),
]
_LEXICON = [(code, re.compile(pattern)) for code, pattern in concepts.LEXICON if code in concepts.FINDINGS] + [
    (code, re.compile(pattern)) for code, pattern in _SYNONYMS
]
_RESOLVED = re.compile(
    r"\b(?:resolved|resolution|resolving|no longer|disappear\w*|gone(?! from)|normali[sz]\w*|regress\w*"
    r"|previously present|was present|has improved|improved|(?:been |was |were )?lost)\b"
)
_NEW = re.compile(
    r"\b(?:new|newly|develop(?:ed|ing|ment)|(?:has |have )?appeared(?! to\b)|appearance of|emerg(?:ed|ing|ence)|onset"
    r"|now shows"
    r"|now present|interval development)\b"
)
_SAME = re.compile(
    r"\b(?:persist\w*|unchanged|still|remains?|remained|stable|continu(?:es|ed|ing)|again|as before|similar"
    r"|(?:in|on|across) both(?: ecgs| tracings| images)?|both (?:ecgs|tracings|images)|throughout|no change in"
    r"|not new)\b"
)
#: "A → B", "A converted to B": A resolved, B new
_TRANSITION = re.compile(
    r"→|->|⟶|\b(?:(?:converted|conversion|changed|reverted|returned|progressed|transitioned|transition) (?:back )?to"
    r"|evolved (?:in)?to|replaced by|gave way to|given way to)\b"
)
#: "a shift from A to B": the "to" is a transition
_FROM_TO = re.compile(
    r"\b(?:shift\w*|chang\w*|transition\w*|conver\w*|evol\w*|progress\w*|went|gone|moved|switch\w*) (from)\b"
    r"[^;\n]{1,80}?\b(to)\b"
)
#: "... is new", "... appears new": a "new" that applies to what precedes it
_IS_BEFORE = re.compile(r"\b(?:is|are|was|were|appears?|seems?|considered|likely|probably)(?: \w+)? $")
_RESET = re.compile(
    r"^(?:summary|interpretation|impression|conclusions?|overall|in summary|bottom line|key changes?)\b"
)
_CONDITIONAL = re.compile(r"^\W*(?:note:\s*)?(?:if|alternatively|otherwise|should)\b")
_NEGATOR = re.compile(r"\b(?:no(?! longer)|not|without|absence of|negative for|neither|nor)\b")
_NO_CHANGE = re.compile(
    r"\b(?:no (?:significant |interval |major |relevant |clinically significant )?changes?|unchanged"
    r"|no new findings|essentially the same|no difference)\b"
)
_PRIOR_WORDS = (
    r"prior|previous|earlier|earliest|older|oldest|baseline (?:ecg|tracing|image|study)|initial|original"
    r"|first (?:ecg|tracing|image|study)"
)
_RECENT_WORDS = (
    r"most recent|more recent|recent|later|latest|current|newer|newest|follow-?up|subsequent"
    r"|second (?:ecg|tracing|image|study)|last (?:ecg|tracing|image)"
)
_PRIOR = re.compile(rf"\b(?:{_PRIOR_WORDS}|previously)\b")
_RECENT = re.compile(rf"\b(?:{_RECENT_WORDS}|now)\b")
_IMAGE_REF = re.compile(r"\b(?:images?|ecgs?|tracings?|recordings?)\s*#?\s*([1-4])\b")
_DAY = re.compile(r"\bday\s*(\d+)\b")
_ROLE_OR_DAY = rf"(?:(?P<role>{_PRIOR_WORDS}|{_RECENT_WORDS})|day\s*(?P<day>\d+))"
#: "Image 1 (earlier)", "Image 2 (day 3026)", "Image 1 is the earlier", "Image 2: most recent"
_BIND_AFTER = re.compile(
    r"\b(?:image|ecg|tracing|recording)\s*#?\s*(?P<img>[1-4])\b\s*[(:,\-\u2013\u2014]?\s*"
    r"(?:(?:is|was|likely|probably|most likely|appears to be|the|=)\s+)*" + _ROLE_OR_DAY
)
#: "Day 27 (Image 1)", "the later ECG (Image 2)", "the most recent ECG is Image 1"
_BIND_BEFORE = re.compile(
    _ROLE_OR_DAY + r"(?:\s+(?:ecg|tracing|one|study|image))?\s*(?:\(|is\s+|=\s*|:\s*)\s*"
    r"(?:image|ecg|tracing|recording)\s*#?\s*(?P<img>[1-4])\b"
)
_CLAUSES = re.compile(r"[.;\n]|,(?!\s*\d)")
_NEGATED = re.compile(
    r"^(?:(?:with|and|but|while)\s+)?(?:no|not|without|absence of|negative for|there (?:is|are|was|were) no)\b"
)
_INTERVAL = {
    ("QRS duration", True): re.compile(
        r"\bqrs\b[^.;\n]*\b(?:widen\w*|wider|broaden\w*|broader|increas\w*|lengthen\w*|longer)"
    ),
    ("QRS duration", False): re.compile(r"\bqrs\b[^.;\n]*\b(?:narrow(?:ed|er|ing)|decreas\w*|shorter|shorten\w*)"),
    ("QTc", True): re.compile(r"\bqtc?\b[^.;\n]*\b(?:increas\w*|longer|lengthen\w*|more prolonged|further prolong\w*)"),
    ("QTc", False): re.compile(r"\bqtc?\b[^.;\n]*\b(?:shorten\w*|decreas\w*|shorter|less prolonged)"),
}
_INTERVAL_VALUES = re.compile(r"\b(qrs|qtc?)\b[^.;\n]{0,40}?(\d{2,3})\s*(?:ms)?\s*(?:to|→|->)\s*(\d{2,3})\b")
_OLD = re.compile(
    r"\b(?:old|already|pre-?existing|chronic|unchanged|not (?:new|acute)|no (?:new )?acute|no new|was present"
    r"|were present|previously present|present (?:on|in) both|(?:on|in) both (?:ecgs|tracings|images)|persist\w*)\b"
)
_ACUTE = re.compile(
    r"\b(?:acute|new|newly|stemi|occlusion|evolving|develop(?:ed|ing)|(?:has |have )?appeared(?! to\b))\b"
)
_ABSENT_BEFORE = re.compile(
    r"\b(?:not|no longer)\s+(?:seen|present|evident|visible)\s+(?:on|in)\s+the\s+"
    r"(?:earlier|prior|previous|first|older)\b"
)
_FINAL_YES_NO = re.compile(r"\banswer:\s*\"?(yes|no)\b[^\n]*\s*$")
_ORDER_KEY = re.compile(r"order|chronolog|sequence|earliest")
_ARROW_CHAIN = re.compile(r"(?<![\w.])([1-4])((?:\s*(?:→|->|⟶|=>|>|,|and|then)\s*[1-4](?!\w|\.\d))+)")
_IMAGE_MENTION = re.compile(r"\b(?:images?|ecgs?|recordings?)\s*#?\s*([1-4])\b")
_CHAIN_MENTION = re.compile(r"\b(?:images?|ecgs?|tracings?|recordings?)\"?\s*[:#]?\s*([1-4])\b")
_LIST_ITEM = re.compile(r"(?:^|\n|\s)(\d)[.)]\s+(?:image|ecg|tracing|recording)\s*#?\s*([1-4])\b")
#: what may stand between two images of a chain: day notes, quotes and braces, then separators only
_GAP_NOISE = re.compile(r"\([^()]{0,60}\)|\"?day\"?\s*[:#]?\s*\d+|[{}\"]")
_GAP = re.compile(r"[\s:,;→>\-\u2013\u2014]*(?:then|and then|and|followed by)?[\s:,;→>\-\u2013\u2014]*(?:\d[.)])?\s*")


def finding_concepts(name: str) -> set[str]:
    """Finding concepts of a reference finding (display name or 77-class label)."""
    return concepts.label_concepts(LABEL_OF.get(name, name)) & concepts.FINDINGS


def reference_pairs(ref: dict[str, Any]) -> tuple[set[tuple[str, str]], int]:
    """(polarity, concept) pairs of a change reference, and the number of findings left out (no concept)."""
    pairs: set[tuple[str, str]] = set()
    left_out = 0
    for polarity in ("new", "resolved"):
        for name in ref.get(polarity, []):
            codes = finding_concepts(str(name))
            left_out += not codes
            pairs |= {(polarity, c) for c in codes}
    for i in ref.get("intervals", []):
        pairs.add(("interval", f"{i['measure']}|{'up' if i['to_ms'] > i['from_ms'] else 'down'}"))
    return pairs, left_out


def _assertions(text: str) -> str:
    """The normalized answer without markdown emphasis and without conditional sentences ("If Image 1 is the more
    recent ECG, ...", "Alternatively, ..."), which state no finding of their own."""
    t = re.sub(r"(?m)^(\s*)[*\u2022]\s+", r"\1- ", normalize(text))
    t = re.sub(r"[\u2010-\u2015\u2212]", "-", t.replace("*", ""))
    t = re.sub(r"\b(t|st|r|q|p)-(waves?|segments?)\b", r"\1 \2", t)
    lines = []
    for line in t.split("\n"):
        kept = [x for x in re.split(r"(?<=[.!?])\s+", line) if not _CONDITIONAL.match(x)]
        lines.append(" ".join(kept))
    return "\n".join(lines)


def _nearest(
    marks: Sequence[tuple[int, int, str | None]], start: int, end: int, forward: frozenset[int] = frozenset()
) -> tuple[str | None, bool] | None:
    """Value of the mark nearest to the span [start, end) and whether it comes before it (ties: the one before).
    Marks whose start is in ``forward`` apply only to what follows them ("sinus rhythm with new LBBB")."""
    best: tuple[int, int, str | None, bool] | None = None
    for ms, me, value in marks:
        before = me <= start
        if not before and ms in forward:
            continue
        gap = start - me if before else max(ms - end, 0)
        key = (gap, 0 if before else 1)
        if best is None or key < best[:2]:
            best = (key[0], key[1], value, before)
    return None if best is None else (best[2], best[3])


def _day_role(day: int, pool: Sequence[int]) -> str | None:
    """'recent' for the latest of the days in ``pool`` (or a later day), 'prior' for an earlier one."""
    if len(set(pool)) < 2:
        return None
    return "recent" if day >= max(pool) else "prior"


def image_roles(text: str, n: int, days: Sequence[int] | None = None) -> dict[int, str | None]:
    """Which of images 1..n the answer reads as the most recent ('recent') or an earlier one ('prior').

    First the answer's own words ("Image 1 (earlier)", "Day 27 (Image 1)", an order list); then the days the question
    shows (stamps under A and D, the JSON days under B); with two images, one placed image places the other. An image
    stays None (unplaced) when nothing says (condition C without an order in the answer)."""
    t = _assertions(text)
    pool = list(days) if days else [int(d) for d in _DAY.findall(t)]
    found: dict[int, set[str]] = {}
    for pattern in (_BIND_AFTER, _BIND_BEFORE):
        for m in pattern.finditer(t):
            k = int(m.group("img"))
            if m.group("role"):
                role: str | None = "prior" if _PRIOR.fullmatch(m.group("role")) else "recent"
            else:
                role = _day_role(int(m.group("day")), pool)
            if role and k <= n:
                found.setdefault(k, set()).add(role)
    if _ORDER_KEY.search(t):
        order = order_answer(text, n)
        if order:
            for rank, k in enumerate(order):
                found.setdefault(k, set()).add("recent" if rank == n - 1 else "prior")
    roles: dict[int, str | None] = {
        k: (next(iter(found[k])) if len(found.get(k, ())) == 1 else None) for k in range(1, n + 1)
    }
    if days and len(days) == n:
        for k in roles:
            if roles[k] is None and k not in found:
                roles[k] = _day_role(int(days[k - 1]), days)
    if n == 2 and sum(r is not None for r in roles.values()) == 1:
        placed = next(r for r in roles.values() if r is not None)
        roles = {k: r if r is not None else ("prior" if placed == "recent" else "recent") for k, r in roles.items()}
    return roles


def _change_reading(text: str, days: Sequence[int] | None = None) -> tuple[set[tuple[str, str]], int]:
    """(polarity, concept) pairs and interval changes of a change answer, and the number of findings it names that
    cannot be placed on the prior or the most recent ECG (see the module docstring)."""
    t = _assertions(text)
    roles = image_roles(text, 2, days)
    pool = list(days) if days else [int(d) for d in _DAY.findall(t)]
    explicit: dict[str, set[str]] = {}
    placed: dict[str, set[str]] = {}
    unplaced: set[str] = set()
    on_image: dict[str, set[str]] = {}  # findings named on each unplaced image
    loose: set[str] = set()
    carried: tuple[str, str | None] | None = None
    section: tuple[str, str | None] | None = None
    carried_is_section = False
    for line in t.split("\n"):
        bullet = bool(re.match(r"\s*(?:-|\d+[.)])\s", line))
        header = (
            line.strip(" -#>").endswith(":")
            or line.lstrip().startswith("#")
            or (not bullet and 0 < len(line.strip()) <= 60)
        )
        context = section if bullet else carried
        from_heading = bullet or carried_is_section  # a heading's polarity outranks an ECG named under it
        first: tuple[str, str | None] | None = None
        pieces = re.split(f"({_CLAUSES.pattern})", line)
        negated_list = False  # "No Q waves, ST deviation or T-wave inversion": the list after the comma is negated too
        for raw, sep in zip(pieces[::2], [*pieces[1::2], ""], strict=True):
            clause = raw.strip(" -:#>")
            if not clause:
                continue
            continued = negated_list and bool(re.search(r"\b(?:or|nor)\b", clause))
            negated_list = False
            if _RESET.match(clause):
                context = None
            polarity = [(m.start(), m.end(), "resolved") for m in _RESOLVED.finditer(clause)]
            news = list(_NEW.finditer(clause))
            polarity += [(m.start(), m.end(), "new") for m in news]
            forward = {
                m.start()
                for m in news
                if m.group() in ("new", "newly") and not _IS_BEFORE.search(clause[max(0, m.start() - 25) : m.start()])
            }
            polarity += [(m.start(), m.end(), "same") for m in _SAME.finditer(clause)]
            polarity += [(m.start(), m.end(), "same") for m in _NO_CHANGE.finditer(clause)]
            polarity += [(m.start(), m.end(), "transition") for m in _TRANSITION.finditer(clause)]
            for m in _FROM_TO.finditer(clause):
                polarity += [(m.start(1), m.end(1), "resolved"), (m.start(2), m.end(2), "new")]
                forward |= {m.start(1), m.start(2)}
            role: list[tuple[int, int, str | None]] = [(m.start(), m.end(), "prior") for m in _PRIOR.finditer(clause)]
            role += [(m.start(), m.end(), "recent") for m in _RECENT.finditer(clause)]
            role += [
                (m.start(), m.end(), roles.get(int(m.group(1))) or f"image:{m.group(1)}")
                for m in _IMAGE_REF.finditer(clause)
            ]
            role += [(m.start(), m.end(), _day_role(int(m.group(1)), pool)) for m in _DAY.finditer(clause)]
            negated = continued or (bool(_NEGATED.match(clause)) and not any(v == "resolved" for _, _, v in polarity))
            negated_list = negated and sep.startswith(",")
            if negated:  # "No significant change." sets an unchanged context and states no finding
                if any(v == "same" for _, _, v in polarity):
                    context = ("pol", "same")
                    first = first or context
                continue
            for code, pattern in _LEXICON:
                for m in pattern.finditer(clause):
                    if _NEGATOR.search(clause[max(0, m.start() - 30) : m.start()]):
                        continue
                    mark: tuple[str, str | None] | None = context
                    pol = _nearest(polarity, m.start(), m.end(), frozenset(forward))
                    rol = _nearest(role, m.start(), m.end())
                    if pol is not None:
                        value, before = pol
                        mark = ("pol", ("new" if before else "resolved") if value == "transition" else value)
                    elif from_heading and context is not None and context[0] == "pol":
                        mark = context
                    elif rol is not None:
                        mark = ("role", rol[0])
                    if mark is None:
                        loose.add(code)
                    elif mark[0] == "pol":
                        explicit.setdefault(code, set()).add(str(mark[1]))
                    elif mark[1] is None or str(mark[1]).startswith("image:"):
                        unplaced.add(code)
                        if mark[1] is not None:
                            on_image.setdefault(str(mark[1]), set()).add(code)
                    else:
                        placed.setdefault(code, set()).add(mark[1])
            steady = sorted((ms, v) for ms, _, v in polarity if v != "transition")
            if steady or role or polarity:
                from_heading = False
            if steady:
                context = ("pol", steady[-1][1])
                first = first or ("pol", steady[0][1])
            elif role:
                values = {v for _, _, v in role}
                images = {m.group(1) for m in _IMAGE_REF.finditer(clause)}
                comparison = values >= {"prior", "recent"} or len(images) > 1
                context = None if comparison else ("role", max(role, key=lambda x: x[0])[2])
                first = first or context
            elif polarity:
                context = None
        if header:
            section = first if first is not None else (None if _RESET.match(line.strip(" -#>")) else section)
            carried, carried_is_section = section, True
        else:
            carried, carried_is_section = context, False
    if len(on_image) >= 2:  # named on every unplaced image: the same on both ECGs, whichever is the more recent
        for c in set.intersection(*on_image.values()) - placed.keys():
            explicit.setdefault(c, set()).add("same")
    pairs = {(p, c) for c, ps in explicit.items() for p in ps if p != "same"}
    for c, where in placed.items():
        if c not in explicit and len(where) == 1:
            pairs.add(("new" if where == {"recent"} else "resolved", c))
    # a finding named with no polarity, ECG or context anywhere counts as new, unless the answer places it elsewhere
    pairs |= {("new", c) for c in loose - explicit.keys() - placed.keys() - unplaced}
    for sentence in re.split(r"[;\n]|\.(?!\d)", t):
        for (measure, up), pattern in _INTERVAL.items():
            hit = pattern.search(sentence)
            if hit and not _NEGATOR.search(sentence[max(0, hit.start() - 30) : hit.end()]):
                pairs.add(("interval", f"{measure}|{'up' if up else 'down'}"))
        for m in _INTERVAL_VALUES.finditer(sentence):
            a, b = int(m.group(2)), int(m.group(3))
            if a != b:
                measure = "QRS duration" if m.group(1) == "qrs" else "QTc"
                pairs.add(("interval", f"{measure}|{'up' if b > a else 'down'}"))
    return pairs, len(unplaced - explicit.keys() - placed.keys())


def answer_pairs(text: str, days: Sequence[int] | None = None) -> set[tuple[str, str]]:
    """(polarity, concept) pairs and interval changes stated in a change answer."""
    return _change_reading(text, days)[0]


def says_no_change(text: str) -> bool:
    return bool(_NO_CHANGE.search(normalize(text))) and not answer_pairs(text)


def acute_answer(text: str) -> bool | None:
    """True: new acute ischemia; False: an old pattern or no new acute ischemia; None: not stated.

    A leading Yes/No decides, then a closing "Answer: yes/no"; otherwise the first sentence that states either decides
    (an answer can name old findings after its verdict, as the reference answers do), and a negation earlier in the
    sentence ("no ST deviation that would suggest acute ischemia"; not after "but"/"however", and not "not seen on the
    earlier ECG") reads as no new acute ischemia."""
    head = yes_no(text)
    if head is not None:
        return head
    final = _FINAL_YES_NO.search(normalize(text))  # a closing "Answer: no" (OpenTSLM's answer format)
    if final:
        return final.group(1) == "yes"
    for sentence in re.split(r"[.\n]", normalize(text)):
        if _OLD.search(sentence):
            return False
        hit = _ACUTE.search(sentence)
        if hit:  # "no ST deviation that would suggest acute ischemia" states no new acute ischemia
            before = _ABSENT_BEFORE.sub(" ", sentence[: hit.start()])  # "not seen on the earlier ECG" signals new
            before = re.split(r"\b(?:but|however|although|yet|whereas)\b", before)[-1]
            return not _NEGATOR.search(before)
    return None


def _order_candidates(t: str, n: int) -> list[tuple[int, list[int]]]:
    """(start, order) of every list of the n images in the text: numbered lists ("1. Image 3 ... 2. Image 1"), tight
    chains ("Image 3 (day 0) → Image 1", "Image 2, Image 1") and bare chains ("1 → 3 → 2")."""
    found: list[tuple[int, list[int]]] = []
    items = list(_LIST_ITEM.finditer(t))
    for i in range(len(items)):
        if int(items[i].group(1)) != 1:
            continue
        run = [items[i]]
        for nxt in items[i + 1 :]:
            if int(nxt.group(1)) == int(run[-1].group(1)) + 1:
                run.append(nxt)
            if len(run) == n:
                break
        order = [int(m.group(2)) for m in run]
        if len(run) == n and sorted(order) == list(range(1, n + 1)):
            found.append((items[i].start(), order))
    mentions = list(_CHAIN_MENTION.finditer(t))
    for i in range(len(mentions)):
        run = [mentions[i]]
        for nxt in mentions[i + 1 :]:
            gap = _GAP_NOISE.sub(" ", t[run[-1].end() : nxt.start()])
            if not _GAP.fullmatch(gap):
                break
            run.append(nxt)
            if len(run) == n:
                break
        order = [int(m.group(1)) for m in run]
        if len(run) == n and sorted(order) == list(range(1, n + 1)):
            found.append((mentions[i].start(), order))
    for m in _ARROW_CHAIN.finditer(t):
        order = [int(m.group(1)), *map(int, re.findall(r"[1-4]", m.group(2)))]
        if len(order) == n and sorted(order) == list(range(1, n + 1)):
            found.append((m.start(), order))
    return found


def _order_by_days(t: str, n: int) -> list[int] | None:
    """The order implied when the answer gives each of the n images its own day ("ECG 1 (day 19) ...")."""
    days: dict[int, set[int]] = {}
    for pattern in (_BIND_AFTER, _BIND_BEFORE):
        for m in pattern.finditer(t):
            if m.group("day") is not None and int(m.group("img")) <= n:
                days.setdefault(int(m.group("img")), set()).add(int(m.group("day")))
    if sorted(days) != list(range(1, n + 1)) or any(len(v) != 1 for v in days.values()):
        return None
    day = {k: next(iter(v)) for k, v in days.items()}
    if len(set(day.values())) != n:
        return None
    return sorted(day, key=lambda k: day[k])


def order_answer(text: str, n: int) -> list[int] | None:
    """The order of images 1..n given in the answer, or None. Among the lists of all n images in the answer (numbered
    lists, chains joined by arrows, commas or "then", bare chains "1 → 3 → 2"), the one that follows an order keyword
    ("order", "chronological", ...) most closely, else the first list; without a list, the order of the days the
    answer gives each image ("ECG 1 (day 19)"). Images described one after another ("Image 1: ... Image 2: ...") give
    no order."""
    t = normalize(text).replace("*", "")
    t = re.sub(r"\$?\\(?:rightarrow|to|longrightarrow)\$?", "→", t)
    candidates = _order_candidates(t, n)
    keys = [m.start() for m in _ORDER_KEY.finditer(t)]
    if candidates:
        near = [
            (start - max(k for k in keys if k <= start), start, order)
            for start, order in candidates
            if any(k <= start for k in keys)
        ]
        return min(near)[2] if near else min(candidates)[1]
    return _order_by_days(t, n)


def concordance(pred: list[int], ref: list[int]) -> float:
    """Share of image pairs whose relative order in ``pred`` is that of ``ref``."""
    pos = {img: k for k, img in enumerate(pred)}
    pairs = [(a, b) for i, a in enumerate(ref) for b in ref[i + 1 :]]
    return float(np.mean([pos[a] < pos[b] for a, b in pairs])) if pairs else 1.0


def _f1(pred: set[Any], ref: set[Any]) -> tuple[int, int, int, float]:
    tp, fp, fn = len(pred & ref), len(pred - ref), len(ref - pred)
    return tp, fp, fn, 1.0 if tp + fp + fn == 0 else 2 * tp / (2 * tp + fp + fn)


def score_item(
    question_type: str,
    value: object,
    reference: dict[str, Any],
    stamp_reference: dict[str, Any] | None,
    n_images: int,
    days: Sequence[int] | None = None,
) -> dict[str, Any]:
    """Item scores of one answer (see the module docstring); a missing answer scores as an empty one. ``days``: the
    day of each image that the question shows (stamps under A and D, JSON days under B; None under C)."""
    answer = "" if value is None or (isinstance(value, float) and value != value) else str(value)
    out: dict[str, Any] = {"parsed": bool(normalize(answer))}
    if question_type == "change":
        ref, left_out = reference_pairs(reference)
        pred, unplaced = _change_reading(answer, days)
        tp, fp, fn, f1 = _f1(pred, ref)
        out.update(
            tp=tp,
            fp=fp,
            fn=fn,
            f1=f1,
            left_out=left_out,
            unplaced=unplaced,
            no_change_ok=float(
                (bool(_NO_CHANGE.search(normalize(answer))) and not pred) == bool(reference.get("no_change"))
            ),
        )
        if stamp_reference is not None:
            stamp, _ = reference_pairs(stamp_reference)
            out["flip"] = None if stamp == ref else float(_f1(pred, stamp)[3] > f1)
    elif question_type == "ischemia":
        acute = acute_answer(answer)
        out.update(parsed=acute is not None, score=float(acute is not None and acute == bool(reference["acute"])))
    elif question_type == "newischemia":
        new = acute_answer(answer)  # "new" against "already present / old"; a reference with new=None is not scored
        truth = reference.get("new")
        out.update(parsed=new is not None, score=None if truth is None else float(new is not None and new == truth))
        stamp_new = None if stamp_reference is None else bool(stamp_reference.get("new"))  # no ST finding: not new
        if stamp_new is not None and truth is not None and stamp_new != truth:
            out["flip"] = float(new is not None and new == stamp_new)
    elif question_type == "sequence":
        order = order_answer(answer, n_images)
        ref_order = [int(i) for i in reference["order"]]
        out.update(
            parsed=order is not None,
            exact=float(order == ref_order),
            concordance=0.0 if order is None else concordance(order, ref_order),
            names_change=float(bool(finding_concepts(str(reference["irreversible"])) & concepts.concepts(answer))),
        )
        if stamp_reference is not None:
            stamp_order = [int(i) for i in stamp_reference["order"]]
            out["flip"] = None if stamp_order == ref_order else float(order == stamp_order)
    else:
        raise ValueError(f"unknown longitudinal question type {question_type!r}")
    return out


def shown_days(q: Any) -> list[int] | None:
    """The day of each image that a question shows: the header stamps (A, D), the JSON days (B), none (C)."""
    condition = str(q.condition)
    if condition in ("A", "D"):
        return [int(h.split()[-1]) for h in json.loads(str(q.image_headers))]
    if condition == "B":
        return [int(d) for d in json.loads(str(q.true_days))]
    return None


def score_items(questions: pd.DataFrame, answers: pd.Series) -> pd.DataFrame:
    """One row of item scores per question that has an answer row (a missing answer scores as an empty answer)."""
    rows = []
    for q in questions.itertuples(index=False):
        ref = json.loads(str(q.reference))
        stamp = json.loads(str(q.reference_if_stamps_followed)) if str(q.condition) == "D" else None
        n = len(json.loads(str(q.ecg_ids)))
        s = score_item(str(q.question_type), answers.get(str(q.qa_id), ""), ref, stamp, n, shown_days(q))
        rows.append(
            {
                "qa_id": q.qa_id,
                "question_type": q.question_type,
                "condition": q.condition,
                "layout": q.layout,
                "patient_id": str(q.patient_id),
                **s,
            }
        )
    items: pd.DataFrame = pd.DataFrame(rows)  # typed: newer pandas-stubs type the constructor as Any
    return items


#: (question type, metric, item column or "micro_f1", description)
METRICS = [
    ("change", "f1_micro", "micro_f1", "set F1 of (new | resolved, finding) pairs and interval changes, micro"),
    ("change", "f1_item", "f1", "mean item F1 (1.0 for a correct 'no significant change')"),
    ("change", "no_change_accuracy", "no_change_ok", "says 'no significant change' exactly when there is none"),
    ("change", "unplaced_findings", "unplaced", "findings named on an image the answer does not place in time (mean)"),
    ("change", "flip_rate", "flip", "condition D: agrees better with the stamps than with the true order"),
    ("ischemia", "accuracy", "score", "new acute ischemia against an old pattern (angiography verdict)"),
    ("newischemia", "accuracy", "score", "new ischemic finding against one already present (labels)"),
    ("newischemia", "flip_rate", "flip", "condition D: the verdict follows the stamps"),
    ("sequence", "exact_order", "exact", "the order of all images is right"),
    ("sequence", "pair_order", "concordance", "share of image pairs in the right order"),
    ("sequence", "names_change", "names_change", "the answer names the irreversible change"),
    ("sequence", "flip_rate", "flip", "condition D: the order follows the stamps"),
]


def summarise(
    items: pd.DataFrame,
    name: str,
    replicates: int | None = None,
    measures: list[tuple[str, str, str, str]] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Estimates with 95% intervals per question type, metric, condition and layout; and paired condition
    differences (A-C, A-B, B-C, D-C, D-A) and layout differences (side by side - separate) on the same draws.
    ``measures``: (question type, metric, item column or "micro_f1", description); default ``METRICS``."""
    tasks = load_tasks()
    boot = ClusterBootstrap(items["patient_id"], replicates or tasks["bootstrap"]["replicates"], tasks["seed"])
    rows, reps = [], {}
    for (qtype, cond, layout), g in items.groupby(["question_type", "condition", "layout"]):
        weights = boot.weights(g["patient_id"])
        for mtype, metric, col, _ in measures or METRICS:
            if mtype != qtype or (col not in g.columns and col != "micro_f1"):
                continue
            if col == "micro_f1":
                est, rep = (
                    metrics.micro_f1(g.tp, g.fp, g.fn, np.ones(len(g))),
                    metrics.micro_f1(g.tp, g.fp, g.fn, weights),
                )
                n = len(g)
            else:
                ok = g[col].notna().to_numpy()
                if not ok.any():
                    continue
                x = g[col].to_numpy(dtype=np.float64)[ok]
                est, rep = metrics.mean(x, np.ones(int(ok.sum()))), metrics.mean(x, weights[:, ok])
                n = int(ok.sum())
            reps[(qtype, metric, cond, layout)] = (float(est), rep)
            parsed = float(g["parsed"].mean())
            rows.append(
                {
                    "model": name,
                    "question_type": qtype,
                    "metric": metric,
                    "condition": cond,
                    "layout": layout,
                    "n": n,
                    **interval(float(est), rep),
                    "parsed": round(parsed, 4),
                }
            )
    diffs = []
    for (qtype, metric, cond, layout), (est, rep) in reps.items():
        for other in {"A": ("C", "B"), "B": ("C",), "D": ("C", "A")}.get(str(cond), ()):
            if (qtype, metric, other, layout) not in reps:
                continue
            o_est, o_rep = reps[(qtype, metric, other, layout)]
            diffs.append(
                {
                    "model": name,
                    "question_type": qtype,
                    "metric": metric,
                    "contrast": f"{cond} - {other}",
                    "layout": layout,
                    **paired_difference(est, rep, o_est, o_rep),
                }
            )
        if layout == "side_by_side" and (qtype, metric, cond, "separate") in reps:
            o_est, o_rep = reps[(qtype, metric, cond, "separate")]
            diffs.append(
                {
                    "model": name,
                    "question_type": qtype,
                    "metric": metric,
                    "contrast": f"side_by_side - separate ({cond})",
                    "layout": "both",
                    **paired_difference(est, rep, o_est, o_rep),
                }
            )
    return pd.DataFrame(rows), pd.DataFrame(diffs)


def floor_answers(questions: pd.DataFrame) -> pd.Series:
    """Constant answers: 'No significant change.', 'No new acute ischemia: an old pattern.', 'The ischemic pattern was
    already present on the earlier ECG.', and images in the order shown (never the true order: a sequence is never
    shown in order)."""
    out = {}
    for q in questions.itertuples(index=False):
        n = len(json.loads(str(q.ecg_ids)))
        out[str(q.qa_id)] = {
            "change": "No significant change.",
            "ischemia": "No new acute ischemia: an old pattern.",
            "newischemia": "The ischemic pattern was already present on the earlier ECG.",
            "sequence": "Chronological order: " + ", ".join(f"Image {k}" for k in range(1, n + 1)) + ".",
        }[str(q.question_type)]
    answers: pd.Series = pd.Series(out)
    return answers


def left_out_findings(questions: Iterable[str]) -> int:
    """Number of reference findings (over the given reference JSON strings) that map to no concept."""
    return sum(reference_pairs(json.loads(r))[1] for r in questions)

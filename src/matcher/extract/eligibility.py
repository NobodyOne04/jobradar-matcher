"""What a posting says about who can take it (matcher ADR 0006): required languages and their
level, the language the posting is written in, and visa sponsorship or right-to-work statements.

Deterministic regexes and stopword counts, no model. Precision comes first: a wrongly found
requirement can hide a job, so a language counts only next to a level word ("fluent German"),
a CEFR level ("German C1"), or a requirement word ("German is required"), never alone
("German customers").
"""

import re
from collections.abc import Callable
from typing import Literal

from pydantic import BaseModel

CEFR_ORDER = ["A1", "A2", "B1", "B2", "C1", "C2", "native"]
Level = Literal["A1", "A2", "B1", "B2", "C1", "C2", "native"]

LANGUAGES: dict[str, str] = {  # name (lower case) -> ISO 639-1
    "english": "en",
    "german": "de",
    "deutsch": "de",
    "french": "fr",
    "dutch": "nl",
    "flemish": "nl",
    "spanish": "es",
    "castilian": "es",
    "italian": "it",
    "portuguese": "pt",
    "polish": "pl",
    "russian": "ru",
    "ukrainian": "uk",
    "czech": "cs",
    "slovak": "sk",
    "hungarian": "hu",
    "romanian": "ro",
    "bulgarian": "bg",
    "greek": "el",
    "turkish": "tr",
    "swedish": "sv",
    "danish": "da",
    "norwegian": "no",
    "finnish": "fi",
    "icelandic": "is",
    "estonian": "et",
    "latvian": "lv",
    "lithuanian": "lt",
    "hebrew": "he",
    "arabic": "ar",
    "hindi": "hi",
    "japanese": "ja",
    "korean": "ko",
    "mandarin": "zh",
    "chinese": "zh",
    "cantonese": "zh",
    "thai": "th",
    "vietnamese": "vi",
    "indonesian": "id",
    "bahasa": "id",
    "malay": "ms",
    "melayu": "ms",
    "tagalog": "tl",
    "filipino": "tl",
}
_LANG = r"(" + "|".join(sorted(LANGUAGES, key=len, reverse=True)) + r")"

# Level words, strongest first: "native" C2 per the ADR, "fluent" C1, "business" B2...
_LEVEL_WORDS: list[tuple[Level, str]] = [
    ("C2", r"native(?:[\s-]level)?|mother[\s-]tongue|bilingual"),
    (
        "C1",
        r"fluent|fluency in|full professional(?: working)? proficiency|excellent|"
        r"proficient|proficiency in|advanced",
    ),
    (
        "B2",
        r"business[\s-](?:level|fluent|fluency)|(?:professional )?working proficiency(?: in)?|"
        r"strong|"
        r"very good|good command of|solid",
    ),
    ("B1", r"conversational|intermediate|working knowledge of|good"),
    ("A2", r"basic|elementary"),
]
_LEVEL_WORD = r"(" + "|".join(p for _, p in _LEVEL_WORDS) + r")"
_CEFR = r"\b([ABC][12])\b"
_REQUIRED_WORD = r"(?:is |are )?(?:required|a must|mandatory|essential|necessary)"

_PATTERNS = [
    # "fluent German", "native-level English", "fluency in Dutch and English"
    re.compile(
        _LEVEL_WORD
        + r" (?:in |level )?(?:both )?"
        + _LANG
        + r"(?: ?(?:and|&|/|,) ?"
        + _LANG
        + r")?",
        re.IGNORECASE,
    ),
    # "German (C1)", "English: B2", "English proficiency: C1", "German C1 level"
    re.compile(
        _LANG + r"(?: language)?(?: (?:skills|proficiency|level))?(?: ?[:(\-–])? ?" + _CEFR,
        re.IGNORECASE,
    ),
    # "German is required", "English required", "Japanese language skills are a must"
    re.compile(_LANG + r"(?: language)?(?: skills)? " + _REQUIRED_WORD, re.IGNORECASE),
    # "German speaking", "German-speaking"
    re.compile(_LANG + r"[ -]speaking\b", re.IGNORECASE),
    # "C1-level English", "B2 English"
    re.compile(_CEFR + r"[ -]?(?:level )?" + _LANG, re.IGNORECASE),
]
_REQUIRED_IN_CLAUSE = re.compile(
    r"\brequired\b|\bmust\b|\bmandatory\b|\bessential\b|\bnecessary\b", re.IGNORECASE
)
_OR = re.compile(r"\bor\b", re.IGNORECASE)
_ANY_LANG = re.compile(r"\b" + _LANG + r"\b", re.IGNORECASE)
_SENTENCE = re.compile(r"(?<=[.!?])\s+|;")
_PREFERRED_INLINE = re.compile(
    r"nice[\s-]to[\s-]have|\bbonus\b|\ba plus\b|\bpreferred\b|\bideally\b|\bdesirable\b|"
    r"\badvantage\b|\bwould be (great|nice|helpful)\b|\bnot required\b",
    re.IGNORECASE,
)


class LanguageRequirement(BaseModel):
    language: str  # ISO 639-1
    level: Level
    requirement: Literal["required", "preferred"]
    evidence: str


def _level_of(word: str) -> Level:
    w = word.casefold()
    for level, pattern in _LEVEL_WORDS:
        if re.fullmatch(pattern, w, re.IGNORECASE):
            return level
    return "B2"


def _cefr(code: str) -> Level:
    up = code.upper()
    for level in CEFR_ORDER:
        if level == up:
            return level  # type: ignore[return-value]  # CEFR_ORDER holds exactly the Level values
    return "B2"


MAX_LINE = 2000  # longer "lines" are pasted blobs, not requirement lines


def _norm(line: str) -> str:
    """Single spaces and a length cap before any pattern runs: the patterns use single literal
    spaces, never adjacent optional whitespace, so matching stays linear on hostile input."""
    return " ".join(line.split())[:MAX_LINE]


def _matches(sentence: str) -> list[tuple[int, str, Level]]:
    """(position, ISO code, level) of every language mention with a level or requirement."""
    out: list[tuple[int, str, Level]] = []
    for i, pattern in enumerate(_PATTERNS):
        for m in pattern.finditer(sentence):
            level: Level
            if i == 0:
                level, names = _level_of(m.group(1)), [g for g in m.groups()[1:] if g]
            elif i == 1:
                level, names = _cefr(m.group(2)), [m.group(1)]
            elif i == 4:
                level, names = _cefr(m.group(1)), [m.group(2)]
            else:
                level, names = "B2", [m.group(1)]
            out += [(m.start(), LANGUAGES[n.casefold()], level) for n in names]
    return out


def _clause_at(sentence: str, pos: int) -> str:
    start = sentence.rfind(",", 0, pos) + 1
    end = sentence.find(",", pos)
    return sentence[start : end if end >= 0 else len(sentence)]


def languages_required(lines: list[tuple[str, bool]]) -> list[LanguageRequirement]:
    """Language requirements on (line, in a preferred section) pairs; the strongest level and
    the strictest requirement win per language.

    Judged per sentence and clause: "Fluent in English, other European languages a plus" needs
    English. "Required" in the clause beats a "nice to have" heading. Two or more languages
    joined by "or" ("Thai, Vietnamese, or other ASEAN languages") are a choice, so none of them
    is required."""
    best: dict[str, LanguageRequirement] = {}
    for raw, preferred_section in lines:
        line = _norm(raw)
        for sentence in _SENTENCE.split(line):
            found = _matches(sentence)
            if not found:
                continue
            named = {LANGUAGES[m.group(1).casefold()] for m in _ANY_LANG.finditer(sentence)}
            choice = len(named) >= 2 and bool(_OR.search(sentence))
            for pos, code, level in found:
                clause = _clause_at(sentence, pos)
                req: Literal["required", "preferred"]
                if choice:
                    req = "preferred"
                elif _REQUIRED_IN_CLAUSE.search(clause) or (
                    # "Fluent French and business English is required": the sentence says it
                    _REQUIRED_IN_CLAUSE.search(sentence) and not _PREFERRED_INLINE.search(clause)
                ):
                    req = "required"
                elif preferred_section or _PREFERRED_INLINE.search(clause):
                    req = "preferred"
                else:
                    req = "required"
                cur = best.get(code)
                stricter = cur is None or (cur.requirement == "preferred" and req == "required")
                higher = (
                    cur is not None
                    and cur.requirement == req
                    and CEFR_ORDER.index(level) > CEFR_ORDER.index(cur.level)
                )
                if stricter or higher:
                    best[code] = LanguageRequirement(
                        language=code, level=level, requirement=req, evidence=_short(line)
                    )
    return [best[c] for c in sorted(best)]


# --- The posting's own language ---------------------------------------------------------------

_STOPWORDS: dict[str, frozenset[str]] = {
    "en": frozenset(
        "the and of to in for with you our we are will is on as be your this that".split()
    ),
    "de": frozenset(
        "und der die das mit für wir sie ist eine ein zu auf den von im bei dich du".split()
    ),
    "fr": frozenset(
        "et le la les des de du pour avec vous nous une un est en sur dans au tu".split()
    ),
    "nl": frozenset("en de het een van voor met je wij jij zijn op te bij ons in naar".split()),
    "es": frozenset("y el la los las de del para con tu nuestro una un es en por que se".split()),
    "pt": frozenset("e o a os as de do da para com você nosso uma um é em por que se".split()),
    "it": frozenset("e il la le gli di del per con tu nostro una un è in che si sono".split()),
    "pl": frozenset("i w na z do się jest dla że nie oraz jak od przez naszego".split()),
}
_WORD = re.compile(r"[^\W\d_]+", re.UNICODE)


# Scripts that name a language on their own; Han without kana is Chinese.
_SCRIPTS: list[tuple[str, re.Pattern[str]]] = [
    ("ja", re.compile(r"[\u3040-\u30ff]")),  # hiragana, katakana
    ("ko", re.compile(r"[\uac00-\ud7af]")),  # hangul
    ("th", re.compile(r"[\u0e00-\u0e7f]")),
    ("ru", re.compile(r"[\u0400-\u04ff]")),  # Cyrillic: Russian, the most common in postings
    ("zh", re.compile(r"[\u4e00-\u9fff]")),
]


def _script_language(text: str) -> str | None:
    """A posting mostly in a non-Latin script: at least 30% of its first 2,000 letters."""
    letters = [c for c in text[:4000] if c.isalpha()][:2000]
    if len(letters) < 40:
        return None
    sample = "".join(letters)
    for code, pattern in _SCRIPTS:
        if len(pattern.findall(sample)) >= 0.3 * len(letters):
            return code
    return None


def posting_language(text: str) -> str | None:
    """The language the posting is written in, if it is clear: a non-Latin script that most
    letters are in, else the language most of the first 400 words are stopwords of (at least
    15 hits and twice the runner-up). Mixed or short texts give None."""
    script = _script_language(text)
    if script:
        return script
    words = [w.casefold() for w in _WORD.findall(text)[:400]]
    counts = sorted(
        ((sum(w in stop for w in words), code) for code, stop in _STOPWORDS.items()), reverse=True
    )
    (top, code), (second, _) = counts[0], counts[1]
    return code if top >= 15 and top >= 2 * second else None


# --- Visa sponsorship and the right to work ----------------------------------------------------

_SPONSOR_RULED_OUT = re.compile(
    r"\b(?:no|not|cannot|can't|can ?not|unable to|do not|don't|does not|doesn't|will not|won't|"
    r"are not able to|is not able to) (?:currently )?(?:able to )?"
    r"(?:(?:provide|offer|support|sponsor|consider) )?(?:any )?"
    r"(?:(?:visa|work permit|employment|immigration) ){0,2}sponsor(?:ship)?\b|"
    r"\bwithout (?:the need for )?(?:current or future )?(?:visa |employer )?sponsorship\b|"
    r"\bsponsorship (?:is |will )?(?:not|n't) (?:be )?(?:available|provided|offered|possible)\b|"
    r"\bnot eligible for (?:visa |employer |immigration )?sponsorship\b|"
    r"\bmust (?:already )?(?:have|hold|possess) (?:the |a )?(?:full |valid |existing )?"
    r"(?:legal )?(?:right|authori[sz]ation|permission|permit) to work\b|"
    r"\bmust be (?:legally )?(?:authori[sz]ed|eligible|entitled) to work\b",
    re.IGNORECASE,
)
_SPONSOR_OFFERED = re.compile(
    r"\bvisa sponsorship (?:is )?(?:available|provided|offered|possible)\b|"
    r"\b(?:we|will|can|happy to) (?:offer|provide|support|sponsor)(?: full)?"
    r" (?:visa )?(?:sponsorship|your visa|visas|work permits?)\b|"
    r"\b(?:sponsor|sponsoring) (?:your |a |work )?(?:visa|work permit)s?\b|"
    r"\brelocation (?:package|support|assistance|bonus|allowance)\b|"
    r"\b(?:help|support|assist)(?: you)? with (?:your )?(?:relocation|visa)\b|"
    r"\brelocation (?:is |will be )?(?:provided|offered|covered|available|supported)\b",
    re.IGNORECASE,
)

Sponsorship = Literal["offered", "ruled_out"]


class SponsorshipStatement(BaseModel):
    stance: Sponsorship
    evidence: str


def sponsorship(lines: list[str]) -> SponsorshipStatement | None:
    """What the posting says about sponsoring a move; a refusal wins over an offer ("we do not
    sponsor visas, but help with relocation" cannot hire you if you need a visa)."""
    offered: str | None = None
    for line in map(_norm, lines):
        if _SPONSOR_RULED_OUT.search(line):
            return SponsorshipStatement(stance="ruled_out", evidence=_short(line))
        if offered is None and _SPONSOR_OFFERED.search(line):
            offered = line
    return SponsorshipStatement(stance="offered", evidence=_short(offered)) if offered else None


_NEGATED = re.compile(
    r"(?:\b(?:not|no(?! (?:cost|charge|fee)\b)|cannot|unable)\b|n't\b)"
    r"[^,;]{0,40}?\b(?:sponsor|visa)",
    re.IGNORECASE,
)
_ASKS = re.compile(r"\bwhether\b|\bask\b", re.IGNORECASE)
_VISA_OFFERED = re.compile(  # an employer's commitment, not "if you need us to sponsor a visa"
    r"\bvisa sponsorship (?:is |will be |can be )?(?:available|provided|offered|possible)\b|"
    r"\b(?:we|we will|we can|we'll|we are able to|we're able to|we are happy to|happy to)"
    r" (?:offer|provide|support|sponsor)(?: full)?"
    r" (?:your |a )?(?:work )?(?:[a-z0-9-]{2,8} )?(?:visa )?(?:sponsorship|visas?|work permits?)\b"
    r"(?! (?:guidance|advice|information|questions|process|support|assistance|applications?|"
    r"paperwork|help)\b)|"
    r"\bsponsors (?:work |[a-z0-9-]{2,8} )?(?:visas?|work permits?)\b",  # "Acme sponsors visas"
    re.IGNORECASE,
)


def sponsorship_offered(lines: list[str]) -> bool:
    """Whether the posting offers visa sponsorship (ADR 0008): an offer on a line that refuses
    nothing, and no explicit refusal ("we cannot sponsor") anywhere. A right-to-work line does
    not cancel the offer; relocation help alone is not one."""
    sentences = [s for line in lines for s in _sentences(_norm(line)) if not _is_question(s)]
    refused = any(_refuses_sponsorship(s) for s in sentences)  # questions refuse nothing
    return not refused and any(  # "We do not currently have visa sponsorship available": none
        _VISA_OFFERED.search(c)
        and not _NEGATED.search(c)  # per clause: "..., but we do not"
        and not _ASKS.search(c)  # "ask your recruiter whether visa sponsorship is available"
        for s in sentences
        for c in _CONTRAST.split(s)
    )


def _is_question(sentence: str) -> bool:
    """Ends with "?", also inside quotes: 'Application question: "Are you a U.S. citizen?"'."""
    return sentence.rstrip(" \"'”’)").endswith("?")


def _refuses_sponsorship(line: str) -> bool:
    """An explicit "no sponsorship", not only "must be authorized to work"."""
    return any(
        "sponsor" in (t := m.group(0).casefold()) and not t.startswith("without")
        for m in _SPONSOR_RULED_OUT.finditer(line)
    )


def _short(line: str, limit: int = 160) -> str:
    line = " ".join(line.split())
    return line if len(line) <= limit else line[: limit - 1] + "…"


# --- Work authorization, citizenship and clearance (matcher ADR 0008) -------------------------

# Country names for the captured phrase only: geo.mentioned would map "Washington" to the US.
_JURISDICTION_ALIASES: dict[str, str] = {
    "us": "US", "u.s.": "US", "u.s.a.": "US", "usa": "US", "united states": "US",
    "united states of america": "US", "the states": "US", "america": "US", "american": "US",
    "uk": "GB", "u.k.": "GB", "united kingdom": "GB", "great britain": "GB", "britain": "GB",
    "british": "GB", "canadian": "CA", "australian": "AU",
}  # fmt: skip
_EU_NAMES = ("the eu", "eu", "european union", "the european union")
_W = r"[\w.]{1,20}"  # one word of a country name; bounded so no pattern backtracks far

_AUTH_TO_WORK = re.compile(
    r"\b(?:must|need to|needs to|will need to|required to|you'll need to|you will need to)"
    r" (?:already )?(?:be (?:legally )?(?:authori[sz]ed|eligible|entitled)"
    r"|have (?:the |a )?(?:full |valid |legal )?(?:right|authori[sz]ation))"
    r" to work in (?=(?P<where>.{1,160}))|"
    r"\bwork authori[sz]ation (?:in|for) (?P<where2>.{1,80}?) (?:is )?required\b",
    re.IGNORECASE,
)
# A citizenship counts only as the object of the requirement, not anywhere near "must":
# "must be a U.S. citizen", "U.S. citizenship is required", "US citizens only".
_CITIZEN_REQ = re.compile(
    r"\b(?:must|required to|need to|needs to) (?:be|have|hold) (?:an? )?citizen(?:ship)? of"
    r" (?P<b>.{1,40})|"
    r"\b(?:must|required to|need to|needs to) (?:be|have|hold|possess) (?:an? )?"
    r"(?P<a>" + _W + r"(?: " + _W + r")?) citizen(?:ship)?\b|"
    r"\b(?P<c>" + _W + r"(?: " + _W + r")?) citizen(?:ship)? (?:is |are )?"
    r"(?:required|mandatory|non-negotiable)\b|"
    r"\b(?P<d>"
    + _W
    + r"(?: "
    + _W
    + r")?) citizens only\b(?! (?:need|have|must|are|can|may|should|will)\b)|"
    r"\b(?P<e>" + _W + r"(?: " + _W + r")?) citizenship and [^;]{0,80}?"
    r"(?:\((?:non-negotiable|required|mandatory)\)|\b(?:is|are) (?:required|mandatory)\b)",
    re.IGNORECASE,
)
_CITIZEN_ANY = re.compile(  # "U.S. citizenship" or "a citizen of Canada": "of" wins when present
    r"\b(?:(?P<who>" + _W + r"(?: " + _W + r")?) )?citizen(?:ship)?\b(?: of (?P<of>.{1,40}))?",
    re.IGNORECASE,
)
_CLR = r"\b(?:clearance|ts/sci)\b"
_SPAN = r"(?:[^.;]|(?<=\bU)\.|(?<=\bU\.S)\.)"  # any text in one clause, "U.S." included
_CLEARANCE = re.compile(  # the applicant's own clearance, not "engineers who hold one"
    r"\b(?:must|required to|need to|needs to|will need to)(?: already)?"
    r" (?:have|hold|possess|maintain|be (?:an? )?(?:current |active )?holder of)\b"
    + _SPAN
    + "{0,60}?"
    + _CLR
    + r"|"
    r"^\W*(?:required:\s*)?(?:an? )?(?:active|current)\b"
    + _SPAN
    + "{0,60}?"
    + _CLR
    + r"[^.;]{0,40}?\b(?:is |are )?(?:required|mandatory|non-negotiable)\b|"
    r"\b(?:candidates|applicants|you)(?: must)? (?:have|hold|possess) (?:an? )?(?:active|current)\b"
    r"" + _SPAN + "{0,60}?" + _CLR + r"|"
    r"^\W*(?:an? )?(?:active )?ts/sci(?: clearance)? (?:is )?"
    r"(?:required|mandatory|non-negotiable)\b",
    re.IGNORECASE,
)
_SOMEONE_ELSES = re.compile(  # or not a held security clearance at all
    r"\bwho (?:hold|have|possess)\b|\bexperience (?:working )?with\b|\bqualify\b|"
    r"\beligib|\bability\b|\bmedical\b|\bfinancial\b|\bcredit\b|\bcustoms\b|\bexperience\b|"
    r"\bapplications?\b|\bprocess|\bpreviously\b|\bheld\b|\bformer\b|\bcheck\b|\bpass\b|"
    r"\binvestigation\b|\bscreening\b|\bcompliance\b|\bpolic(?:y|ies)\b|\bprocedures?\b",
    re.IGNORECASE,
)
_SECURITY = re.compile(
    r"\bsecurity\b|\bsecret\b|\bts/sci\b|\bsc\b|\bdv\b|\b(?:active|current) clearance\b",
    re.IGNORECASE,
)
_CLEARANCE_ANY = re.compile(r"\b(?:active|current)\b[^.;]{0,40}?" + _CLR, re.IGNORECASE)
_MANDATORY = re.compile(
    r"\brequired\b|\bmust\b|\bnon-negotiable\b|\bmandatory\b|\bonly\b|\bessential\b",
    re.IGNORECASE,
)
_NOT_A_REQUIREMENT = re.compile(
    r"\bmay\b|\bmight\b|\btypically\b|\busually\b|\bgenerally\b|\bnormally\b|"
    r"\bcertain roles\b|\bsome roles\b|\bpreferred\b|\ba plus\b|\bbonus\b|"
    r"\bnice[\s-]to[\s-]have\b|\bideally\b|"
    r"\bnot (?:\w+ly )?(?:be )?(?:required|needed|necessary|mandatory|essential)\b|"
    r"\bunless\b|\bexcept\b|"
    r"\bonly if\b|\bif you (?:choose|decide|plan|want|wish|prefer)\b|"
    r"\b(?:do|does|will|would) not (?:need|have) to\b|\b(?:don't|doesn't|won't) (?:need|have) to\b|"
    r"\bno need to\b|\bno (?:security )?clearance\b|\bnot need\b|"
    r"\bno\b[^;,]{0,40}?\b(?:required|needed|necessary|mandatory)\b|"
    r"n't (?:be )?(?:required|needed|necessary|mandatory|essential)\b|n't (?:need|have) to\b|"
    # conditional on where you are: "If you are based in the US, you must be authorized..."
    r"^\W*if\b|\bif you(?:'re| are) (?:based|located|living|residing)\b|"
    r"\bfor (?:candidates|applicants|roles|those) (?:based|located|living|residing) in\b",
    re.IGNORECASE,
)
_LATER = re.compile(
    r"\b(?:by|as of|on) (?:the |your )?start date\b|\bbefore (?:you |your )?start|"
    r"\bby the time (?:you|they|the candidate) (?:start|begin|join)|"
    r"\bprior to (?:the |your )?start|\b(?:by|on|before) (?:the |your )?first day\b|"
    r"\bupon (?:hire|hiring|start|starting|joining|employment)\b|"
    r"\b(?:by|on|before) (?:the |your )?(?:employment |anticipated |expected )start date\b|"
    r"\bno later than (?:the |your )?(?:\w+ )?start",
    re.IGNORECASE,
)
_EEO_JOIN = re.compile(  # "..., and we are an equal opportunity employer" and the reverse
    r",?\s+and\s+(?=we(?:'re| are) an? equal\b)|(?<=\bemployer),\s*and\s+", re.IGNORECASE
)
_EEO = re.compile(
    r"\bregardless of\b|\bwithout regard to\b|\bon the basis of\b|\brace, colou?r\b|"
    r"\bmarital status\b|\bveteran status\b|\bequal (?:employment )?opportunit",
    re.IGNORECASE,
)
_CONTRAST = re.compile(r",? \b(?:but|although|though|while|whereas|however)\b", re.IGNORECASE)
_SENTENCE_END = re.compile(r"(?<=[.!?])\s+|(?<=[.!?][\"”’])\s+|;")
_ABBREV_END = re.compile(r"\b[A-Za-z]\.[A-Za-z]\.(?:[A-Za-z]\.)?$")
_STILL_ABBREV = re.compile(  # case-sensitive: "We offer" after "U.S." starts a new sentence
    r"[a-z(]|(?i:citizen|citizens|citizenship|government|person|persons|federal|department|"
    r"military|army|navy|air force|work|based|residents?|or|and|by|as of|before|upon|prior)\b"
)
_NEXT_REQUIREMENT = re.compile(r"(?:you )?(?:must|need|needs|be|have|hold)\b", re.IGNORECASE)
_QUESTION_START = re.compile(r"(?:will|do|does|are|is|can|could|would|have|has|did)\b", re.I)
_LIST_ENDS = re.compile(  # words that end a country list rather than continue it
    r"(?:without|with|by|before|after|as|for|in|on|at|to|from|including|where|which|that|who|"
    r"but|so|if|unless|provided|be|have|has|hold|must|need|needs|are|is|able|eligible|you|"
    r"[a-z]+ing|[a-z]+ed|ability|experience|willing|preferably)\b"
)
_AUTH_COUNTRY_FIRST = re.compile(  # "Canadian work authorization", in a choice with citizenship
    r"\b(?P<who>" + _W + r"(?: " + _W + r")?) (?:work authori[sz]ation|work permit)\b",
    re.IGNORECASE,
)
_TOPIC = re.compile(  # "experience advising applicants on U.S. citizenship is required"
    r"\bexperience\b|\badvis|\bknowledge\b|\bfamiliar|\bexpertise\b|\bregarding\b|\babout\b",
    re.IGNORECASE,
)
_DANGLING_OR = re.compile(
    r"\bor (?:you )?(?:must |need to |needs to )?(?:be|have|hold|possess)\b", re.IGNORECASE
)
_OR_LIST = re.compile(r"\s*(?:,\s*)?(?:and/or|or)\b", re.IGNORECASE)
_AND_LIST = re.compile(r"\s*(?:,\s*)?and\b(?!/)", re.IGNORECASE)
_COMMA_LIST = re.compile(r"\s*,\s*(?!and\b|or\b)", re.IGNORECASE)

WorkAuthKind = Literal["authorization", "citizenship", "clearance"]


class WorkAuthRequirement(BaseModel):
    kind: WorkAuthKind
    countries: list[str]  # ISO codes, sorted, any one satisfies; empty: a clearance, no country
    evidence: str


def _jurisdiction_names() -> dict[str, frozenset[str]]:
    from matcher.score import geo  # here, not at the top: matcher.score imports this module

    out = {name.casefold(): frozenset({code}) for code, (name, _) in geo.COUNTRIES.items()}
    out |= {alias: frozenset({code}) for alias, code in _JURISDICTION_ALIASES.items()}
    out |= {name: geo.region_countries("EU") for name in _EU_NAMES}
    return out


_JURISDICTION_RE: re.Pattern[str] | None = None


def _country_at(phrase: str, pos: int) -> tuple[frozenset[str], int] | None:
    """The country name at pos (after an optional "the" / "either") and where it ends."""
    global _JURISDICTION_RE
    names = _jurisdiction_names()
    if _JURISDICTION_RE is None:
        alts = "|".join(re.escape(n) for n in sorted(names, key=len, reverse=True))
        _JURISDICTION_RE = re.compile(
            r"(?:either )?(?:the )?(" + alts + r")(?![\w])", re.IGNORECASE
        )
    m = _JURISDICTION_RE.match(phrase, pos)
    codes = names.get(m.group(1).casefold()) if m else None  # Unicode case variants: unresolved
    return (codes, m.end()) if m and codes else None


def jurisdictions(phrase: str) -> list[list[str]] | None:
    """The countries a phrase starts with, as groups of which each must be met and any country
    within a group satisfies it: "the US or Canada" -> [[CA, US]], "the US and Canada" ->
    [[US], [CA]]. Reading stops at the first word that is not a country. None if there is no
    country, a list goes on to a name that does not resolve ("the US, Kenya, or Thailand"),
    or "and" and "or" are mixed: an unclear list never becomes a requirement."""
    found: list[frozenset[str]] = []
    joins: set[str] = set()
    pos = 0
    hit = _country_at(phrase, 0)
    while hit:
        codes, pos = hit
        found.append(codes)
        for name, sep in (("or", _OR_LIST), ("and", _AND_LIST), ("comma", _COMMA_LIST)):
            m = sep.match(phrase, pos)
            if m:
                nxt = _country_at(
                    phrase, m.end() + (1 if phrase[m.end() : m.end() + 1] == " " else 0)
                )
                if nxt:
                    joins.add(name)
                    hit = nxt
                    break
                rest = phrase[m.end() :].lstrip()
                if name == "or" and _NEXT_REQUIREMENT.match(rest):
                    hit = None  # "the US or must be authorized to work in Canada": read on later
                    break
                if name == "or" or not _LIST_ENDS.match(rest.removeprefix("the ")):
                    return None  # "the US, kenya, or Thailand", "the US and Kenya": unresolved
                hit = None  # "the United States, without sponsorship", "the UK, and be based"
                hit = None
                break
        else:
            hit = None
    if phrase[pos:].lstrip()[:1] in ("/", "&", "("):
        return None  # "the US/Thailand": a choice or a pair this parser does not read
    if not found or {"or", "and"} <= joins:
        return None
    if "and" in joins:
        return [sorted(c) for c in found]
    return [sorted(frozenset().union(*found))]


def _last_words(who: str) -> list[list[str]] | None:
    """ "must be a U.S." -> [[US]]: the one or two words right before "citizen"."""
    words = who.split()
    for n in (2, 1):
        groups = jurisdictions(" ".join(words[-n:])) if len(words) >= n else None
        if groups:
            return groups
    return None


def _sentences(line: str) -> list[str]:
    """Sentences of a line, without splitting after "U.S." when the sentence goes on
    ("U.S. citizenship", "the U.S. government"), but splitting "...the U.S. We offer"."""
    out: list[str] = []
    for part in _SENTENCE_END.split(line):
        question = part.rstrip().endswith("?") and not _QUESTION_START.match(part)
        still = _STILL_ABBREV.match(part) or question
        if out and _ABBREV_END.search(out[-1]) and still:
            out[-1] += " " + part
        else:
            out.append(part)
    return [s.strip() for s in out if s.strip()]


def work_authorization(lines: list[str]) -> list[WorkAuthRequirement]:
    """Requirements to already hold the right to work in a country, a citizenship, or an
    active clearance (ADR 0008), judged per clause. Precision first: questions, negations,
    hedges ("may", "typically", "preferred"), "obtain", "by the start date",
    equal-opportunity sentences and country lists that do not fully resolve never count."""
    found: dict[tuple[str, tuple[str, ...]], WorkAuthRequirement] = {}

    def add(kind: WorkAuthKind, countries: list[str], sentence: str) -> None:
        key = (kind, tuple(countries))
        if key not in found:
            found[key] = WorkAuthRequirement(
                kind=kind, countries=countries, evidence=_short(sentence)
            )

    for line in map(_norm, lines):
        for sentence in _sentences(line):
            if _is_question(sentence):
                continue
            for clause in (c for part in _CONTRAST.split(sentence) for c in _EEO_JOIN.split(part)):
                if not clause.strip() or _EEO.search(clause) or _NOT_A_REQUIREMENT.search(clause):
                    continue
                _clause_requirements(clause.strip(), add)
    return sorted(found.values(), key=lambda r: (r.kind, r.countries))


def _clause_requirements(clause: str, add: Callable[..., None]) -> None:
    has_or = re.search(r"\bor\b", clause, re.IGNORECASE) is not None
    citizenship: list[list[str]] = []
    if not has_or and not _TOPIC.search(clause):
        for m in _CITIZEN_REQ.finditer(clause):
            b = m.group("b")
            groups = (
                jurisdictions(b)
                if b
                else _last_words(m.group("a") or m.group("c") or m.group("d") or m.group("e") or "")
            )
            if groups:
                citizenship = groups
                for g in groups:
                    add("citizenship", g, clause)
                break
        clearance = _CLEARANCE.search(clause) or (citizenship and _CLEARANCE_ANY.search(clause))
        if (
            clearance
            and _MANDATORY.search(clause)
            and not re.search(r"\bobtain\b", clause, re.IGNORECASE)
            and not _SOMEONE_ELSES.search(clause)
            and _SECURITY.search(clause)
        ):
            add("clearance", sorted({c for g in citizenship for c in g}), clause)
    if _LATER.search(clause):
        return
    auth_or: set[str] = set()
    for m in _AUTH_TO_WORK.finditer(clause):
        groups = jurisdictions(m.group("where") or m.group("where2") or "")
        if not groups:
            if has_or:
                return  # "the US or must be authorized to work in Kenya": unclear choice
            continue
        where = m.group("where") or ""
        dangling = _DANGLING_OR.search(where)
        if (
            has_or
            and dangling
            and len(list(_AUTH_TO_WORK.finditer(clause))) < 2
            and not _CITIZEN_ANY.search(where[dangling.end() :])
        ):
            return  # "the US or hold a valid Canadian work permit": the other branch is unread
        if has_or:  # alternatives in one clause: any one of them will do
            auth_or |= {c for g in groups for c in g}
            continue
        for g in groups:
            add("authorization", g, clause)
    if has_or and not auth_or and _MANDATORY.search(clause):
        for am in _AUTH_COUNTRY_FIRST.finditer(clause):
            groups = _last_words(am.group("who"))
            if not groups:
                return  # an alternative that does not resolve
            auth_or |= {c for g in groups for c in g}
    if auth_or:  # "U.S. citizenship or work authorization in Canada": US or CA
        for cm in _CITIZEN_ANY.finditer(clause):
            of = cm.group("of")
            groups = jurisdictions(of) if of else _last_words(cm.group("who") or "")
            if not groups:
                return  # "...or be a citizen of Kenya": an alternative that does not resolve
            auth_or |= {c for g in groups for c in g}
        add("authorization", sorted(auth_or), clause)

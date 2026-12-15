"""Eligibility (matcher ADR 0006): languages, relocation, remote regions, visa sponsorship."""

import json
import time
from pathlib import Path
from typing import Any

import pytest
import yaml

from matcher.extract.eligibility import (
    languages_required,
    posting_language,
    sponsorship,
    sponsorship_offered,
    work_authorization,
)
from matcher.schemas import Job, Profile
from matcher.score import MatchResult, score
from matcher.score.config import load as load_config
from matcher.taxonomy import load

ROOT = Path(__file__).parent.parent


def langs(line: str, preferred_section: bool = False) -> set[tuple[str, str, str]]:
    return {
        (r.language, r.level, r.requirement)
        for r in languages_required([(line, preferred_section)])
    }


# --- Extraction: cases taken from real postings (eval/jobs.jsonl) -------------------------------


@pytest.mark.parametrize(
    ("line", "want"),
    [
        ("Fluent in German required", {("de", "C1", "required")}),
        (
            "Fluent French and business English is required",
            {("fr", "C1", "required"), ("en", "B2", "required")},
        ),
        ("English proficiency: C1-level English required", {("en", "C1", "required")}),
        ("English level - B2", {("en", "B2", "required")}),
        (
            "Native-level Thai fluency with professional working proficiency in English.",
            {("th", "C2", "required"), ("en", "B2", "required")},
        ),
        # the "a plus" is about other languages, not English
        (
            "Fluent in English, with proficiency in one or more additional European"
            " languages a plus",
            {("en", "C1", "required")},
        ),
        # a choice of languages is no single requirement
        (
            "Fluency in English essential; proficiency in Bahasa Indonesia, Bahasa Melayu, Thai, "
            "Vietnamese, or other ASEAN languages",
            {("en", "C1", "required"), ("id", "C1", "preferred")},
        ),
        ("German is a plus", set()),  # no level and no requirement word: not a requirement
        ("Spanish speaking would be a plus", {("es", "B2", "preferred")}),
        # nationalities, markets and places are not language requirements
        ("You will work with German customers and our French Polynesia office", set()),
        ("Experience selling into the Japanese market", set()),
    ],
)
def test_language_requirements(line: str, want: set[tuple[str, str, str]]) -> None:
    assert langs(line) == want


def test_required_in_the_clause_beats_a_preferred_heading() -> None:
    assert langs("Fluency in English is required to coordinate with partners", True) == {
        ("en", "C1", "required")
    }
    assert langs("Fluent Dutch", True) == {("nl", "C1", "preferred")}


def test_posting_language() -> None:
    en = "We are looking for a data engineer to join our team and you will build the pipelines " * 4
    de = "Wir suchen einen Data Engineer für unser Team und du bist mit der Plattform vertraut " * 4
    assert posting_language(en) == "en"
    assert posting_language(de) == "de"
    assert posting_language("Python SQL Spark Kafka") is None  # too short to tell
    assert (
        posting_language(
            "シニアコンサルティングエンジニアとして、お客様のデータ基盤を設計します。" * 3
        )
        == "ja"
    )
    assert (
        posting_language("데이터 엔지니어로서 데이터 파이프라인을 설계하고 운영합니다. " * 3)
        == "ko"
    )
    assert (
        posting_language("我们正在寻找一名数据工程师负责设计和维护数据平台与数据管道。" * 3) == "zh"
    )
    assert (
        posting_language("Мы ищем инженера данных для разработки и поддержки платформы. " * 3)
        == "ru"
    )


@pytest.mark.parametrize(
    ("lines", "want"),
    [
        (
            ["Bright Vision is unable to sponsor new H-1B visa petitions for this position."],
            "ruled_out",
        ),
        (["Applicants must be authorized to work in the United States."], "ruled_out"),
        (["We do not offer visa sponsorship."], "ruled_out"),
        (
            ["Relocation support to one of our hubs, Cyprus or Spain, for you and your family"],
            "offered",
        ),
        (["Visa sponsorship is available for this role."], "offered"),
        # a refusal wins over an offer
        (["We provide a relocation package.", "We cannot sponsor work visas."], "ruled_out"),
        (["Great team, flexible hours."], None),
    ],
)
def test_sponsorship(lines: list[str], want: str | None) -> None:
    found = sponsorship(lines)
    assert (found.stance if found else None) == want


# --- Scoring --------------------------------------------------------------------------------------

TAX, CFG = load(ROOT / "data/skills.yaml"), load_config(ROOT / "defaults/scoring.yaml")


def profile(**changes: Any) -> Profile:
    """The fictional v2 example, as the ADR's candidate: in Thailand, remote worldwide/APAC/TH,
    relocation anywhere with sponsorship needed, English C1 and Russian native."""
    data: dict[str, Any] = yaml.safe_load(
        (ROOT / "tests/fixtures/profile_example_v2.yaml").read_text()
    )
    data["languages"] = [{"language": "en", "level": "C1"}, {"language": "ru", "level": "native"}]
    data["preferences"] = {
        "remote_only": False,
        "locations": ["Thailand"],
        "remote_regions": ["worldwide", "apac", "TH"],
        "relocation": {"willing": True, "regions": ["worldwide"], "needs_visa_sponsorship": True},
        "hard_constraints": ["locations", "languages", "work_authorization"],
        **changes,
    }
    return Profile.model_validate(data)


def run(p: Profile, **job: Any) -> MatchResult:
    job.setdefault("title", "Senior Data Engineer")
    return score(p, Job(**job), TAX, CFG)


def gates(r: MatchResult) -> dict[str, str]:
    return {g.constraint: g.result for g in r.gates}


def test_remote_open_to_your_regions_is_reachable() -> None:
    r = run(
        profile(),
        remote_policy="remote",
        location_text="Remote - APAC",
        description_text="You will build pipelines and our team is distributed",
    )
    assert gates(r)["locations"] == "pass" and gates(r)["work_authorization"] == "pass"


def test_remote_limited_elsewhere_counts_as_relocation() -> None:
    r = run(
        profile(),
        remote_policy="remote",
        countries=["US"],
        description_text="Applicants must be authorized to work in the United States.",
    )
    assert gates(r)["locations"] == "pass"  # reachable by moving
    assert gates(r)["work_authorization"] == "fail"  # but they won't sponsor
    assert r.band == "excluded"


def test_remote_limited_to_one_country_in_your_region_needs_a_move() -> None:
    # "Remote, Japan" is not open to APAC as a whole: it needs you in Japan.
    jp = run(profile(), remote_policy="remote", countries=["JP"], description_text="Join us.")
    loc = next(d for d in jp.dimensions if d.name == "location")
    assert any("relocation" in e for e in loc.evidence)
    apac = run(
        profile(),
        remote_policy="remote",
        location_text="Remote - APAC",
        description_text="Join us.",
    )
    loc = next(d for d in apac.dimensions if d.name == "location")
    assert not any("relocation" in e for e in loc.evidence)  # APAC includes Thailand: no move
    assert apac.score > jp.score  # the move costs the relocation penalty


def test_posting_in_japanese_is_a_language_you_dont_list() -> None:
    text = "シニアコンサルティングエンジニアとして、お客様のデータ基盤を設計します。" * 5
    r = run(profile(), remote_policy="remote", location_text="Remote - APAC", description_text=text)
    loc = next(d for d in r.dimensions if d.name == "location")
    assert any("posting is in Japanese" in e for e in loc.evidence)


def test_onsite_abroad_with_sponsorship_offered() -> None:
    r = run(
        profile(),
        remote_policy="onsite",
        countries=["DE"],
        description_text="Visa sponsorship is available for this role.",
    )
    loc = next(d for d in r.dimensions if d.name == "location")
    assert gates(r) == {"languages": "unknown", "locations": "pass", "work_authorization": "pass"}
    assert any("relocation, sponsorship or help offered" in e for e in loc.evidence)


def test_onsite_abroad_silent_on_sponsorship_stays_eligible() -> None:
    r = run(profile(), remote_policy="onsite", countries=["SG"], description_text="Join our team.")
    assert gates(r)["work_authorization"] == "unknown" and r.band != "excluded"


def test_no_relocation_means_onsite_abroad_is_out() -> None:
    p = profile(relocation={"willing": False})
    r = run(p, remote_policy="onsite", countries=["DE"], description_text="Join our team.")
    assert gates(r)["locations"] == "fail" and r.band == "excluded"


def test_language_you_lack_fails_and_one_you_speak_passes() -> None:
    p = profile()
    de = run(p, remote_policy="remote", description_text="Requirements:\nFluent in German required")
    assert gates(de)["languages"] == "fail" and de.band == "excluded"
    ru = run(p, remote_policy="remote", description_text="Requirements:\nNative Russian required")
    assert gates(ru)["languages"] == "pass"
    native_en = run(p, remote_policy="remote", description_text="Requirements:\nNative English")
    assert gates(native_en)["languages"] == "fail"  # native is C2; you have C1


def test_posting_in_a_language_you_dont_list_is_a_hint_not_a_gate() -> None:
    text = (
        "Wir suchen einen Data Engineer für unser Team und du bist mit der Plattform vertraut " * 4
    )
    r = run(profile(), remote_policy="remote", description_text=text)
    assert gates(r)["languages"] == "pass"  # 0.5 never fails a gate
    loc = next(d for d in r.dimensions if d.name == "location")
    assert any("posting is in German" in e for e in loc.evidence)


def test_v1_profiles_take_the_old_path() -> None:
    data = yaml.safe_load((ROOT / "tests/fixtures/profile_example.yaml").read_text())
    data["preferences"] = {
        "remote_only": True,
        "locations": ["Thailand"],
        "hard_constraints": ["remote_only", "locations"],
    }
    r = run(
        Profile.model_validate(data),
        remote_policy="onsite",
        countries=["DE"],
        description_text="Visa sponsorship is available.",
    )
    assert gates(r) == {"locations": "fail", "remote_only": "fail"}


@pytest.mark.parametrize(
    "line",
    [
        "English" + " " * 50_000 + "x",
        "English " + "language " * 5_000 + "zz",
        "no" + " " * 50_000 + "x",
        "fluent " * 10_000,
        "\t \n".join(["German"] * 5_000),
    ],
)
def test_hostile_lines_stay_fast(line: str) -> None:
    """Job text is untrusted: long whitespace runs must not trigger regex backtracking."""
    start = time.perf_counter()
    languages_required([(line, False)])
    sponsorship([line])
    work_authorization([line])
    assert time.perf_counter() - start < 1.0


@pytest.mark.parametrize(
    "line",
    [
        "must " + "a" * 50_000 + " citizen",
        "must be " + "u.s. " * 5_000,
        "active " * 10_000 + "clearance",
    ],
)
def test_hostile_work_authorization_lines_stay_fast(line: str) -> None:
    start = time.perf_counter()
    work_authorization([line])
    assert time.perf_counter() - start < 1.0


# --- Work authorization, citizenship, clearance (ADR 0008) --------------------------------------

FIXTURES = ROOT / "tests/fixtures/work_auth"


def reqs(lines: list[str]) -> set[tuple[str, tuple[str, ...]]]:
    return {(r.kind, tuple(r.countries)) for r in work_authorization(lines)}


def posting(job_id: int) -> dict[str, Any]:
    data: dict[str, Any] = json.loads((FIXTURES / f"{job_id}.json").read_text())
    return data


@pytest.mark.parametrize(
    ("job_id", "want"),
    [
        (5207, {("citizenship", ("US",))}),
        (4666, {("citizenship", ("US",)), ("clearance", ("US",))}),
        (5685, {("authorization", ("US",))}),  # "certain roles may also require" is a hedge
        (4280, {("authorization", ("US",))}),
        (3611, {("authorization", ("GB",))}),
        (4127, set()),  # equal-opportunity text lists "citizenship"
        (4323, set()),
    ],
)
def test_recorded_postings(job_id: int, want: set[tuple[str, tuple[str, ...]]]) -> None:
    assert reqs(posting(job_id)["description_text"].splitlines()) == want


@pytest.mark.parametrize(
    ("line", "want"),
    [
        (
            "Must be authorized to work in the United States or Canada.",
            {("authorization", ("CA", "US"))},
        ),
        (
            "You must have the right to work in the UK, and be based in London.",
            {("authorization", ("GB",))},
        ),
        ("Work authorization in Germany is required.", {("authorization", ("DE",))}),
        ("US citizens only.", {("citizenship", ("US",))}),
        ("Must be a citizen of the United States.", {("citizenship", ("US",))}),
        (
            "Candidates must be authorized to work in the U.S. We offer great perks.",
            {("authorization", ("US",))},
        ),
        ("Are you authorized to work in the US?", set()),  # a screening question
        ("Security clearance not required.", set()),
        ("Ability to obtain a security clearance is required.", set()),
        ("An active clearance is preferred.", set()),
        ("You must be authorized to work in the US by your start date.", set()),
        ("Must be eligible to work in the US or any EU country.", set()),  # unresolved alternative
        ("Must be a U.S. citizen or permanent resident.", set()),
        ("Typically, applicants must have UK citizenship.", set()),  # a hedge (#4777)
        # Codex review of the first draft:
        ("You must be comfortable working with U.S. citizens.", set()),
        (
            "You must have U.S. citizenship, but an active clearance is preferred.",
            {("citizenship", ("US",))},
        ),
        ("Candidates must be able to obtain a TS/SCI clearance.", set()),
        ("Candidates do not need to be authorized to work in the US.", set()),
        ("An active security clearance is not mandatory.", set()),
        (
            "U.S. citizenship or work authorization in Canada is required.",
            {("authorization", ("CA", "US"))},
        ),
        ("Must be authorized to work in the US, Kenya, or Thailand.", set()),
        (
            "Must be authorized to work in the US and Canada.",
            {("authorization", ("CA",)), ("authorization", ("US",))},
        ),
        (
            "Must be authorized to work in the US and/or Thailand.",
            {("authorization", ("TH", "US"))},
        ),
        (
            "Must be authorized to work in the U.S. We are an equal opportunity employer.",
            {("authorization", ("US",))},
        ),
        ("Must be a citizen of the U.S.", {("citizenship", ("US",))}),
        ("U.S. Citizenship is required.", {("citizenship", ("US",))}),
        # Codex re-review:
        ("No U.S. citizenship required.", set()),
        ("No active security clearance is required.", set()),
        (
            "Experience working with engineers who hold an active security clearance is required.",
            set(),
        ),
        ("Must be authorized to work in the US, the UAE, or Thailand.", set()),
        ("Must be authorized to work in the U.S. OR Thailand.", {("authorization", ("TH", "US"))}),
        (
            "You must be authorized to work in the US and must be authorized to work in Canada.",
            {("authorization", ("CA",)), ("authorization", ("US",))},
        ),
        (
            "We are an equal opportunity employer, but U.S. citizenship is required.",
            {("citizenship", ("US",))},
        ),
        (
            "U.S. citizenship and ability to obtain a security clearance are required.",
            {("citizenship", ("US",))},
        ),
        ("TS/SCI required.", {("clearance", ())}),
        # Codex fourth review:
        ("Must have experience working with staff who hold an active security clearance.", set()),
        (
            "You must be authorized to work in the US or be a citizen of Canada.",
            {("authorization", ("CA", "US"))},
        ),
        (
            "Must be authorized to work in the United States, without sponsorship.",
            {("authorization", ("US",))},
        ),
        ("Must be authorized to work in the US and Kenya.", set()),
        # Codex fifth review:
        ("Must be authorized to work in the US or must be authorized to work in Kenya.", set()),
        ("Must have the ability to qualify for a security clearance.", set()),
        ("Must have medical clearance to travel.", set()),
        # Codex sixth review:
        ("Must be authorized to work in the US or be a citizen of Kenya.", set()),
        # Codex seventh review:
        ("An active security clearance isn't required.", set()),
        # Codex eighth review:
        (
            "Applicants must have a clean criminal record and pass a security clearance check.",
            set(),
        ),
        ('"Do you understand that U.S. citizenship is required?" Please select one option.', set()),
        ("Must be authorized to work in the US/Thailand.", set()),
        ("Must be authorized to work in the US by your first day.", set()),
        # Codex ninth review:
        ("Work authorization in the US is not currently required.", set()),
        # Codex tenth review:
        ("Experience advising applicants on U.S. citizenship is required.", set()),
        ("Must maintain compliance with customer security clearance policies.", set()),
        ("Work authorization in the United States is not strictly required.", set()),
        ("Must be authorized to work in the United States no later than your start date.", set()),
        (
            "Must be authorized to work in the US unless you are authorized to work in Canada.",
            set(),
        ),
        ("Must be authorized to work in the US / Canada.", set()),
        ("Must be authorized to work in the US (or Canada).", set()),
        ("Work authorization in the US is required only if you choose to work from the US.", set()),
        ("Must be authorized to work in the US upon hire.", set()),
        ("Must be authorized to work in the US by your employment start date.", set()),
        ("An active clearance is required.", {("clearance", ())}),
        ("An active U.S. security clearance is required.", {("clearance", ())}),
        ("U.S. citizen required.", {("citizenship", ("US",))}),
        (
            "U.S. citizenship is required, and we are an equal opportunity employer.",
            {("citizenship", ("US",))},
        ),
        (
            "U.S. citizenship or Canadian work authorization is required.",
            {("authorization", ("CA", "US"))},
        ),
        ("Must be authorized to work in the US or hold a valid Canadian work permit.", set()),
        ("Must have previously held an active security clearance.", set()),
        ("Must be authorized to work in the US prior to the start date.", set()),
        ("If you are based in the US, you must be authorized to work in the US.", set()),
        ("Must have experience processing security clearance applications.", set()),
        ("Must be authorized to work in the US by the time you start.", set()),
        ('Application question: "Do you understand that U.S. citizenship is required?"', set()),
        ("Must be authorized to work in the u.s. by the start date.", set()),
        (
            "Must be authorized to work in the U.S. Will you need visa sponsorship later?",
            {("authorization", ("US",))},
        ),
        # Codex third review:
        ("Must be authorized to work in the US, kenya, or Thailand.", set()),
        (
            "Must be authorized to work in the US or must be authorized to work in Canada.",
            {("authorization", ("CA", "US"))},
        ),
        ("U.S. citizens only need to provide a passport; others a work permit.", set()),
        ("Do applicants need to be authorized to work in the U.S. PRIOR to applying?", set()),
        ("Applicants must be authorized to work in the U.S. as of the start date.", set()),
        (
            "Must be authorized to work in either the US or Canada.",
            {("authorization", ("CA", "US"))},
        ),
        ("Active TS/SCI with CI Poly clearance is required for this role.", {("clearance", ())}),
        (
            "Active Clearance: Must hold an active Top Secret security clearance upon hire.",
            {("clearance", ())},
        ),
        (
            "U.S. citizenship and eligibility for a U.S. government secret clearance are required.",
            {("citizenship", ("US",))},  # Databricks public sector (#590)
        ),
        ("You must be a current holder of Security clearance.", {("clearance", ())}),
        ("Must be authorized to work in Washington.", set()),  # a state, not a country
        ("Must be authorized to work.", set()),  # no country: sponsorship rules apply
        (
            "We hire regardless of citizenship. You must be authorized to work in Canada.",
            {("authorization", ("CA",))},  # a real requirement next to EEO text
        ),
    ],
)
def test_work_authorization_phrases(line: str, want: set[tuple[str, tuple[str, ...]]]) -> None:
    assert reqs([line]) == want


def remote(job_id: int) -> dict[str, Any]:
    p = posting(job_id)
    return {"title": p["title"], "remote_policy": "remote", "location_text": p["location_text"],
            "description_text": p["description_text"]}  # fmt: skip


@pytest.mark.parametrize("job_id", [5207, 4666, 5685, 4280])
def test_remote_jobs_with_a_us_requirement_are_excluded(job_id: int) -> None:
    r = run(profile(), **remote(job_id))
    assert gates(r)["work_authorization"] == "fail" and r.band == "excluded"


def test_eeo_text_alone_keeps_a_remote_job() -> None:
    r = run(profile(), **remote(4323))
    assert gates(r)["work_authorization"] == "pass"


def test_citizenship_fails_even_without_a_visa_need() -> None:
    p = profile(
        relocation={"willing": True, "regions": ["worldwide"], "needs_visa_sponsorship": False}
    )
    r = run(p, remote_policy="remote", description_text="U.S. citizenship is required.")
    assert gates(r)["work_authorization"] == "fail"
    reason = next(g.reason for g in r.gates if g.constraint == "work_authorization")
    assert "requires United States citizenship" in reason


def test_sponsorship_offered() -> None:
    assert sponsorship_offered(["Must be authorized to work in the US.", "We sponsor visas."])
    assert not sponsorship_offered(["We cannot sponsor work visas."])
    assert not sponsorship_offered(["We offer a relocation package.", "No visa sponsorship."])
    assert not sponsorship_offered(["We offer a relocation package."])  # help, not a visa
    assert sponsorship_offered(["Visa sponsorship will be provided."])
    assert not sponsorship_offered(["Do you need us to sponsor your visa?"])  # a question
    assert not sponsorship_offered(["If you need us to sponsor a visa, please do not apply."])
    assert sponsorship_offered(["We will sponsor your work visa."])
    assert sponsorship_offered(["Visa sponsorship is available. Can you work without sponsorship?"])
    assert sponsorship_offered(
        ["Visa sponsorship is available.", "Candidates who can work without sponsorship may apply."]
    )
    assert not sponsorship_offered(["If you can provide a work permit, attach it."])
    assert not sponsorship_offered(["We do not currently have visa sponsorship available."])
    assert not sponsorship_offered(["Is visa sponsorship available in the U.S. for this role?"])
    assert sponsorship_offered(["We sponsor H-1B visas."])
    assert sponsorship_offered(["We sponsor visas, but we do not cover moving expenses."])
    assert not sponsorship_offered(["We provide visa guidance."])
    assert sponsorship_offered(["Acme sponsors H-1B visas for this role."])
    assert sponsorship_offered(["We sponsor visas at no cost to the candidate."])
    assert not sponsorship_offered(["We provide visa application assistance."])
    assert not sponsorship_offered(["Ask your recruiter whether visa sponsorship is available."])
    assert sponsorship_offered(
        ["Visa sponsorship is provided at no cost to candidates who need a visa."]
    )
    assert not sponsorship_offered(
        [
            "Our internship program offers visa sponsorship.",
            "This role is not eligible for visa sponsorship.",
        ]
    )
    assert not sponsorship_offered(
        [
            "Our graduate program offers visa sponsorship.",
            "This position does not offer employment visa sponsorship.",
        ]
    )
    assert not sponsorship_offered(["We don't currently have visa sponsorship available."])


def test_a_location_spelled_us_with_dots_meets_a_us_requirement() -> None:
    r = run(profile(locations=["U.S."]), remote_policy="remote",
            description_text="Must be authorized to work in the US.")  # fmt: skip
    assert gates(r)["work_authorization"] == "unknown"


@pytest.mark.parametrize(
    ("changes", "text"),
    [
        ({}, "Must be authorized to work in the US. Visa sponsorship is available."),
        ({"locations": ["United States"]}, "Must be authorized to work in the US."),
        (
            {
                "relocation": {
                    "willing": True,
                    "regions": ["worldwide"],
                    "needs_visa_sponsorship": False,
                }
            },
            "Must be authorized to work in the US.",
        ),
    ],
)
def test_country_requirement_you_may_meet_stays_unknown(changes: dict[str, Any], text: str) -> None:
    r = run(profile(**changes), remote_policy="remote", description_text=text)
    assert gates(r)["work_authorization"] == "unknown" and r.band != "excluded"

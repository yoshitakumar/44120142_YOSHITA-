"""Executes the AI-47 test cases against the REAL application logic in app.py.

The Groq client is replaced by a deterministic MockGroq (no network, no API key), so these tests verify
the application pipeline: deadline filtering, validation, error handling and ID checking.
They do NOT measure the quality of the live LLM -- see tests/compare_prompts.py for that.

Run:  python tests/run_tests.py
"""
import io
import json
import re
import sys
import types
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

# ---- stub streamlit / groq only if they are not installed (lets the logic run anywhere)
try:
    import streamlit  # noqa: F401
except ImportError:
    st = types.ModuleType("streamlit"); st.secrets = {}
    comps = types.ModuleType("streamlit.components"); v1 = types.ModuleType("streamlit.components.v1")
    comps.v1 = v1; st.components = comps
    sys.modules.update({"streamlit": st, "streamlit.components": comps, "streamlit.components.v1": v1})
try:
    import groq  # noqa: F401
except ImportError:
    g = types.ModuleType("groq")
    class APIStatusError(Exception):
        status_code = 500
    class AuthenticationError(APIStatusError):
        status_code = 401
    class RateLimitError(APIStatusError):
        status_code = 429
    class APIConnectionError(Exception): pass
    class Groq:
        def __init__(self, *a, **k): pass
    g.APIStatusError, g.AuthenticationError, g.RateLimitError = APIStatusError, AuthenticationError, RateLimitError
    g.APIConnectionError, g.Groq = APIConnectionError, Groq
    sys.modules["groq"] = g

import pandas as pd  # noqa: E402
import app  # noqa: E402
from groq import AuthenticationError, APIConnectionError  # noqa: E402

TODAY = date(2026, 12, 7)  # the dataset's reference date (generated with --today 2026-12-07)
CSV_BYTES = (ROOT / "data" / "internships.csv").read_bytes()
KNOWN = ["python", "sql", "pandas", "excel", "power bi", "machine learning", "java", "html", "css", "javascript",
         "react", "aws", "docker", "linux", "networking", "tensorflow", "statistics"]


# ---------------------------------------------------------------- mock Groq
class _Msg:
    def __init__(self, c): self.content = c
class _Choice:
    def __init__(self, c): self.message = _Msg(c)
class _Resp:
    def __init__(self, c): self.choices = [_Choice(c)]


class MockGroq:
    """Deterministic stand-in. Behaviour per task is overridable for failure-mode tests."""
    def __init__(self, extra_ids=None, bad_json_times=0, raise_exc=None, note=None):
        self.calls = {"PROFILE_EXTRACTION": 0, "INTERNSHIP_MATCHING": 0, "COVER_NOTE": 0}
        self.extra_ids, self.bad_json_times, self.raise_exc, self.note = extra_ids or [], bad_json_times, raise_exc, note
        self.last_match_payload = None
        self.chat = types.SimpleNamespace(completions=types.SimpleNamespace(create=self._create))

    def _create(self, **kw):
        if self.raise_exc:
            raise self.raise_exc
        prompt = kw["messages"][-1]["content"]
        task = re.search(r"# TASK: (\w+)", prompt).group(1)
        self.calls[task] += 1
        if task == "PROFILE_EXTRACTION":
            text = prompt.rsplit("<student_text>", 1)[1].split("</student_text>")[0].lower()
            skills = [k.title() if k != "sql" else "SQL" for k in KNOWN if k in text]
            skills += [k.title() for k in ("pottery", "bharatanatyam", "sketching") if k in text]
            mode = next((m for m in ("Remote", "Onsite", "Hybrid") if m.lower() in text), None)
            interests = ["machine learning"] if "interested in ai" in text else []
            return _Resp(json.dumps({"skills": skills, "interests": interests, "preferred_location": None,
                                     "preferred_mode": mode}))
        if task == "INTERNSHIP_MATCHING":
            if self.bad_json_times > 0:
                self.bad_json_times -= 1
                return _Resp("Sorry, here are my picks: not json")
            cand = json.loads(prompt.split("(JSON list;")[1].split("\n", 1)[1].split("\n\nRULES")[0])
            self.last_match_payload = cand
            recs = [{"internship_id": c["internship_id"], "match_score": 90 - 5 * i, "reason": "Matches: " + ", ".join(c["pandas_matched_skills"])}
                    for i, c in enumerate(cand[:5])]
            recs = [{"internship_id": i, "match_score": 99, "reason": "injected"} for i in self.extra_ids] + recs
            return _Resp(json.dumps({"recommendations": recs}))
        if task == "COVER_NOTE":
            return _Resp(self.note or "Dear Hiring Team,\nI am applying using my listed skills.\nRegards,\n[Your Name]")
        raise AssertionError(task)


# ---------------------------------------------------------------- helpers
def run(profile, city="Any", mode="Any", data=CSV_BYTES, client=None, today=TODAY):
    df = app.load_dataset(data)
    client = client or MockGroq()
    return app.run_pipeline(df, profile, city, mode, client, today), client


def assert_valid(result, today=TODAY):
    clean = app.clean_dataframe(app.load_dataset(CSV_BYTES))
    deadline = clean.set_index("internship_id")["deadline_dt"]
    for c in result["cards"]:
        assert c["internship_id"] in deadline.index, f"{c['internship_id']} not in CSV"
        assert deadline[c["internship_id"]] >= pd.Timestamp(today), f"{c['internship_id']} is expired"
        assert c["days_left"] >= 0
    assert 1 <= len(result["cards"]) <= 5


RESULTS = []
def case(num, name):
    def deco(fn):
        try:
            detail = fn()
            RESULTS.append((num, name, "PASS", detail or ""))
        except Exception as e:  # noqa: BLE001
            RESULTS.append((num, name, "FAIL", f"{type(e).__name__}: {e}"))
        return fn
    return deco


# ---------------------------------------------------------------- the 10 required cases
@case(1, "Normal student profile with matching skills")
def _():
    r, _c = run("I know Python, SQL and Pandas and want a data analysis internship.")
    assert_valid(r)
    assert r["cover_note"]
    return f"{len(r['cards'])} cards, top={r['cards'][0]['internship_id']} {r['cards'][0]['role']} ({r['cards'][0]['match_score']}%), cover note generated"

@case(2, "Student with Python and SQL skills")
def _():
    r, c = run("My skills are Python and SQL.")
    assert_valid(r)
    assert all({"Python", "SQL"} & set(x["matched_skills"]) for x in r["cards"]), "card without Python/SQL overlap"
    return "all cards list Python and/or SQL as matched skill; shortlist rows sent to AI = %d" % len(c.last_match_payload)

@case(3, "Student interested in AI and ML")
def _():
    r, _c = run("I am interested in AI and machine learning. I know Python and TensorFlow.")
    assert_valid(r)
    roles = [x["role"] for x in r["cards"]]
    assert any(k in " ".join(roles) for k in ("AI/ML", "Data Science", "NLP")), roles
    return "roles: " + ", ".join(roles)

@case(4, "Student preferring remote internships")
def _():
    r, _c = run("I know Python and SQL.", mode="Remote")
    assert_valid(r)
    assert all(x["mode"] == "Remote" for x in r["cards"])
    return f"{len(r['cards'])} cards, all Remote"

@case(5, "Student preferring onsite internships")
def _():
    r, _c = run("I know Python and SQL.", mode="Onsite", city="Any")
    assert_valid(r)
    assert all(x["mode"] == "Onsite" for x in r["cards"])
    return f"{len(r['cards'])} cards, all Onsite"

@case(6, "Student with no matching skills (edge case)")
def _():
    c = MockGroq()
    try:
        run("I am skilled in pottery, bharatanatyam and sketching.", client=c)
    except app.NoMatchError as e:
        assert c.calls["INTERNSHIP_MATCHING"] == 0, "matching AI was called despite zero overlap"
        # profile extraction mock finds no KNOWN skills -> AppError would also be acceptable; ensure friendly path
        return "NoMatchError raised, matching AI called 0 times: " + str(e)[:60]
    raise AssertionError("expected a NoMatchError (profile has skills, none match any internship)")

@case(7, "Internship with an expired deadline is never shown")
def _():
    df = app.clean_dataframe(app.load_dataset(CSV_BYTES))
    expired = df[df["deadline_dt"] < pd.Timestamp(TODAY)]
    exp_ids = expired["internship_id"].tolist()
    assert len(exp_ids) == 18
    el, stats = app.filter_eligible(df, TODAY)
    assert not set(exp_ids) & set(el["internship_id"]), "expired id survived pandas filter"
    # adversarial: the AI tries to recommend expired internships
    r, _c = run("I know Python and SQL.", client=MockGroq(extra_ids=exp_ids[:3]))
    shown = {x["internship_id"] for x in r["cards"]}
    assert not shown & set(exp_ids), "expired internship displayed"
    assert len(r["warnings"]) == 3
    return f"{stats['expired']} expired removed by pandas; 3 expired ids injected by mock AI were rejected ({len(r['warnings'])} warnings)"

@case(8, "Internship with deadline equal to today is still shown")
def _():
    df = app.clean_dataframe(app.load_dataset(CSV_BYTES))
    today_ids = df[df["deadline_dt"] == pd.Timestamp(TODAY)]["internship_id"].tolist()
    assert len(today_ids) == 4
    el, _s = app.filter_eligible(df, TODAY)
    assert set(today_ids) <= set(el["internship_id"]), "deadline==today wrongly removed"
    assert (el[el["internship_id"].isin(today_ids)]["days_left"] == 0).all()
    assert app.countdown_text(0).startswith("Last day")
    r, _c = run("I know Python and SQL.", client=MockGroq(extra_ids=today_ids[:1]))
    assert today_ids[0] in {x["internship_id"] for x in r["cards"]}
    assert next(x for x in r["cards"] if x["internship_id"] == today_ids[0])["days_left"] == 0
    # next day those same internships must be gone
    el2, _ = app.filter_eligible(df, date(2026, 12, 8))
    assert not set(today_ids) & set(el2["internship_id"])
    return f"{len(today_ids)} rows due today kept (days_left=0, text '{app.countdown_text(0)}'); removed when today=2026-12-08"

@case(9, "Empty CSV upload")
def _():
    msgs = []
    for label, data in (("0-byte file", b""), ("whitespace only", b"  \n "), ("header only", ",".join(app.REQUIRED_COLUMNS).encode() + b"\n")):
        try:
            app.load_dataset(data)
        except app.AppError as e:
            msgs.append(f"{label}: '{str(e)[:55]}...'")
        else:
            raise AssertionError(f"{label} was accepted")
    return "; ".join(msgs)

@case(10, "CSV with missing required columns")
def _():
    bad = b"internship_id,company,role\nINT1,Acme,Dev\n"
    try:
        app.load_dataset(bad)
    except app.AppError as e:
        assert "skills_required" in str(e) and "deadline" in str(e)
        return str(e)[:110]
    raise AssertionError("missing columns not detected")


# ---------------------------------------------------------------- extra robustness cases
@case(11, "AI invents an internship id (INT999) -> ignored")
def _():
    r, _c = run("I know Python and SQL.", client=MockGroq(extra_ids=["INT999"]))
    assert "INT999" not in {x["internship_id"] for x in r["cards"]}
    assert any("INT999" in w for w in r["warnings"])
    return "INT999 rejected with warning"

@case(12, "AI returns invalid JSON once -> retried; twice -> clear error")
def _():
    r, c = run("I know Python and SQL.", client=MockGroq(bad_json_times=1))
    assert c.calls["INTERNSHIP_MATCHING"] == 2
    try:
        run("I know Python and SQL.", client=MockGroq(bad_json_times=5))
    except app.AppError as e:
        return "retry succeeded; after 2 bad replies: " + str(e)[:60]
    raise AssertionError("no error on repeated invalid JSON")

@case(13, "Invalid API key / network failure -> readable errors")
def _():
    out = []
    import httpx
    req = httpx.Request("POST", "https://api.groq.com/openai/v1/chat/completions")
    auth_exc = AuthenticationError(
        "bad", response=httpx.Response(401, request=req), body={"error": "invalid_api_key"}
    )  # built with a real httpx response so it works on every groq SDK version
    conn_exc = APIConnectionError(request=req)
    for exc in (auth_exc, conn_exc):
        try:
            run("I know Python and SQL.", client=MockGroq(raise_exc=exc))
        except app.AppError as e:
            out.append(str(e)[:50])
        else:
            raise AssertionError("no error raised")
    assert "Invalid Groq API key" in out[0] and "Could not reach" in out[1]
    return " | ".join(out)

@case(14, "Missing GROQ_API_KEY -> readable error, no hardcoded key")
def _():
    import os
    os.environ.pop("GROQ_API_KEY", None)
    app.load_dotenv = lambda *a, **k: None  # don't read a developer's real .env during tests
    try:
        app.get_api_key()
    except app.AppError as e:
        assert "GROQ_API_KEY" in str(e)
    else:
        raise AssertionError("missing key not detected")
    src = (ROOT / "app.py").read_text()
    assert not re.search(r"gsk_[A-Za-z0-9]{10,}", src), "hardcoded key found"
    return "error raised; no 'gsk_' key pattern found in app.py"

@case(15, "Cover note claiming an unlisted skill is flagged")
def _():
    note = "Dear Hiring Team, I am skilled in Python and Django and keen to join. Regards, [Your Name]"
    prof = {"skills": ["Python"], "interests": [], "preferred_location": None, "preferred_mode": None}
    flagged = app.find_unlisted_skill_claims(note, ["Python", "SQL", "Django"], prof)
    assert flagged == ["Django"], flagged
    return "flagged: Django (not listed by student); Python not flagged"

@case(16, "Messy CSV values handled safely (bad date/mode/stipend, duplicate id, blanks)")
def _():
    messy = (
        "internship_id,company,role,skills_required,mode,city,stipend,deadline\n"
        "A1,Acme,Dev,Python;SQL,onsite,Chennai,\"Rs 10,000\",2026-12-20\n"
        "A1,Dup,Dev,Python,Remote,Pune,5000,2026-12-20\n"
        "A2,Beta,Dev,Python,Teleport,Pune,5000,2026-12-20\n"
        "A3,Gamma,Dev,Python,Remote,Pune,abc,not-a-date\n"
        "A4,,Dev,Python,Remote,Pune,5000,2026-12-20\n"
        "A5,Delta,Dev,,Hybrid,,7000,07/12/2026\n"
    ).encode()
    df = app.clean_dataframe(app.load_dataset(messy))
    assert df["internship_id"].tolist() == ["A1", "A5"], df["internship_id"].tolist()
    assert df.loc[0, "stipend_num"] == 10000 and df.loc[0, "mode"] == "Onsite"
    assert df.loc[1, "city"] == "Not specified"
    return "kept A1 (stipend 10000, mode Onsite) and A5; dropped duplicate, bad mode, bad date, blank company"

@case(17, "Only needed rows/columns are sent to the AI")
def _():
    r, c = run("I know Python.")
    assert len(c.last_match_payload) <= app.MAX_CANDIDATES < 120
    assert set(c.last_match_payload[0]) == {"internship_id", "role", "skills_required", "mode", "city", "pandas_matched_skills"}
    return f"{len(c.last_match_payload)} of 120 rows and 6 of 8 columns sent (no company/stipend/deadline)"


if __name__ == "__main__":
    RESULTS.sort()
    print("| # | Test | Result | Detail |\n|---|------|--------|--------|")
    for n, name, res, det in RESULTS:
        print(f"| {n} | {name} | {res} | {det} |")
    failed = [r for r in RESULTS if r[2] != "PASS"]
    print(f"\n{len(RESULTS) - len(failed)}/{len(RESULTS)} passed")
    sys.exit(1 if failed else 0)

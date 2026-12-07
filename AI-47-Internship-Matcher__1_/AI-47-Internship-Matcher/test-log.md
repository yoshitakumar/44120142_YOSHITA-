# Test Log – AI-47 Internship Opportunity Matcher

**Date of test run:** 7 December 2026 (reference "today" fixed to `2026-12-07` so results are reproducible)
**Dataset:** `data/internships.csv` – 120 synthetic rows (18 expired, 4 due today, 98 future)
**How to reproduce:** `python tests/run_tests.py`

## ⚠️ What these tests do and do NOT prove (honest scope)

- The tests execute the **real code in `app.py`** (CSV loading, validation, cleaning, pandas deadline/city/mode filtering,
  shortlist, ID validation, JSON handling, error mapping, cover-note truthfulness check).
- The Groq API was **replaced by a deterministic mock** (`MockGroq` in `tests/run_tests.py`) because the build environment
  had no network access and no API key. The mock returns well-formed JSON, and in tests 7, 8, 11, 12, 13 it is deliberately
  made to misbehave (return expired ids, invented ids, invalid JSON, auth/network errors).
- Therefore a PASS means: *the application logic is correct and safe even if the AI misbehaves*.
  It does **not** measure how good the live `llama-3.3-70b-versatile` rankings, reasons or cover notes are.
  Run the live checklist at the bottom with your own key before submission and record the outcome.

## Automated results (actual output of `python tests/run_tests.py`)

| # | Test | Result | Detail |
|---|------|--------|--------|
| 1 | Normal student profile with matching skills | PASS | 5 cards, top=INT031 Python Developer (90%), cover note generated |
| 2 | Student with Python and SQL skills | PASS | all cards list Python and/or SQL as matched skill; shortlist rows sent to AI = 30 |
| 3 | Student interested in AI and ML | PASS | roles: AI/ML Intern, AI/ML Intern, AI/ML Intern, Data Science Intern, NLP Intern |
| 4 | Student preferring remote internships | PASS | 5 cards, all Remote |
| 5 | Student preferring onsite internships | PASS | 5 cards, all Onsite |
| 6 | Student with no matching skills (edge case) | PASS | NoMatchError raised, matching AI called 0 times: None of the open internships share a skill or interest with  |
| 7 | Internship with an expired deadline is never shown | PASS | 18 expired removed by pandas; 3 expired ids injected by mock AI were rejected (3 warnings) |
| 8 | Internship with deadline equal to today is still shown | PASS | 4 rows due today kept (days_left=0, text 'Last day to apply - today!'); removed when today=2026-12-08 |
| 9 | Empty CSV upload | PASS | 0-byte file: 'The uploaded CSV file is empty. Please upload a file th...'; whitespace only: 'The uploaded CSV file is empty. Please upload a file th...'; header only: 'The CSV has the right columns but contains no internshi...' |
| 10 | CSV with missing required columns | PASS | The CSV is missing required column(s): skills_required, mode, city, stipend, deadline. Required columns: inter |
| 11 | AI invents an internship id (INT999) -> ignored | PASS | INT999 rejected with warning |
| 12 | AI returns invalid JSON once -> retried; twice -> clear error | PASS | retry succeeded; after 2 bad replies: The AI returned invalid JSON twice in a row. Please click th |
| 13 | Invalid API key / network failure -> readable errors | PASS | Invalid Groq API key. Please check GROQ_API_KEY in | Could not reach the Groq API (network problem or t |
| 14 | Missing GROQ_API_KEY -> readable error, no hardcoded key | PASS | error raised; no 'gsk_' key pattern found in app.py |
| 15 | Cover note claiming an unlisted skill is flagged | PASS | flagged: Django (not listed by student); Python not flagged |
| 16 | Messy CSV values handled safely (bad date/mode/stipend, duplicate id, blanks) | PASS | kept A1 (stipend 10000, mode Onsite) and A5; dropped duplicate, bad mode, bad date, blank company |
| 17 | Only needed rows/columns are sent to the AI | PASS | 30 of 120 rows and 6 of 8 columns sent (no company/stipend/deadline) |

Tests 1–10 are the ten scenarios required by the assignment. Tests 11–17 are additional robustness checks.

## Pre-baseline fix found while writing tests

The first run of the suite showed 11 failures. Cause: `prompts/profile_extraction.txt` mentioned the tag `<student_text>`
inside its rules, so the test mock (and potentially a sloppy parser) could confuse the rules with the student's data.
The rule was reworded to not repeat the tag. After that and a fix to the mock, all 17 tests passed. This was a fix before the
formal "before/after" experiment below, not the "ONE prompt change".

## Prompt improvement experiment (ONE change to `internship_matching.txt`)

| | v1 (`prompts/archive/internship_matching_v1.txt`) | v2 (`prompts/internship_matching.txt`) |
|---|---|---|
| Scoring guidance | "Give each a match_score 0–100" | Explicit rubric tying score bands to the share of required skills the student has; higher score must never go to an internship with fewer matching skills |
| Reasons | "short reason" | Reason may only name skills present in BOTH the profile and that internship's `skills_required` |

**Hypothesis:** v2 makes scores follow real skill overlap and reduces reasons that mention skills the student never listed.

**Re-test performed in the build environment:** the 17 automated tests were re-run after switching to v2 – all pass (17/17).
This is *not* evidence that v2 is better, because the mock ignores prompt wording; a mock cannot show a prompt improvement.

**Live comparison – STATUS: ⏳ NOT YET RUN (needs your Groq key).** Run:

```bash
python tests/compare_prompts.py
```

and paste the printed table here, then state honestly whether v2 helped, made no difference, or got worse:

| Metric | v1 (before) | v2 (after) |
|---|---|---|
| json_ok | _fill in_ | _fill in_ |
| id_valid | _fill in_ | _fill in_ |
| score_order_rho | _fill in_ | _fill in_ |
| ungrounded_mentions | _fill in_ | _fill in_ |

**Conclusion:** _write after the live run (e.g. "v2 raised score_order_rho from … to …, so it helped" or "no measurable change")._

## Live end-to-end checklist (do this once with your real key, tick honestly)

| # | Manual check in the running Streamlit app | Result |
|---|---|---|
| L1 | Sample CSV loads, preview shows 120 rows, metrics show 18 expired removed | _PASS / FAIL_ |
| L2 | Profile "I know Python, SQL and Pandas…" returns 5 cards, all with a future/today deadline | _PASS / FAIL_ |
| L3 | Every card's ID exists in `data/internships.csv` | _PASS / FAIL_ |
| L4 | Cover note appears, copy button works, note names no skill you did not list | _PASS / FAIL_ |
| L5 | Wrong API key shows "Invalid Groq API key" (no traceback) | _PASS / FAIL_ |
| L6 | Uploading an empty file / file with missing columns shows a clear error | _PASS / FAIL_ |

## Re-verification pass (7 December 2026, groq 1.7.0 / streamlit 1.68.0)

- Test 13 initially FAILED on the newer `groq` SDK: the **test** built `AuthenticationError("bad")` without the HTTP response
  object that SDK now requires (`TypeError`). `app.py`'s error handling was not at fault. The test now builds the exceptions with a real
  `httpx.Response`; result: **17/17 PASS**.
- Headless Streamlit UI run (`streamlit.testing.v1.AppTest`, mocked Groq): page loads with no exception, metrics show
  120 rows / 18 expired / 102 open, clicking "Find my internships" renders 5 cards and the cover-note box, and a missing
  `GROQ_API_KEY` shows a readable error instead of a traceback.
- The copy button now uses `st.iframe` when available (`st.components.v1.html` is deprecated) and falls back to the old API.
- Still NOT done (needs network + your key): the live v1-vs-v2 prompt comparison and the live checklist L1-L6 above.

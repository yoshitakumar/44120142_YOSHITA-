"""Compare matching prompt v1 (prompts/archive) with v2 (prompts/internship_matching.txt) on a LIVE Groq model.

Needs GROQ_API_KEY (.env or environment). Uses the same pandas shortlist as the app.

    python tests/compare_prompts.py            # live Groq (costs a few API calls)
    python tests/compare_prompts.py --mock     # offline smoke test of this script only (meaningless numbers)

Metrics (all computed by pandas / Python, not by the LLM):
  json_ok           % of runs where the AI output passed validation
  id_valid          % of returned ids that exist in the shortlist (1 = no invented ids)
  score_order_rho   Spearman correlation between match_score and the number of matched skills
                    (higher = scores follow actual skill overlap)
  ungrounded        reasons that name a required skill the student did NOT list (lower = better)
"""
import json
import statistics
import sys
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

MOCK = "--mock" in sys.argv
if MOCK:
    import run_tests  # installs stubs when streamlit/groq are missing

import pandas as pd  # noqa: E402
import app  # noqa: E402

TODAY = date.today() if not MOCK else date(2026, 12, 7)
PROFILES = [
    {"skills": ["Python", "SQL", "Pandas"], "interests": ["data analysis"], "preferred_location": None, "preferred_mode": None},
    {"skills": ["Python", "TensorFlow"], "interests": ["AI", "machine learning"], "preferred_location": None, "preferred_mode": None},
    {"skills": ["HTML", "CSS", "JavaScript"], "interests": ["web development"], "preferred_location": None, "preferred_mode": None},
    {"skills": ["Java", "SQL"], "interests": [], "preferred_location": None, "preferred_mode": None},
    {"skills": ["Linux", "Networking"], "interests": ["cybersecurity"], "preferred_location": None, "preferred_mode": None},
]
RUNS_PER_PROFILE = 3


def evaluate(template: str, client, df: pd.DataFrame) -> dict:
    ok = total = 0
    id_ok = id_all = 0
    rhos, ungrounded = [], 0
    for prof in PROFILES:
        short = app.shortlist_candidates(df, prof)
        by_id = short.set_index("internship_id")
        student = {app.norm(s) for s in prof["skills"] + prof["interests"]}
        for _ in range(RUNS_PER_PROFILE):
            total += 1
            try:
                raw = app.call_groq_json(client, app.fill(template, PROFILE_JSON=json.dumps(prof), INTERNSHIPS_JSON=json.dumps([
                    {"internship_id": r.internship_id, "role": r.role, "skills_required": r.skills_required, "mode": r.mode,
                     "city": r.city, "pandas_matched_skills": r.matched_skills} for r in short.itertuples()])), 1200)
                items = raw.get("recommendations", [])
                id_all += len(items)
                id_ok += sum(str(i.get("internship_id")) in by_id.index for i in items)
                recs, _w = app.validate_recommendations(raw, set(by_id.index))
                ok += 1
            except app.AppError:
                continue
            frame = pd.DataFrame({"score": [r["match_score"] for r in recs],
                                  "matched": [len(by_id.loc[r["internship_id"], "matched_skills"]) for r in recs]})
            if frame["score"].nunique() > 1 and frame["matched"].nunique() > 1:
                rhos.append(frame["score"].corr(frame["matched"], method="spearman"))
            for r in recs:
                req = by_id.loc[r["internship_id"], "skills_list"]
                ungrounded += sum(1 for s in req if app.norm(s) not in student and s.lower() in r["reason"].lower())
    return {"json_ok": f"{ok}/{total}", "id_valid": f"{id_ok}/{id_all}",
            "score_order_rho": round(statistics.mean(rhos), 3) if rhos else None, "ungrounded_mentions": ungrounded}


def main():
    df, _ = app.filter_eligible(app.clean_dataframe(app.load_dataset((ROOT / "data" / "internships.csv").read_bytes())), TODAY)
    client = run_tests.MockGroq() if MOCK else app.get_client()
    v1 = (ROOT / "prompts" / "archive" / "internship_matching_v1.txt").read_text(encoding="utf-8")
    v2 = (ROOT / "prompts" / "internship_matching.txt").read_text(encoding="utf-8")
    print("| Metric | v1 (before) | v2 (after) |\n|---|---|---|")
    r1, r2 = evaluate(v1, client, df), evaluate(v2, client, df)
    for k in r1:
        print(f"| {k} | {r1[k]} | {r2[k]} |")


if __name__ == "__main__":
    main()

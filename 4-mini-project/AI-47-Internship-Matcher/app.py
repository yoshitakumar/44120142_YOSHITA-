"""AI-47 | Internship Opportunity Matcher (T.I.M.E. Generative AI Placement Training).

Stack: Streamlit (UI) + Pandas (all filtering / counting) + Groq API (all LLM calls).

Pipeline (see README for the diagram):
    CSV -> validate -> clean -> DEADLINE FILTER (pandas, before any AI call) -> mode/city filter
        -> AI #1 profile extraction -> pandas shortlist (only needed rows/columns)
        -> AI #2 matching (top 5, score + reason) -> validate every returned id against the
        filtered dataframe -> AI #3 cover note for the top match -> truthfulness check.
"""
from __future__ import annotations

import html
import io
import json
import os
import re
from datetime import date, datetime
from pathlib import Path

import pandas as pd
import streamlit as st
import streamlit.components.v1 as components
from dotenv import load_dotenv
from groq import (
    APIConnectionError,
    APIStatusError,
    AuthenticationError,
    Groq,
    RateLimitError,
)

# --------------------------------------------------------------------------- constants
BASE_DIR = Path(__file__).resolve().parent
DEFAULT_CSV = BASE_DIR / "data" / "internships.csv"
PROMPT_DIR = BASE_DIR / "prompts"

MODEL_NAME = "openai/gpt-oss-20b" # Groq-hosted model used for all three AI operations
REQUIRED_COLUMNS = ["internship_id", "company", "role", "skills_required", "mode", "city", "stipend", "deadline"]
VALID_MODES = ["Remote", "Onsite", "Hybrid"]
ANY = "Any"
TOP_N = 5
MAX_CANDIDATES = 30          # max rows ever sent to the matching prompt
MAX_PROFILE_CHARS = 2000

MODE_ALIASES = {"on-site": "Onsite", "on site": "Onsite", "onsite": "Onsite", "in-office": "Onsite",
                "work from home": "Remote", "wfh": "Remote", "remote": "Remote", "hybrid": "Hybrid"}

SKILL_ALIASES = {"ml": "machine learning", "js": "javascript", "py": "python", "nodejs": "node.js",
                 "node": "node.js", "reactjs": "react", "react.js": "react", "sklearn": "scikit-learn",
                 "powerbi": "power bi", "artificial intelligence": "ai", "gen ai": "ai",
                 "generative ai": "ai", "dl": "deep learning", "ms excel": "excel",
                 "microsoft excel": "excel", "postgres": "sql", "mysql": "sql", "springboot": "spring boot",
                 "rest api": "rest apis", "restful apis": "rest apis", "html5": "html", "css3": "css"}

# Used ONLY to widen the pandas shortlist (never shown as "matched" to the student).
EXPANSIONS = {
    "ai": ["machine learning", "deep learning", "nlp", "tensorflow", "pytorch"],
    "machine learning": ["ai", "scikit-learn", "deep learning"],
    "data science": ["machine learning", "statistics", "pandas", "data visualization"],
    "data analysis": ["sql", "excel", "power bi", "tableau", "statistics"],
    "data analytics": ["sql", "excel", "power bi", "tableau", "statistics"],
    "web development": ["html", "css", "javascript", "react", "node.js"],
    "cloud": ["aws", "azure", "docker", "kubernetes"],
    "cloud computing": ["aws", "azure", "docker", "kubernetes"],
    "cybersecurity": ["ethical hacking", "networking", "siem", "cryptography"],
    "security": ["ethical hacking", "networking", "siem", "cryptography"],
    "devops": ["docker", "ci/cd", "jenkins", "kubernetes", "linux"],
    "app development": ["flutter", "dart", "kotlin", "android", "firebase"],
    "design": ["figma", "ui design", "prototyping"],
}


class AppError(Exception):
    """Error with a message that is safe and understandable to show in the UI."""


class NoMatchError(AppError):
    """Eligible internships exist, but none overlap with the student's skills/interests."""


# --------------------------------------------------------------------------- small helpers
def get_today() -> date:
    """Today's date in India (Streamlit Cloud servers run in UTC)."""
    try:
        from zoneinfo import ZoneInfo

        return datetime.now(ZoneInfo("Asia/Kolkata")).date()
    except Exception:  # tzdata missing (e.g. some Windows installs)
        return date.today()


def load_prompt(name: str) -> str:
    path = PROMPT_DIR / name
    try:
        return path.read_text(encoding="utf-8")
    except OSError as exc:
        raise AppError(f"Prompt file '{name}' could not be read from the prompts/ folder.") from exc


def fill(template: str, **values: str) -> str:
    """Replace {{KEY}} placeholders (safe with JSON braces, unlike str.format)."""
    for key, val in values.items():
        template = template.replace("{{" + key + "}}", val)
    return template


def norm(term: str) -> str:
    t = re.sub(r"\s+", " ", str(term).strip().lower())
    return SKILL_ALIASES.get(t, t)


def split_skills(raw: str) -> list[str]:
    return [s.strip() for s in str(raw).split(";") if s.strip()]


def countdown_text(days_left: int) -> str:
    if days_left < 0:
        return "Expired"
    if days_left == 0:
        return "Last day to apply - today!"
    if days_left == 1:
        return "1 day left"
    return f"{days_left} days left"


# --------------------------------------------------------------------------- API key + client
def get_api_key() -> str:
    """st.secrets first (Streamlit Cloud), then .env (local development). Never hardcoded."""
    key = None
    try:
        key = st.secrets.get("GROQ_API_KEY")
    except Exception:  # no secrets file locally -> fall back to .env
        key = None
    if not key:
        load_dotenv(BASE_DIR / ".env")
        key = os.getenv("GROQ_API_KEY")
    key = (key or "").strip()
    if not key or key.lower().startswith("your_"):
        raise AppError(
            "GROQ_API_KEY was not found. Add it to Streamlit Secrets (deployed app) or to a local "
            "`.env` file (see `.env.example`)."
        )
    return key


def get_client() -> Groq:
    return Groq(api_key=get_api_key(), timeout=30.0, max_retries=1)


# --------------------------------------------------------------------------- CSV loading / validation / cleaning
def read_csv_bytes(data: bytes) -> pd.DataFrame:
    if not data or not data.strip():
        raise AppError("The uploaded CSV file is empty. Please upload a file that contains a header row and data.")
    try:
        df = pd.read_csv(io.BytesIO(data), dtype=str, keep_default_na=False, encoding="utf-8-sig")
    except pd.errors.EmptyDataError as exc:
        raise AppError("The uploaded CSV file is empty. Please upload a file that contains a header row and data.") from exc
    except (pd.errors.ParserError, UnicodeDecodeError, ValueError) as exc:
        raise AppError("This file could not be read as a UTF-8 CSV. Please check the file format.") from exc
    df.columns = [str(c).strip().lower() for c in df.columns]
    return df


def validate_columns(df: pd.DataFrame) -> None:
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise AppError(
            "The CSV is missing required column(s): " + ", ".join(missing)
            + ". Required columns: " + ", ".join(REQUIRED_COLUMNS) + "."
        )
    if df.empty:
        raise AppError("The CSV has the right columns but contains no internship rows.")


def load_dataset(uploaded_bytes: bytes | None) -> pd.DataFrame:
    """Uploaded CSV if given, otherwise the bundled sample at data/internships.csv."""
    if uploaded_bytes is not None:
        df = read_csv_bytes(uploaded_bytes)
    else:
        if not DEFAULT_CSV.exists():
            raise AppError("The sample dataset data/internships.csv was not found. Please upload a CSV.")
        df = read_csv_bytes(DEFAULT_CSV.read_bytes())
    validate_columns(df)
    return df


def clean_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """Normalise types and drop unusable rows (missing id/company/role, bad mode, bad date, duplicate id)."""
    validate_columns(df)
    out = df[REQUIRED_COLUMNS].copy()
    for col in REQUIRED_COLUMNS:
        out[col] = out[col].fillna("").astype(str).str.strip()

    out = out[(out["internship_id"] != "") & (out["company"] != "") & (out["role"] != "")]
    out = out.drop_duplicates(subset="internship_id", keep="first")

    mode_key = out["mode"].str.lower().str.strip()
    out["mode"] = mode_key.map(MODE_ALIASES).fillna(out["mode"].str.title())
    out = out[out["mode"].isin(VALID_MODES)]

    out["deadline_dt"] = pd.to_datetime(out["deadline"], errors="coerce", format="mixed").dt.normalize()
    out = out[out["deadline_dt"].notna()]

    out["stipend_num"] = (
        pd.to_numeric(out["stipend"].str.replace(r"[^\d.]", "", regex=True), errors="coerce").fillna(0).astype(int)
    )
    out["skills_list"] = out["skills_required"].apply(split_skills)
    out["city"] = out["city"].replace("", "Not specified")

    if out.empty:
        raise AppError("No valid internship rows remain after cleaning (check ids, modes and deadline dates).")
    return out.reset_index(drop=True)


# --------------------------------------------------------------------------- deadline + preference filtering (pandas, BEFORE any AI call)
def filter_eligible(df: pd.DataFrame, today: date, city: str = ANY, mode: str = ANY) -> tuple[pd.DataFrame, dict]:
    today_ts = pd.Timestamp(today).normalize()
    open_df = df[df["deadline_dt"] >= today_ts]  # deadline == today is still valid
    stats = {"total": int(len(df)), "expired": int(len(df) - len(open_df)), "open": int(len(open_df))}

    out = open_df
    if city and city != ANY:
        out = out[out["city"].str.casefold() == city.casefold()]
    if mode and mode != ANY:
        out = out[out["mode"] == mode]

    out = out.copy()
    out["days_left"] = (out["deadline_dt"] - today_ts).dt.days.astype(int)
    stats["after_filters"] = int(len(out))
    return out.reset_index(drop=True), stats


# --------------------------------------------------------------------------- Groq calls
def call_groq(client, prompt: str, json_mode: bool, temperature: float, max_tokens: int) -> str:
    kwargs = {"response_format": {"type": "json_object"}} if json_mode else {}
    try:
        resp = client.chat.completions.create(
            model=MODEL_NAME,
            messages=[
                {"role": "system", "content": "You are a careful assistant. Follow the task rules exactly."},
                {"role": "user", "content": prompt},
            ],
            temperature=temperature,
            max_tokens=max_tokens,
            **kwargs,
        )
    except AuthenticationError as exc:
        raise AppError("Invalid Groq API key. Please check GROQ_API_KEY in your secrets / .env file.") from exc
    except RateLimitError as exc:
        raise AppError("Groq rate limit reached. Please wait a moment and try again.") from exc
    except APIConnectionError as exc:
        raise AppError("Could not reach the Groq API (network problem or timeout). Check your connection and retry.") from exc
    except APIStatusError as exc:
        raise AppError(f"Groq API returned an error (status {getattr(exc, 'status_code', '?')}). Please try again.") from exc
    except Exception as exc:  # never leak details such as keys
        raise AppError(f"Unexpected error while calling Groq ({type(exc).__name__}).") from exc

    try:
        content = resp.choices[0].message.content
    except (AttributeError, IndexError, TypeError) as exc:
        raise AppError("Groq returned an unexpected response format.") from exc
    if not content or not str(content).strip():
        raise AppError("Groq returned an empty response.")
    return str(content).strip()


def parse_json_object(raw: str) -> dict:
    text = raw.strip()
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text, flags=re.IGNORECASE).strip()
    try:
        obj = json.loads(text)
    except json.JSONDecodeError:
        start, end = text.find("{"), text.rfind("}")
        if start == -1 or end <= start:
            raise ValueError("no JSON object found")
        obj = json.loads(text[start:end + 1])
    if not isinstance(obj, dict):
        raise ValueError("JSON is not an object")
    return obj


def call_groq_json(client, prompt: str, max_tokens: int, attempts: int = 2) -> dict:
    """Call Groq in JSON mode; retry once if the output is not valid JSON."""
    for _ in range(attempts):
        raw = call_groq(client, prompt, json_mode=True, temperature=0.1, max_tokens=max_tokens)
        try:
            return parse_json_object(raw)
        except ValueError:
            continue
    raise AppError("The AI returned invalid JSON twice in a row. Please click the button again.")


# --------------------------------------------------------------------------- AI operation 1: profile extraction
def validate_profile(obj: dict) -> dict:
    def clean_list(value) -> list[str]:
        if isinstance(value, str):
            value = [value]
        if not isinstance(value, list):
            return []
        seen, out = set(), []
        for item in value:
            s = str(item).strip()
            if s and s.lower() not in seen:
                seen.add(s.lower())
                out.append(s)
        return out[:20]

    location = obj.get("preferred_location")
    location = str(location).strip() if isinstance(location, str) and location.strip() else None
    mode = obj.get("preferred_mode")
    mode = MODE_ALIASES.get(str(mode).strip().lower()) if isinstance(mode, str) else None

    profile = {
        "skills": clean_list(obj.get("skills")),
        "interests": clean_list(obj.get("interests")),
        "preferred_location": location,
        "preferred_mode": mode,
    }
    if not profile["skills"] and not profile["interests"]:
        raise AppError(
            "No skills or interests could be found in your description. "
            "Please mention concrete skills (e.g. Python, SQL) or fields you are interested in."
        )
    return profile


def extract_profile(client, student_text: str) -> dict:
    text = student_text.strip()[:MAX_PROFILE_CHARS]
    prompt = fill(load_prompt("profile_extraction.txt"), STUDENT_TEXT=text)
    return validate_profile(call_groq_json(client, prompt, max_tokens=500))


# --------------------------------------------------------------------------- pandas shortlist (send only what the prompt needs)
def _term_matches(term: str, skill: str) -> bool:
    if term == skill:
        return True
    return len(term) >= 4 and len(skill) >= 4 and (term in skill or skill in term)


def _student_terms(profile: dict, expand: bool) -> set[str]:
    base = {norm(t) for t in profile.get("skills", []) + profile.get("interests", []) if str(t).strip()}
    if not expand:
        return base
    extra = set()
    for t in base:
        extra.update(EXPANSIONS.get(t, []))
    return base | extra


def _matched_skills(skills_list: list[str], terms: set[str]) -> list[str]:
    return [s for s in skills_list if any(_term_matches(t, norm(s)) for t in terms)]


def _role_hit(role: str, terms: set[str]) -> bool:
    role_l = role.lower()
    tokens = set(re.findall(r"[a-z0-9+#.]+", role_l))
    return any(t in tokens or (len(t) >= 4 and t in role_l) for t in terms)


def shortlist_candidates(eligible: pd.DataFrame, profile: dict, limit: int = MAX_CANDIDATES) -> pd.DataFrame:
    """Rank eligible rows by lexical overlap (computed with pandas) and keep the best `limit`.

    Rows with zero overlap are dropped, so a profile with no matching skills yields an empty frame
    and the AI is never asked to 'find' a match that does not exist.
    """
    wide = _student_terms(profile, expand=True)
    direct = _student_terms(profile, expand=False)
    df = eligible.copy()
    df["matched_skills"] = df["skills_list"].apply(lambda s: _matched_skills(s, direct))
    df["overlap_score"] = df.apply(
        lambda r: len(_matched_skills(r["skills_list"], wide)) + (0.5 if _role_hit(r["role"], wide) else 0.0), axis=1
    )
    df = df[df["overlap_score"] > 0]
    df = df.sort_values(["overlap_score", "deadline_dt"], ascending=[False, True], kind="stable")
    return df.head(limit).reset_index(drop=True)


# --------------------------------------------------------------------------- AI operation 2: matching
def validate_recommendations(obj: dict, valid_ids: set[str]) -> tuple[list[dict], list[str]]:
    """Keep only recommendations whose id is in the filtered dataframe. Returns (recs, warnings)."""
    items = obj.get("recommendations")
    if not isinstance(items, list):
        raise AppError("The AI response did not contain a 'recommendations' list.")
    warnings, recs, seen = [], [], set()
    for item in items:
        if not isinstance(item, dict):
            continue
        iid = str(item.get("internship_id", "")).strip()
        if iid not in valid_ids:
            warnings.append(f"Ignored an AI suggestion with unknown or ineligible id '{iid}'.")
            continue
        if iid in seen:
            continue
        seen.add(iid)
        try:
            score = int(round(max(0.0, min(100.0, float(item.get("match_score"))))))
        except (TypeError, ValueError):
            warnings.append(f"Ignored {iid}: it had no valid match score.")
            seen.discard(iid)
            continue
        reason = str(item.get("reason", "")).strip() or "No explanation was provided by the AI."
        recs.append({"internship_id": iid, "match_score": score, "reason": reason})
    recs.sort(key=lambda r: -r["match_score"])
    recs = recs[:TOP_N]
    if not recs:
        raise AppError("The AI did not return any valid internship from the eligible list. Please try again.")
    return recs, warnings



def match_internships(
    client,
    profile: dict,
    shortlist: pd.DataFrame,
    prompt_template: str | None = None
) -> tuple[list[dict], list[str]]:

    payload = [
        {
            "internship_id": r["internship_id"],
            "role": r["role"],
            "skills_required": r["skills_required"],
            "mode": r["mode"],
            "city": r["city"],
            "pandas_matched_skills": r["matched_skills"],
        }
        for _, r in shortlist.iterrows()
    ]

    # Support both prompt filenames
    if prompt_template:
        template = prompt_template
    elif (PROMPT_DIR / "internship_matching.txt").exists():
        template = load_prompt("internship_matching.txt")
    else:
        template = load_prompt("internship_matching_v1.txt")

    prompt = fill(
        template,
        PROFILE_JSON=json.dumps(profile, ensure_ascii=False),
        INTERNSHIPS_JSON=json.dumps(payload, ensure_ascii=False),
    )

    obj = call_groq_json(client, prompt, max_tokens=1200)

    return validate_recommendations(
        obj,
        set(shortlist["internship_id"].astype(str))
    )


def build_cards(recs: list[dict], eligible: pd.DataFrame, shortlist: pd.DataFrame) -> list[dict]:
    """Display data comes from the dataframe, never from the AI (AI only supplies id, score, reason)."""
    by_id = eligible.set_index("internship_id")
    matched = shortlist.set_index("internship_id")["matched_skills"]
    cards = []
    for rank, rec in enumerate(recs, start=1):
        row = by_id.loc[rec["internship_id"]]
        cards.append({
            "rank": rank,
            "internship_id": rec["internship_id"],
            "company": row["company"],
            "role": row["role"],
            "skills": list(row["skills_list"]),
            "matched_skills": list(matched.loc[rec["internship_id"]]),
            "mode": row["mode"],
            "city": row["city"],
            "stipend": int(row["stipend_num"]),
            "deadline": row["deadline_dt"].date().isoformat(),
            "days_left": int(row["days_left"]),
            "match_score": rec["match_score"],
            "reason": rec["reason"],
        })
    return cards


# --------------------------------------------------------------------------- AI operation 3: cover note (+ truthfulness check)
def generate_cover_note(client, profile: dict, card: dict, student_name: str = "") -> str:
    facts = {"skills": profile["skills"], "interests": profile["interests"]}
    internship = {k: card[k] for k in ("company", "role", "mode", "city")}
    internship["skills_required"] = card["skills"]
    name = student_name.strip()[:60] or "[Your Name]"
    prompt = fill(
        load_prompt("cover_note.txt"),
        PROFILE_JSON=json.dumps(facts, ensure_ascii=False),
        STUDENT_NAME=name,
        INTERNSHIP_JSON=json.dumps(internship, ensure_ascii=False),
    )
    note = call_groq(client, prompt, json_mode=False, temperature=0.4, max_tokens=450)
    return re.sub(r"^```\w*\s*|\s*```$", "", note).strip()


def find_unlisted_skill_claims(note: str, required_skills: list[str], profile: dict) -> list[str]:
    """Required skills that appear in the note although the student did not list them."""
    student = _student_terms(profile, expand=False)
    note_l = note.lower()
    flagged = []
    for skill in required_skills:
        if any(_term_matches(t, norm(skill)) for t in student):
            continue
        if re.search(r"(?<![\w+#])" + re.escape(skill.lower()) + r"(?![\w+#])", note_l):
            flagged.append(skill)
    return flagged


# --------------------------------------------------------------------------- orchestration
def run_pipeline(df_raw: pd.DataFrame, student_text: str, city: str, mode: str, client, today: date,
                 student_name: str = "") -> dict:
    if not student_text or not student_text.strip():
        raise AppError("Please describe your skills, interests and preferences first.")

    clean = clean_dataframe(df_raw)
    eligible, stats = filter_eligible(clean, today, city, mode)  # <- deadline filter BEFORE any AI step
    if eligible.empty:
        if stats["open"] == 0:
            raise AppError("No eligible internships: every internship in this dataset has passed its deadline.")
        raise AppError(
            f"No open internships match your city/mode filters ({stats['open']} open internships exist "
            "before filtering). Try 'Any' for city or mode."
        )

    profile = extract_profile(client, student_text)
    shortlist = shortlist_candidates(eligible, profile)
    if shortlist.empty:
        raise NoMatchError(
            "None of the open internships share a skill or interest with your profile. "
            "Try adding more skills or relaxing your city/mode filters."
        )

    recs, warnings = match_internships(client, profile, shortlist)
    cards = build_cards(recs, eligible, shortlist)

    note, note_warnings = "", []
    try:
        note = generate_cover_note(client, profile, cards[0], student_name)
        flagged = find_unlisted_skill_claims(note, cards[0]["skills"], profile)
        if flagged:
            note_warnings.append(
                "The cover note mentions " + ", ".join(flagged) + ", which you did not list as your skill(s). "
                "Please edit the note before sending it."
            )
    except AppError as exc:  # recommendations are still useful even if the note fails
        note_warnings.append(f"Cover note could not be generated: {exc}")

    return {"profile": profile, "cards": cards, "cover_note": note, "warnings": warnings,
            "note_warnings": note_warnings, "stats": stats, "shortlist_size": int(len(shortlist)),
            "today": today.isoformat()}


# --------------------------------------------------------------------------- UI
CSS = """
<style>
.hero{padding:1.4rem 1.6rem;border-radius:16px;color:#fff;margin-bottom:1rem;
      background:linear-gradient(120deg,#1e3a8a 0%,#2563eb 55%,#0ea5e9 100%);}
.hero h1{margin:0;font-size:2rem;color:#fff;} .hero p{margin:.4rem 0 0;opacity:.92;}
.card{border:1px solid rgba(128,128,128,.28);border-left:6px solid #2563eb;border-radius:14px;
      padding:1rem 1.2rem;margin:.8rem 0;background:rgba(128,128,128,.07);}
.card.top{border-left-color:#16a34a;background:rgba(22,163,74,.08);}
.card-head{display:flex;justify-content:space-between;align-items:flex-start;gap:1rem;flex-wrap:wrap;}
.rank{display:inline-block;background:#2563eb;color:#fff;border-radius:999px;padding:.1rem .65rem;
      font-weight:700;font-size:.8rem;margin-right:.5rem;}
.card.top .rank{background:#16a34a;}
.company{font-size:1.15rem;font-weight:700;} .role{opacity:.85;margin-top:.15rem;}
.score{text-align:right;min-width:120px;} .score b{font-size:1.6rem;color:#2563eb;}
.card.top .score b{color:#16a34a;}
.bar{height:8px;border-radius:99px;background:rgba(128,128,128,.25);overflow:hidden;margin-top:.25rem;}
.bar>div{height:100%;background:linear-gradient(90deg,#2563eb,#16a34a);}
.chips{margin:.6rem 0;} .chip{display:inline-block;padding:.12rem .6rem;margin:.15rem .25rem .15rem 0;
      border-radius:999px;font-size:.78rem;border:1px solid rgba(128,128,128,.4);}
.chip.hit{background:rgba(22,163,74,.18);border-color:#16a34a;font-weight:600;}
.meta{display:flex;flex-wrap:wrap;gap:.4rem 1.4rem;font-size:.9rem;margin:.3rem 0;}
.pill{padding:.12rem .7rem;border-radius:999px;font-weight:600;font-size:.82rem;background:rgba(37,99,235,.15);}
.pill.warn{background:rgba(220,38,38,.18);color:#dc2626;}
.reason{margin-top:.6rem;padding:.6rem .8rem;border-radius:10px;background:rgba(128,128,128,.1);font-size:.92rem;}
</style>
"""


def esc(x) -> str:
    return html.escape(str(x), quote=True)


def render_card(c: dict) -> str:
    chips = "".join(
        f'<span class="chip {"hit" if s in c["matched_skills"] else ""}">{esc(s)}</span>' for s in c["skills"]
    ) or '<span class="chip">Not specified</span>'
    warn = "warn" if c["days_left"] <= 3 else ""
    return f"""
<div class="card {'top' if c['rank'] == 1 else ''}">
  <div class="card-head">
    <div><span class="rank">#{c['rank']}</span><span class="company">{esc(c['company'])}</span>
         <div class="role">{esc(c['role'])} &nbsp;·&nbsp; <small>{esc(c['internship_id'])}</small></div></div>
    <div class="score"><b>{c['match_score']}%</b> match
         <div class="bar"><div style="width:{c['match_score']}%"></div></div></div>
  </div>
  <div class="chips"><small>Required skills (green = on your profile):</small><br>{chips}</div>
  <div class="meta">
    <span>💼 <b>{esc(c['mode'])}</b></span><span>📍 {esc(c['city'])}</span>
    <span>💰 ₹{c['stipend']:,}/month</span><span>📅 Apply by {esc(c['deadline'])}</span>
    <span class="pill {warn}">⏳ {esc(countdown_text(c['days_left']))}</span>
  </div>
  <div class="reason">🤖 <b>Why this match:</b> {esc(c['reason'])}</div>
</div>"""


def copy_button(text: str) -> None:
    payload = json.dumps(text).replace("<", "\\u003c").replace(">", "\\u003e")  # cannot break out of <script>
    page = (
        f"""
<button id="cp" style="padding:.55rem 1.1rem;border:0;border-radius:8px;background:#2563eb;color:#fff;
 font-size:15px;cursor:pointer;font-family:sans-serif;">📋 Copy cover note</button>
<span id="msg" style="margin-left:.6rem;font-family:sans-serif;color:#16a34a;"></span>
<script>
const text = {payload};
const msg = document.getElementById('msg');
function fallback() {{
  const ta = document.createElement('textarea'); ta.value = text; document.body.appendChild(ta);
  ta.select(); let ok = false; try {{ ok = document.execCommand('copy'); }} catch (e) {{}}
  document.body.removeChild(ta); msg.textContent = ok ? 'Copied!' : 'Copy failed - select the text and press Ctrl+C';
}}
document.getElementById('cp').onclick = () => {{
  if (navigator.clipboard && window.isSecureContext) {{
    navigator.clipboard.writeText(text).then(() => msg.textContent = 'Copied!', fallback);
  }} else {{ fallback(); }}
}};
</script>"""
    )
    if hasattr(st, "iframe"):  # newer Streamlit: components.v1.html is deprecated
        st.iframe(page, height=60)
    else:  # older Streamlit versions
        components.html(page, height=60)


def render_results(result: dict) -> None:
    st.subheader("🏆 Your top internship matches")
    prof = result["profile"]
    st.caption(
        f"Profile understood as — Skills: {', '.join(prof['skills']) or '-'} | Interests: "
        f"{', '.join(prof['interests']) or '-'} | Preferred city: {prof['preferred_location'] or '-'} | "
        f"Preferred mode: {prof['preferred_mode'] or '-'}  ·  Deadlines checked against {result['today']}."
    )
    for w in result["warnings"]:
        st.warning(w)
    if len(result["cards"]) < TOP_N:
        st.info(f"Only {len(result['cards'])} valid recommendation(s) were found for your profile.")
    for card in result["cards"]:
        st.markdown(render_card(card), unsafe_allow_html=True)

    st.subheader("✉️ Cover note for your top match")
    top = result["cards"][0]
    st.caption(f"Drafted for **{top['role']} at {top['company']}**. It only uses skills you listed. Review and edit before sending.")
    for w in result["note_warnings"]:
        st.warning(w)
    if result["cover_note"]:
        note = st.text_area("Cover note (editable)", key="cover_note_text", height=260)
        c1, c2 = st.columns([1, 1])
        with c1:
            copy_button(note)
        with c2:
            st.download_button("⬇️ Download as .txt", data=note, file_name="cover_note.txt", mime="text/plain")


def main() -> None:
    st.set_page_config(page_title="Internship Opportunity Matcher", page_icon="🎯", layout="wide")
    st.markdown(CSS, unsafe_allow_html=True)
    st.markdown(
        """<div class="hero"><h1>🎯 AI Internship Opportunity Matcher</h1>
        <p>Describe your skills, interests and preferences in your own words. We remove expired internships,
        rank the best 5 open ones with an explanation, and draft an honest cover note.</p></div>""",
        unsafe_allow_html=True,
    )

    with st.sidebar:
        st.header("ℹ️ About")
        st.write(f"**Model:** `{MODEL_NAME}` via Groq")
        st.write("**Data:** synthetic internships (fictional companies).")
        st.markdown(
            "**Responsible AI**\n- Expired internships are removed with pandas before the AI runs\n"
            "- Every recommended ID is verified against the dataset\n- Ranking ignores gender, college and place of origin\n"
            "- Cover notes use only skills you list\n- Please do not enter real confidential data"
        )

    today = get_today()

    # ---- 1. dataset
    st.subheader("1️⃣ Internship dataset")
    uploaded = st.file_uploader("Upload an internships CSV (optional - the bundled sample is used otherwise)", type=["csv"])
    try:
        df_raw = load_dataset(uploaded.getvalue() if uploaded is not None else None)
        clean = clean_dataframe(df_raw)
    except AppError as exc:
        st.error(f"❌ {exc}")
        st.stop()

    open_df, stats = filter_eligible(clean, today)
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Rows in file", len(df_raw))
    m2.metric("Valid rows", stats["total"])
    m3.metric("Expired (removed)", stats["expired"])
    m4.metric("Open internships", stats["open"])
    if len(df_raw) != stats["total"]:
        st.info(f"{len(df_raw) - stats['total']} row(s) were ignored because of missing/invalid values or duplicate IDs.")
    with st.expander("Preview dataset", expanded=False):
        st.dataframe(df_raw, hide_index=True)

    # ---- 2. profile + preferences
    st.subheader("2️⃣ Your profile")
    left, right = st.columns([3, 2])
    with left:
        student_text = st.text_area(
            "Tell us about your skills, interests and the kind of internship you want",
            height=170, max_chars=MAX_PROFILE_CHARS,
            placeholder="Example: I know Python, SQL and Pandas and I am interested in data analysis and machine learning. "
                        "I would like a remote internship, preferably in Chennai or Bengaluru.",
        )
        student_name = st.text_input("Your name for the cover note (optional)", max_chars=60)
    with right:
        cities = [ANY] + sorted(open_df["city"].unique().tolist())
        city = st.selectbox("City preference", cities)
        mode = st.selectbox("Internship mode", [ANY] + VALID_MODES)
        st.caption("City and mode filters are applied with pandas before the AI is used.")

    go = st.button("🔍 Find my internships", type="primary")

    if go:
        st.session_state.pop("result", None)
        try:
            client = get_client()
            with st.spinner("Analysing your profile and ranking internships..."):
                result = run_pipeline(df_raw, student_text, city, mode, client, today, student_name)
            st.session_state["result"] = result
            st.session_state["cover_note_text"] = result["cover_note"]
        except NoMatchError as exc:
            st.warning(f"😕 {exc}")
        except AppError as exc:
            st.error(f"❌ {exc}")
        except Exception as exc:  # last-resort guard so users never see a raw traceback
            st.error(f"❌ Something went wrong ({type(exc).__name__}). Please try again.")

    if st.session_state.get("result"):
        render_results(st.session_state["result"])


if __name__ == "__main__":
    main()

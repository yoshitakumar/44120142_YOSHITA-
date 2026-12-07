"""Generate the synthetic internships.csv used by the AI-47 project.

All companies are FICTIONAL and all records are synthetic. Deadlines are
generated relative to a reference date, so re-run this script shortly before
a demo / deployment to refresh them:

    python scripts/generate_dataset.py                 # uses today's date
    python scripts/generate_dataset.py --today 2026-12-07
"""
import argparse
import csv
import random
from datetime import date, timedelta
from pathlib import Path

ROLES = {
    "Python Developer": (["Python", "SQL"], ["Django", "Flask", "Git", "REST APIs", "Pandas", "FastAPI"], 8000, 20000),
    "Data Analyst": (["SQL", "Excel"], ["Power BI", "Tableau", "Python", "Statistics", "Data Visualization"], 7000, 18000),
    "AI/ML Intern": (["Python", "Machine Learning"], ["TensorFlow", "Scikit-learn", "Pandas", "NumPy", "Deep Learning", "PyTorch"], 10000, 30000),
    "Web Developer": (["HTML", "CSS", "JavaScript"], ["React", "Node.js", "Git", "Bootstrap", "REST APIs"], 6000, 18000),
    "Cloud Intern": (["AWS", "Linux"], ["Docker", "Networking", "Python", "Terraform", "Azure", "Kubernetes"], 9000, 25000),
    "Cybersecurity Intern": (["Networking", "Linux"], ["Ethical Hacking", "Python", "SIEM", "Cryptography", "Wireshark"], 8000, 22000),
    "Java Developer": (["Java", "SQL"], ["Spring Boot", "Git", "REST APIs", "Hibernate", "Maven"], 8000, 22000),
    "Data Science Intern": (["Python", "Machine Learning"], ["SQL", "Statistics", "Pandas", "Data Visualization", "Scikit-learn"], 10000, 28000),
    "Frontend Developer": (["JavaScript", "React"], ["HTML", "CSS", "TypeScript", "Git", "Tailwind CSS"], 7000, 20000),
    "Backend Developer": (["Node.js", "SQL"], ["MongoDB", "Express", "REST APIs", "Git", "Docker"], 8000, 22000),
    "DevOps Intern": (["Linux", "Docker"], ["Git", "CI/CD", "Jenkins", "AWS", "Kubernetes", "Python"], 9000, 24000),
    "NLP Intern": (["Python", "NLP"], ["Machine Learning", "PyTorch", "Pandas", "Hugging Face", "Deep Learning"], 12000, 30000),
    "Mobile App Developer": (["Flutter", "Dart"], ["Firebase", "Kotlin", "Git", "REST APIs", "Android"], 7000, 20000),
    "UI/UX Design Intern": (["Figma", "UI Design"], ["User Research", "Prototyping", "HTML", "CSS", "Adobe XD"], 5000, 15000),
    "Business Analyst Intern": (["Excel", "SQL"], ["Power BI", "Statistics", "Communication", "Tableau"], 7000, 17000),
}

COMPANIES = [
    "Zenith Analytics", "BlueOrbit Technologies", "NovaStack Labs", "Kaveri Software", "PixelForge Studios",
    "CloudNimbus Solutions", "DataHarbor", "CipherGuard Systems", "Marina Digital", "Vertex Infosys",
    "Lotus Logic", "Orchid AI Labs", "BrightPath Tech", "Quantum Leaf", "SilverLine Networks",
    "Aurora Datacraft", "TerraByte Services", "Nimbus Innovations", "CodeCrest", "InfraWave",
    "Saffron Systems", "Helix Robotics Software", "PrimeLogic Solutions", "Banyan Cloud", "Echo Analytics",
    "Zephyr Apps", "Monsoon Data Works", "Ignite Softworks", "Tamarind Tech", "FinSpark Labs",
    "Vega Cybersecurity", "Ocean Pearl Digital", "Neural Nest", "UrbanGrid Technologies", "Pragati Software",
    "StackRiver", "Mosaic Interactive", "Deccan Dataworks", "Himalaya Infotech", "Cobalt Compute",
    "Kodiak Systems", "Lumen Learning Tech", "Spectrum Soft", "Trident Cloud", "Veda Analytics",
]

CITIES = [
    "Chennai", "Bengaluru", "Hyderabad", "Pune", "Mumbai", "Delhi", "Gurugram", "Noida", "Kochi",
    "Coimbatore", "Ahmedabad", "Kolkata", "Jaipur", "Thiruvananthapuram", "Indore", "Chandigarh",
]
CITY_WEIGHTS = [10, 12, 9, 8, 7, 6, 4, 4, 4, 5, 3, 3, 2, 2, 2, 2]

N_RECORDS = 120
N_TODAY = 4       # deadline == reference date (must be treated as VALID)
N_EXPIRED = 18    # deadline before reference date


def build(today: date, seed: int = 47):
    rng = random.Random(seed)
    role_names = list(ROLES)
    rows = []
    for i in range(1, N_RECORDS + 1):
        role = role_names[(i - 1) % len(role_names)] if i <= 60 else rng.choice(role_names)
        core, extra, lo, hi = ROLES[role]
        n_extra = rng.randint(1, 3)
        skills = core + rng.sample(extra, n_extra)
        mode = rng.choices(["Remote", "Onsite", "Hybrid"], weights=[30, 40, 30])[0]
        city = rng.choices(CITIES, weights=CITY_WEIGHTS)[0]
        stipend = rng.randrange(lo, hi + 1, 1000)
        if mode == "Remote":
            stipend = max(5000, stipend - 2000)
        rows.append({
            "internship_id": f"INT{i:03d}",
            "company": rng.choice(COMPANIES),
            "role": role,
            "skills_required": ";".join(skills),
            "mode": mode,
            "city": city,
            "stipend": stipend,
            "deadline": None,
        })

    order = list(range(N_RECORDS))
    rng.shuffle(order)
    for k, idx in enumerate(order):
        if k < N_TODAY:
            d = today
        elif k < N_TODAY + N_EXPIRED:
            d = today - timedelta(days=rng.randint(1, 45))
        else:
            d = today + timedelta(days=rng.randint(1, 75))
        rows[idx]["deadline"] = d.isoformat()
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--today", default=None, help="reference date YYYY-MM-DD (default: today)")
    ap.add_argument("--out", default=str(Path(__file__).resolve().parent.parent / "data" / "internships.csv"))
    args = ap.parse_args()
    today = date.fromisoformat(args.today) if args.today else date.today()
    rows = build(today)
    with open(args.out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["internship_id", "company", "role", "skills_required",
                                          "mode", "city", "stipend", "deadline"])
        w.writeheader()
        w.writerows(rows)
    print(f"Wrote {len(rows)} rows to {args.out} (reference date {today})")


if __name__ == "__main__":
    main()

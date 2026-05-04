import ollama
import pandas as pd
import json
import time

# ── Config ────────────────────────────────────────────────────────────────────

OUTPUT_CSV   = 'synthetic_survey_2_1000.csv'
OLLAMA_MODEL = 'gemma4:e4b'
BATCH_SIZE   = 15    # responses per call — keep small to avoid truncation

QUESTION = "Would you like to give your institution any other feedback on the teachers on your course programme?"

THEMES = [
    {"name": "Response time of mentors",                "n": 180, "tone": "Negative/frustrated. Mentors take weeks to reply to urgent emails."},
    {"name": "Lack of 1-to-1 interaction",              "n": 150, "tone": "Negative. Mentoring feels like a group broadcast rather than personal support."},
    {"name": "High mentor turnover",                    "n": 120, "tone": "Negative. Annoyed by being assigned three different mentors in one year."},
    {"name": "Accessible & proactive support",          "n": 100, "tone": "Positive. Impressed by mentors who reach out before students ask for help."},
    {"name": "Generic/impersonal advice",               "n": 100, "tone": "Negative. Feel like the mentor is reading from a script or doesn't know them."},
    {"name": "Peer mentoring quality",                  "n": 90, "tone": "Mixed. Some find student mentors helpful; others find them poorly trained."},
    {"name": "Difficulty booking slots",                "n":  80, "tone": "Negative. The booking system is always full or glitches during peak times."},
    {"name": "Industry/Career focus",                   "n":  80, "tone": "Positive. Grateful for mentors with real-world experience and networking tips"},
    {"name": "Support for remote/online students",      "n":  60, "tone": "Negative. Online students feel forgotten or excluded from 'campus-only' support."},
    {"name": "Inconsistent mentor knowledge",           "n":  50, "tone": "Negative. Confused because mentors give advice that contradicts department rules."},
]

# ── Generator ─────────────────────────────────────────────────────────────────

def get_batch(theme: str, tone: str, n: int, institution: int) -> list[str]:
    prompt = f"""Generate exactly {n} unique realistic student survey responses.

Survey question: "{QUESTION}"
Theme: {theme}
Tone: {tone}
Institution: {institution}

Rules:
- One sentence each, 10-20 words
- Every response must be differently worded
- ~70% Dutch, ~30% English, mixed naturally across the list
- Sound like real students, not templates
- No numbers, bullets, or prefixes

Return ONLY a valid JSON array of strings, nothing else:
["First response here.", "Second response here."]"""

    response = ollama.generate(
        model=OLLAMA_MODEL,
        prompt=prompt,
        format='json',
        options={'temperature': 0.9, 'num_predict': 2048}
    )

    raw = response['response'].strip()

    # Gemma sometimes wraps the array in an object like {"responses": [...]}
    # Handle both cases
    parsed = json.loads(raw)
    if isinstance(parsed, dict):
        # Grab the first list value found
        for v in parsed.values():
            if isinstance(v, list):
                return [str(x).strip() for x in v if str(x).strip()]
        return []
    elif isinstance(parsed, list):
        return [str(x).strip() for x in parsed if str(x).strip()]
    return []

# ── Main ──────────────────────────────────────────────────────────────────────

all_rows = []
seen     = set()

print(f"Generating responses with '{OLLAMA_MODEL}'...\n")

for t, theme in enumerate(THEMES):
    name      = theme["name"]
    tone      = theme["tone"]
    target    = theme["n"]
    collected = []
    attempts  = 0

    print(f"[{t+1}/{len(THEMES)}] {name} — need {target}")

    while len(collected) < target and attempts < 15:
        remaining = target - len(collected)
        batch_n   = min(BATCH_SIZE, remaining + 3)
        inst      = (attempts % 2) + 1   # alternate between institution 1 and 2

        try:
            batch = get_batch(name, tone, batch_n, inst)
            added = 0
            for text in batch:
                if len(text) >= 10 and text not in seen and len(collected) < target:
                    seen.add(text)
                    collected.append({"Answer": text, "Institution": inst})
                    added += 1
            print(f"  batch {attempts+1}: +{added}  ({len(collected)}/{target})")

        except json.JSONDecodeError as e:
            print(f"  batch {attempts+1}: JSON parse error — {e}")
        except Exception as e:
            print(f"  batch {attempts+1}: error — {e}")

        attempts += 1

    if len(collected) < target:
        print(f"  warning: only got {len(collected)}/{target} after {attempts} attempts")

    all_rows.extend(collected[:target])
    print(f"  done\n")

# ── Save ──────────────────────────────────────────────────────────────────────

import random
random.shuffle(all_rows)

df = pd.DataFrame(all_rows)
df.insert(0, 'ID', range(1, len(df) + 1))
df.to_csv(OUTPUT_CSV, index=False, sep=';')

print(f"Saved {len(df)} responses → {OUTPUT_CSV}")
print(f"Unique answers: {df['Answer'].nunique()}")
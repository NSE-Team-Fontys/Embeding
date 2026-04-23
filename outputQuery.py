import chromadb
from sentence_transformers import SentenceTransformer
from datetime import datetime
import os

# ── Config ────────────────────────────────────────────────────────────────────

DB_PATH         = './survey_vector_db'
COLLECTION      = 'survey_responses'
EMBEDDING_MODEL = 'BAAI/bge-m3'

SURVEY_QUESTION = "Would you like to give your institution any other feedback on the teachers on your course programme?"

DEFAULT_INSTITUTION = None
THRESHOLD           = 0.6    # only responses at or above this score are exported

EXPORT_DIR = './exports'

# ── Connect ───────────────────────────────────────────────────────────────────

print("Connecting to database...")
client     = chromadb.PersistentClient(path=DB_PATH)
collection = client.get_collection(COLLECTION)
total      = collection.count()
print(f"  {total} responses loaded")

print("Loading embedding model...")
model = SentenceTransformer(EMBEDDING_MODEL)
print("  Ready\n")

os.makedirs(EXPORT_DIR, exist_ok=True)

# ── Search & export ───────────────────────────────────────────────────────────

def search_and_export(query: str, institution: str = None):
    vector = model.encode(query, normalize_embeddings=True).tolist()
    where  = {"institution": institution} if institution else None

    results = collection.query(
        query_embeddings=[vector],
        n_results=total,
        where=where,
        include=["documents", "metadatas", "distances"],
    )

    docs      = results["documents"][0]
    metas     = results["metadatas"][0]
    distances = results["distances"][0]

    # Filter by threshold
    scored = [
        (doc, meta, round(1 - dist, 3))
        for doc, meta, dist in zip(docs, metas, distances)
        if (1 - dist) >= THRESHOLD
    ]

    # Print preview
    inst_label = f"institution {institution}" if institution else "all institutions"
    print(f"\n── \"{query}\"  [{inst_label}]")
    print(f"   {len(scored)} of {total} responses above threshold {THRESHOLD}\n")
    for i, (doc, meta, score) in enumerate(scored[:5], 1):
        inst = meta.get("institution", "?")
        print(f"  {i}. [inst:{inst}] ({score:.2f})  {doc[:80]}")
    if len(scored) > 5:
        print(f"  ... and {len(scored) - 5} more")

    if not scored:
        print("  Nothing to export — try lowering THRESHOLD in config")
        return

    # Build export text
    lines = []
    lines.append(f'Survey question: "{SURVEY_QUESTION}"')
    lines.append(f'Query used: "{query}"')
    if institution:
        lines.append(f"Institution filter: {institution}")
    lines.append(f"Threshold: {THRESHOLD}")
    lines.append(f"Responses retrieved: {len(scored)} of {total}")
    lines.append("")
    lines.append("---")
    for doc, meta, score in scored:
        inst      = meta.get("institution", "?")
        count     = meta.get("count", 1)
        count_str = f" x{count}" if count > 1 else ""
        lines.append(f"[inst:{inst}{count_str}] (score: {score:.2f})")
        lines.append(doc)
        lines.append("")
    lines.append("---")

    # Save
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    safe_query = query[:40].replace(" ", "_").replace("/", "-")
    filename   = f"{EXPORT_DIR}/{timestamp}_{safe_query}.txt"
    with open(filename, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))

    print(f"\n  Exported → {filename}\n")

# ── Interactive loop ──────────────────────────────────────────────────────────

def main():
    print("=" * 60)
    print("Survey Vector DB — Query & Export")
    print("=" * 60)
    print("Commands:")
    print("  Type a query          → search + export to txt for Gemma")
    print("  /inst 1               → filter to institution 1")
    print("  /inst all             → search all institutions")
    print("  /threshold 0.5        → change score cutoff")
    print("  /status               → show current settings")
    print("  /quit                 → exit")
    print("=" * 60 + "\n")

    current_institution = DEFAULT_INSTITUTION
    current_threshold   = THRESHOLD

    while True:
        try:
            raw = input("Query > ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nExiting.")
            break

        if not raw:
            continue

        if raw.startswith("/inst "):
            val = raw[6:].strip()
            if val.lower() == "all":
                current_institution = None
                print("  Institution filter cleared")
            else:
                current_institution = val
                print(f"  Institution set to: {val}")
            continue

        if raw.startswith("/threshold "):
            try:
                current_threshold = float(raw[11:].strip())
                print(f"  Threshold set to: {current_threshold}")
            except ValueError:
                print("  Invalid value")
            continue

        if raw == "/status":
            inst_str = current_institution or "all"
            print(f"  Institution: {inst_str}  |  Threshold: {current_threshold}")
            continue

        if raw in ("/quit", "/exit", "quit", "exit"):
            print("Exiting.")
            break

        search_and_export(raw, institution=current_institution)


if __name__ == "__main__":
    main()
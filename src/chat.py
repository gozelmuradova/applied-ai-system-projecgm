"""
chat.py — Conversational CLI for the RAG-powered Music Recommender.

Flow for each user message:
  1. Parse natural language query for mood/genre hints (keyword extraction)
  2. RAG retrieval  → top-8 candidate songs via TF-IDF cosine similarity
  3. Score / re-rank → top-5 using weighted scoring (recommender.py)
  4. Plain-English explanation printed for each result

Run:
    python -m src.chat
"""

import logging
import re
import sys
from typing import Dict, List, Tuple

from src.recommender import load_songs, score_song
from src.retriever import MusicRetriever

# Logging — writes to music_recommender.log AND stdout at WARNING level
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s — %(message)s",
    handlers=[
        logging.FileHandler("music_recommender.log"),
        logging.StreamHandler(sys.stdout),
    ],
)
# Keep the console clean — only WARNING+ to stdout
logging.getLogger().handlers[1].setLevel(logging.WARNING)
logger = logging.getLogger(__name__)

MOOD_KEYWORDS: Dict[str, str] = {
    "happy": "happy", "joy": "happy", "upbeat": "happy", "fun": "happy",
    "chill": "chill", "relax": "chill", "relaxed": "chill", "calm": "chill",
    "study": "focused", "focus": "focused", "concentrate": "focused", "work": "focused",
    "sad": "sad", "melancholy": "melancholy", "blue": "sad", "heartbreak": "sad",
    "angry": "angry", "intense": "intense", "aggressive": "angry", "hype": "intense",
    "romantic": "romantic", "love": "romantic", "dreamy": "dreamy",
    "moody": "moody", "nostalgic": "nostalgic", "peaceful": "peaceful",
    "euphoric": "euphoric", "confident": "confident",
    "dance": "euphoric", "dancing": "euphoric", "party": "euphoric", "groove": "confident",
    "banger": "confident", "vibe": "happy",
}

GENRE_KEYWORDS: Dict[str, str] = {
    "lofi": "lofi", "lo-fi": "lofi", "lo fi": "lofi",
    "pop": "pop",
    "rock": "rock",
    "jazz": "jazz",
    "classical": "classical",
    "hip hop": "hip-hop", "hiphop": "hip-hop", "rap": "hip-hop",
    "metal": "metal",
    "ambient": "ambient",
    "synthwave": "synthwave", "synth": "synthwave",
    "indie": "indie pop", "indie pop": "indie pop", "indie folk": "indie folk",
    "r&b": "r&b", "rnb": "r&b", "soul": "soul",
    "latin": "latin",
    "electronic": "electronic",
    "country": "country",
    "chillwave": "chillwave",
}

ENERGY_HINTS: Dict[str, float] = {
    "high energy": 0.85, "energetic": 0.85, "pump": 0.90, "gym": 0.90,
    "workout": 0.88, "hype": 0.88,
    "dance": 0.80, "dancing": 0.80, "party": 0.82, "groove": 0.75,
    "banger": 0.88, "club": 0.85,
    "low energy": 0.30, "quiet": 0.28, "soft": 0.30,
    "mid energy": 0.55, "moderate": 0.55,
    "late night": 0.38, "night": 0.42,
    "morning": 0.65, "wake up": 0.72,
}

DANCEABILITY_HINTS: Dict[str, float] = {
    "dance": 0.90, "dancing": 0.90, "party": 0.88, "groove": 0.82,
    "banger": 0.85, "club": 0.88, "latin": 0.90,
}


def _extract_prefs(query: str) -> Dict:
    """
    Lightweight keyword extraction: scan the query for mood, genre,
    and energy hints and return a partial user_prefs dict.
    """
    q = query.lower()
    prefs: Dict = {}

    for kw, mood in MOOD_KEYWORDS.items():
        if re.search(rf"\b{re.escape(kw)}\b", q):
            prefs["mood"] = mood
            break

    for kw, genre in GENRE_KEYWORDS.items():
        if re.search(rf"\b{re.escape(kw)}\b", q):
            prefs["genre"] = genre
            break

    for phrase, energy in ENERGY_HINTS.items():
        if phrase in q:
            prefs["energy"] = energy
            break

    for phrase, dance in DANCEABILITY_HINTS.items():
        if re.search(rf"\b{re.escape(phrase)}\b", q):
            prefs["danceability"] = dance
            break

    # Defaults so score_song always has something to work with
    prefs.setdefault("energy", 0.55)
    prefs.setdefault("valence", 0.60)
    prefs.setdefault("danceability", 0.60)

    logger.info("Extracted prefs from query: %s", prefs)
    return prefs


def _build_explanation(song: Dict, score: float, raw_explanation: str) -> str:
    """Turn the pipe-separated score breakdown into a friendly sentence."""
    parts = []
    if "mood match" in raw_explanation:
        parts.append(f"matches your {song['mood']} mood")
    if "genre match" in raw_explanation:
        parts.append(f"fits your {song['genre']} vibe")
    if "energy proximity" in raw_explanation:
        e = song["energy"]
        level = "high" if e > 0.7 else ("low" if e < 0.4 else "moderate")
        parts.append(f"{level}-energy track")
    if not parts:
        parts.append("solid overall match")
    return ", ".join(parts).capitalize() + f" (score: {score:.1f}/6.5)"


MAX_SCORE = 6.5  # sum of all possible scoring weights


def rag_recommend(
    query: str,
    retriever: MusicRetriever,
    all_songs: List[Dict],
    top_k: int = 5,
    retrieve_k: int = 10,
) -> List[Tuple[Dict, float, str, float]]:
    """
    Full RAG pipeline:
      1. Retrieve top retrieve_k candidates via TF-IDF similarity
      2. Re-rank candidates with weighted score_song()
      3. Attach a confidence score (0–1) to the top result
      4. Return top_k results as (song, score, explanation, confidence)

    Confidence is defined as top_score / MAX_SCORE.
    Values below 0.45 trigger a low-confidence warning in the CLI.
    """
    # Step 1 — Retrieval
    candidates_with_sim = retriever.retrieve(query, k=retrieve_k)
    candidates = [song for song, _sim in candidates_with_sim]
    logger.info("Retrieved %d candidates for query: '%s'", len(candidates), query)

    # Step 2 — Scoring / re-ranking
    user_prefs = _extract_prefs(query)
    scored = []
    for song in candidates:
        score, reasons = score_song(user_prefs, song)
        raw_exp = " | ".join(reasons)
        friendly = _build_explanation(song, score, raw_exp)
        scored.append((song, score, friendly))

    scored.sort(key=lambda x: x[1], reverse=True)
    top = scored[:top_k]

    # Step 3 — Attach confidence (normalised top score)
    top_score = top[0][1] if top else 0.0
    confidence = round(top_score / MAX_SCORE, 2)
    logger.info("Query confidence: %.2f (top score %.2f / %.1f)", confidence, top_score, MAX_SCORE)

    # Return as 4-tuples; confidence is the same for all rows (reflects query quality)
    return [(song, score, exp, confidence) for song, score, exp in top]


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

BANNER = """
╔══════════════════════════════════════════════════════╗
║       🎵  Music Recommender — RAG Chat Mode  🎵      ║
║  Describe what you want to hear and I'll find songs. ║
║  Type  'quit'  or  'exit'  to stop.                 ║
╚══════════════════════════════════════════════════════╝
"""

EXAMPLES = [
    "  • 'something chill for late night studying'",
    "  • 'high energy pop to wake me up'",
    "  • 'sad acoustic songs for a rainy day'",
    "  • 'upbeat latin beats to dance to'",
]


def run_chat(csv_path: str = "data/songs.csv") -> None:
    """Start the interactive chat loop."""
    print(BANNER)
    print("Example queries:")
    print("\n".join(EXAMPLES))
    print()

    # Load data and build retriever once
    try:
        songs = load_songs(csv_path)
    except FileNotFoundError:
        print(f"[ERROR] Could not find '{csv_path}'. Make sure you run from the project root.")
        sys.exit(1)

    retriever = MusicRetriever(songs)
    print(f"Loaded {len(songs)} songs. Retrieval index ready.\n")

    while True:
        try:
            query = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye! 🎶")
            break

        if not query:
            continue
        if query.lower() in {"quit", "exit", "q"}:
            print("Goodbye! 🎶")
            break

        logger.info("User query: '%s'", query)

        try:
            results = rag_recommend(query, retriever, songs)
        except Exception as exc:
            logger.error("Recommendation failed: %s", exc, exc_info=True)
            print("[ERROR] Something went wrong. Please try a different query.\n")
            continue

        if not results:
            print("No matches found. Try describing a mood, genre, or energy level.\n")
            continue

        # Confidence is shared across all results (reflects query match quality)
        confidence = results[0][3]
        conf_bar = "█" * int(confidence * 10) + "░" * (10 - int(confidence * 10))
        conf_label = (
            "🟢 Strong match" if confidence >= 0.75
            else ("🟡 Decent match" if confidence >= 0.45
            else "🔴 Weak match — try adding a mood or genre")
        )

        print(f"\n🎧 Top picks for: \"{query}\"")
        print(f"   Confidence: [{conf_bar}] {confidence:.0%}  {conf_label}")
        print("─" * 56)
        for i, (song, score, explanation, _conf) in enumerate(results, 1):
            print(f"#{i}  {song['title']}  —  {song['artist']}")
            print(f"    Genre: {song['genre']}  |  Mood: {song['mood']}  |  Energy: {song['energy']}")
            print(f"    ↳ {explanation}")
        print("─" * 56 + "\n")


if __name__ == "__main__":
    run_chat()
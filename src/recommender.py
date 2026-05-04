"""
recommender.py — Core scoring and recommendation logic.

The RAG pipeline calls this module AFTER retrieval:
  retrieved candidates → score_song() → rank → explain → return top-k

The Recommender class uses Song / UserProfile dataclasses (required by
existing tests in tests/test_recommender.py).

The dict-based load_songs / score_song / recommend_songs functions are
used by the chat interface and main.py.
"""

import csv
import logging
from dataclasses import dataclass
from typing import List, Dict, Tuple

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Dataclasses (required by tests/test_recommender.py)
# ---------------------------------------------------------------------------

@dataclass
class Song:
    """Represents a song and its audio attributes."""
    id: int
    title: str
    artist: str
    genre: str
    mood: str
    energy: float
    tempo_bpm: float
    valence: float
    danceability: float
    acousticness: float


@dataclass
class UserProfile:
    """Represents a user's taste preferences."""
    favorite_genre: str
    favorite_mood: str
    target_energy: float
    likes_acoustic: bool


# ---------------------------------------------------------------------------
# OOP Recommender (required by tests/test_recommender.py)
# ---------------------------------------------------------------------------

class Recommender:
    """
    OOP wrapper around the scoring logic.
    Required by tests/test_recommender.py.
    """

    def __init__(self, songs: List[Song]):
        self.songs = songs

    def _score(self, user: UserProfile, song: Song) -> float:
        score = 0.0
        if song.mood == user.favorite_mood:
            score += 2.0
        if song.genre == user.favorite_genre:
            score += 1.5
        score += 1.5 * (1 - abs(song.energy - user.target_energy))
        score += 1.0 * (1 - abs(song.valence - 0.7))   # neutral valence target
        score += 0.5 * (1 - abs(song.danceability - 0.65))
        # Acoustic bonus/penalty
        if user.likes_acoustic and song.acousticness > 0.6:
            score += 0.3
        elif not user.likes_acoustic and song.acousticness < 0.3:
            score += 0.2
        return score

    def recommend(self, user: UserProfile, k: int = 5) -> List[Song]:
        """Return top-k Song objects sorted by score descending."""
        ranked = sorted(self.songs, key=lambda s: self._score(user, s), reverse=True)
        return ranked[:k]

    def explain_recommendation(self, user: UserProfile, song: Song) -> str:
        """Return a human-readable explanation for why this song was recommended."""
        parts = []
        if song.mood == user.favorite_mood:
            parts.append(f"mood matches your preference for '{user.favorite_mood}'")
        if song.genre == user.favorite_genre:
            parts.append(f"genre matches your preference for '{user.favorite_genre}'")
        energy_diff = abs(song.energy - user.target_energy)
        if energy_diff < 0.15:
            parts.append("energy level is very close to your target")
        elif energy_diff < 0.30:
            parts.append("energy level is fairly close to your target")
        else:
            parts.append("energy level differs from your target")
        if user.likes_acoustic and song.acousticness > 0.6:
            parts.append("has the acoustic sound you like")
        if not parts:
            parts.append("general catalog match")
        return "; ".join(parts).capitalize() + "."


# ---------------------------------------------------------------------------
# Dict-based functions (used by chat.py, main.py, and RAG pipeline)
# ---------------------------------------------------------------------------

def load_songs(csv_path: str) -> List[Dict]:
    """Load songs from a CSV file; numeric fields are cast to float/int."""
    songs = []
    try:
        with open(csv_path, newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                row["id"] = int(row["id"])
                row["energy"] = float(row["energy"])
                row["tempo_bpm"] = float(row["tempo_bpm"])
                row["valence"] = float(row["valence"])
                row["danceability"] = float(row["danceability"])
                row["acousticness"] = float(row["acousticness"])
                songs.append(row)
        logger.info("Loaded %d songs from '%s'.", len(songs), csv_path)
    except FileNotFoundError:
        logger.error("Songs file not found: %s", csv_path)
        raise
    return songs


def score_song(user_prefs: Dict, song: Dict) -> Tuple[float, List[str]]:
    """
    Score a single song against user preferences.

    Scoring weights:
        Mood match      : +2.0 (exact)
        Genre match     : +1.5 (exact)
        Energy proximity: up to +1.5
        Valence proximity: up to +1.0
        Danceability    : up to +0.5
    Max possible: 6.5
    """
    score = 0.0
    reasons = []

    if song.get("mood") == user_prefs.get("mood"):
        score += 2.0
        reasons.append("mood match (+2.0)")

    if song.get("genre") == user_prefs.get("genre"):
        score += 1.5
        reasons.append("genre match (+1.5)")

    if "energy" in user_prefs and "energy" in song:
        e = 1.5 * (1 - abs(song["energy"] - user_prefs["energy"]))
        score += e
        reasons.append(f"energy proximity (+{e:.2f})")

    if "valence" in user_prefs and "valence" in song:
        v = 1.0 * (1 - abs(song["valence"] - user_prefs["valence"]))
        score += v
        reasons.append(f"valence proximity (+{v:.2f})")

    if "danceability" in user_prefs and "danceability" in song:
        d = 0.5 * (1 - abs(song["danceability"] - user_prefs["danceability"]))
        score += d
        reasons.append(f"danceability proximity (+{d:.2f})")

    logger.debug("Scored '%s': %.2f", song.get("title", "?"), score)
    return score, reasons


def recommend_songs(
    user_prefs: Dict,
    songs: List[Dict],
    k: int = 5,
) -> List[Tuple[Dict, float, str]]:
    """
    Score all songs, rank descending, return top-k as
    (song_dict, score, explanation_string) tuples.
    """
    scored = []
    for song in songs:
        score, reasons = score_song(user_prefs, song)
        explanation = " | ".join(reasons) if reasons else "no strong match"
        scored.append((song, score, explanation))

    scored.sort(key=lambda x: x[1], reverse=True)
    return scored[:k]
"""
main.py — Entry point for the Music Recommender Simulation.

Modes:
    python -m src.main          → runs preset profiles (original behaviour)
    python -m src.main --chat   → launches RAG-powered conversational mode
"""

import argparse
import logging
import sys

from src.recommender import load_songs, recommend_songs

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s — %(message)s",
    handlers=[
        logging.FileHandler("music_recommender.log"),
        logging.StreamHandler(sys.stdout),
    ],
)
logging.getLogger().handlers[1].setLevel(logging.WARNING)
logger = logging.getLogger(__name__)


def run_profile(label: str, user_prefs: dict, songs: list) -> None:
    print(f"\n{'=' * 50}")
    print(f"Profile: {label}")
    print(f"{'=' * 50}")
    recommendations = recommend_songs(user_prefs, songs, k=5)
    print("-" * 50)
    for i, rec in enumerate(recommendations, 1):
        song, score, explanation = rec
        print(f"#{i} {song['title']} by {song['artist']}")
        print(f"    Score : {score:.2f} / 6.5")
        print(f"    Why   : {explanation}")
    print("-" * 50)


def main() -> None:
    parser = argparse.ArgumentParser(description="Music Recommender Simulation")
    parser.add_argument(
        "--chat",
        action="store_true",
        help="Launch RAG-powered conversational mode",
    )
    args = parser.parse_args()

    if args.chat:
        from src.chat import run_chat
        run_chat()
        return

    # --- Original profile-based runner ---
    songs = load_songs("data/songs.csv")

    profiles = [
        ("High-Energy Pop", {
            "genre": "pop", "mood": "happy",
            "energy": 0.90, "valence": 0.80, "danceability": 0.85,
        }),
        ("Chill Lofi", {
            "genre": "lofi", "mood": "chill",
            "energy": 0.40, "valence": 0.60, "danceability": 0.62,
        }),
        ("Deep Intense Rock", {
            "genre": "rock", "mood": "intense",
            "energy": 0.91, "valence": 0.40, "danceability": 0.65,
        }),
        ("Adversarial - High Energy but Sad", {
            "genre": "indie folk", "mood": "sad",
            "energy": 0.90, "valence": 0.25, "danceability": 0.80,
        }),
    ]

    for label, prefs in profiles:
        run_profile(label, prefs, songs)


if __name__ == "__main__":
    main()
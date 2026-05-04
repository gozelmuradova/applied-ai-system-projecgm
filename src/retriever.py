"""
retriever.py — RAG component for the Music Recommender.

Converts each song's metadata into a text document, builds a TF-IDF index,
and retrieves the most semantically similar songs for a free-text user query.

The retrieved songs are then passed to the scorer (recommender.py) for
final ranking — this is the Retrieval-Augmented Generation (RAG) pattern:
  user query → retrieve candidates → score/rank → explain → output
"""

import logging
from typing import List, Dict, Tuple

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np

logger = logging.getLogger(__name__)


def _song_to_document(song: Dict) -> str:
    """
    Convert a song dict into a plain-text document for TF-IDF indexing.

    We describe numeric features (energy, valence, danceability) in words
    so the vectorizer can match natural language queries like "high energy"
    or "something chill and acoustic".
    """
    energy = float(song["energy"])
    valence = float(song["valence"])
    danceability = float(song["danceability"])
    acousticness = float(song["acousticness"])

    energy_word = "high-energy" if energy > 0.6 else ("mid-energy" if energy > 0.35 else "low-energy")
    valence_word = "positive uplifting" if valence > 0.65 else ("neutral" if valence > 0.4 else "dark melancholic")
    dance_word = "danceable" if danceability > 0.65 else ("moderate rhythm" if danceability > 0.45 else "non-danceable")
    acoustic_word = "acoustic" if acousticness > 0.6 else ("semi-acoustic" if acousticness > 0.3 else "electronic produced")

    doc = (
        f"{song['title']} {song['artist']} "
        f"{song['genre']} {song['mood']} "
        f"{energy_word} {valence_word} {dance_word} {acoustic_word} "
        f"tempo {song['tempo_bpm']} bpm"
    )
    logger.debug("Document for '%s': %s", song["title"], doc)
    return doc


class MusicRetriever:
    """
    TF-IDF based retriever that indexes all songs and retrieves the
    top-k most relevant ones for a free-text query.

    Usage:
        retriever = MusicRetriever(songs)
        candidates = retriever.retrieve("late night study chill beats", k=8)
    """

    def __init__(self, songs: List[Dict]):
        if not songs:
            raise ValueError("Cannot build retriever with an empty song list.")

        self.songs = songs
        self.vectorizer = TfidfVectorizer(
            ngram_range=(1, 2),   # unigrams + bigrams catch "high energy"
            stop_words="english",
            min_df=1,
        )

        documents = [_song_to_document(s) for s in songs]
        self.song_matrix = self.vectorizer.fit_transform(documents)
        logger.info("MusicRetriever indexed %d songs.", len(songs))

    def retrieve(self, query: str, k: int = 8) -> List[Tuple[Dict, float]]:
        """
        Return the top-k songs most similar to the query, as
        (song_dict, similarity_score) tuples sorted descending.

        Args:
            query: Free-text description, e.g. "something sad and acoustic"
            k:     Number of candidates to return (before re-ranking)

        Returns:
            List of (song, cosine_similarity) tuples.
        """
        if not query or not query.strip():
            logger.warning("Empty query received; returning first %d songs.", k)
            return [(s, 0.0) for s in self.songs[:k]]

        query_vec = self.vectorizer.transform([query.lower()])
        sims = cosine_similarity(query_vec, self.song_matrix).flatten()

        # Pair each song with its similarity score
        scored = [(self.songs[i], float(sims[i])) for i in range(len(self.songs))]
        scored.sort(key=lambda x: x[1], reverse=True)

        top_k = scored[:k]
        logger.info(
            "Query '%s' → top match: '%s' (sim=%.3f)",
            query, top_k[0][0]["title"], top_k[0][1]
        )
        return top_k
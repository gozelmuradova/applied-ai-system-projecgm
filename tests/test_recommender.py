"""
test_retriever.py — Reliability tests for the RAG retrieval component.

Tests verify:
  - The retriever returns the expected number of results
  - Relevant songs surface for clear queries (chill, high-energy, etc.)
  - Empty / nonsense queries are handled gracefully (no crash)
  - Retrieval scores are in [0, 1] (valid cosine similarity range)
  - A genre-specific query surfaces songs of that genre in top results
"""

import pytest
from src.retriever import MusicRetriever, _song_to_document


SAMPLE_SONGS = [
    {
        "id": 1, "title": "Sunrise City", "artist": "Neon Echo",
        "genre": "pop", "mood": "happy",
        "energy": 0.82, "tempo_bpm": 118.0, "valence": 0.84,
        "danceability": 0.79, "acousticness": 0.18,
    },
    {
        "id": 2, "title": "Midnight Coding", "artist": "LoRoom",
        "genre": "lofi", "mood": "chill",
        "energy": 0.42, "tempo_bpm": 78.0, "valence": 0.56,
        "danceability": 0.62, "acousticness": 0.71,
    },
    {
        "id": 3, "title": "Storm Runner", "artist": "Voltline",
        "genre": "rock", "mood": "intense",
        "energy": 0.91, "tempo_bpm": 152.0, "valence": 0.48,
        "danceability": 0.66, "acousticness": 0.10,
    },
    {
        "id": 4, "title": "Library Rain", "artist": "Paper Lanterns",
        "genre": "lofi", "mood": "chill",
        "energy": 0.35, "tempo_bpm": 72.0, "valence": 0.60,
        "danceability": 0.58, "acousticness": 0.86,
    },
    {
        "id": 5, "title": "Gym Hero", "artist": "Max Pulse",
        "genre": "pop", "mood": "intense",
        "energy": 0.93, "tempo_bpm": 132.0, "valence": 0.77,
        "danceability": 0.88, "acousticness": 0.05,
    },
    {
        "id": 13, "title": "Raindrop Sonata", "artist": "Clara Voss",
        "genre": "classical", "mood": "peaceful",
        "energy": 0.22, "tempo_bpm": 58.0, "valence": 0.74,
        "danceability": 0.38, "acousticness": 0.97,
    },
]


@pytest.fixture
def retriever():
    return MusicRetriever(SAMPLE_SONGS)


#
# Basic contract tests

def test_retrieve_returns_correct_count(retriever):
    results = retriever.retrieve("chill lofi beats", k=3)
    assert len(results) == 3, "Should return exactly k results"


def test_retrieve_returns_tuples(retriever):
    results = retriever.retrieve("happy pop song", k=2)
    for item in results:
        assert isinstance(item, tuple) and len(item) == 2, \
            "Each result should be a (song_dict, float) tuple"


def test_similarity_scores_in_valid_range(retriever):
    results = retriever.retrieve("high energy gym workout", k=5)
    for _song, sim in results:
        assert 0.0 <= sim <= 1.0, f"Similarity {sim} out of [0,1] range"


def test_retrieve_all_songs_when_k_equals_total(retriever):
    results = retriever.retrieve("music", k=len(SAMPLE_SONGS))
    assert len(results) == len(SAMPLE_SONGS)


# Relevance tests

def test_chill_query_surfaces_lofi(retriever):
    """Lofi songs should appear in top-3 for a chill/study query."""
    results = retriever.retrieve("chill lofi study music", k=3)
    top_genres = [song["genre"] for song, _ in results]
    assert "lofi" in top_genres, \
        f"Expected lofi in top-3, got: {top_genres}"


def test_high_energy_query_surfaces_rock_or_pop(retriever):
    """High-energy queries should surface rock or pop tracks."""
    results = retriever.retrieve("high energy intense workout", k=3)
    top_genres = [song["genre"] for song, _ in results]
    assert any(g in ("rock", "pop") for g in top_genres), \
        f"Expected rock or pop in top-3, got: {top_genres}"


def test_acoustic_query_surfaces_acoustic_songs(retriever):
    """Acoustic queries should surface high-acousticness songs."""
    results = retriever.retrieve("soft acoustic peaceful music", k=3)
    top_acousticness = [song["acousticness"] for song, _ in results]
    assert any(a > 0.6 for a in top_acousticness), \
        f"Expected at least one acoustic song, got acousticness: {top_acousticness}"


def test_empty_query_does_not_crash(retriever):
    """Empty query should return results without raising an exception."""
    results = retriever.retrieve("", k=3)
    assert len(results) == 3, "Should still return k results for empty query"


def test_nonsense_query_does_not_crash(retriever):
    """Totally unrelated query should still return results gracefully."""
    results = retriever.retrieve("xyzzy frobnicate quantum banana", k=3)
    assert len(results) == 3


def test_empty_song_list_raises_value_error():
    """Building a retriever with no songs should raise ValueError."""
    with pytest.raises(ValueError):
        MusicRetriever([])



def test_song_to_document_contains_genre_and_mood():
    song = SAMPLE_SONGS[0]  # pop / happy / high-energy
    doc = _song_to_document(song)
    assert "pop" in doc
    assert "happy" in doc
    assert "high-energy" in doc
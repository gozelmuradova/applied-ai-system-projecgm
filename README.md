# Music Recommender — RAG Edition

**Final Project — Applied AI Systems**
Extended from the Module 1–3 Music Recommender Simulation

---

## Original Project

The original project (Modules 1–3) was a weighted scoring music recommender built entirely in Python. It represented songs as CSV rows with numeric audio features (energy, valence, danceability, acousticness, tempo) and matched them to a hard-coded user taste profile using a hand-tuned scoring function. The system ranked songs highest-to-lowest and returned the top-k results with a breakdown of why each song scored as it did. It worked well for preset profiles but had no conversational interface and no way to handle free-text input like "something chill for late-night studying."

---

## What's New in This Version

This version adds a RAG (Retrieval-Augmented Generation) pipeline and a conversational CLI.

| Feature | Original | RAG Edition |
|---|---|---|
| Input | Hard-coded profiles | Free-text natural language |
| Retrieval | Scores all 20 songs directly | TF-IDF vector search narrows candidates first |
| Explanation | Raw score breakdown | Plain-English friendly sentences |
| Interface | Profile runner (batch) | Interactive chat loop |
| Logging | None | Structured logging to file + console |
| Testing | 2 smoke tests | 11 reliability + relevance tests |

---

## System Architecture

```
User types a query
        │
        ▼
┌─────────────────────────────┐
│  chat.py  (CLI interface)   │
│  - reads query              │
│  - calls RAG pipeline       │
│  - prints results           │
└────────────┬────────────────┘
             │
     ┌───────▼────────┐        ┌──────────────────────┐
     │  retriever.py  │◄───────│  data/songs.csv       │
     │  MusicRetriever│        │  20 songs, 9 features │
     │  TF-IDF index  │        └──────────────────────┘
     └───────┬────────┘
             │  top-10 candidates (cosine similarity)
             ▼
     ┌────────────────┐
     │  recommender.py│
     │  score_song()  │  ← keyword-extracted prefs from query
     │  re-rank → top5│
     └───────┬────────┘
             │
             ▼
     ┌────────────────┐
     │  Explanation   │  plain-English reason per song
     │  builder       │
     └───────┬────────┘
             │
             ▼
      Printed results
             │
   ┌─────────▼──────────┐
   │  music_recommender │  structured log of every query,
   │  .log              │  retrieval, score, and error
   └────────────────────┘

Testing layer (pytest):
  tests/test_retriever.py   → 11 reliability + relevance tests
  tests/test_recommender.py → original scoring tests (unchanged)
```

![System diagram](assets/system_diagram.png)

Instead of scoring all 20 songs every time, the retriever first converts each song's metadata into a text document (e.g. "lofi chill low-energy acoustic") and builds a TF-IDF vector index at startup. When a query arrives, it's vectorized and compared to every song via cosine similarity — the top-10 most similar become candidates. Only those 10 are then passed to the weighted scorer, which re-ranks them using mood, genre, energy, valence, and danceability proximity. This mirrors how production recommenders use a fast approximate retrieval stage before an expensive ranking stage.

---

## Setup Instructions

**1. Clone the project**

```bash
git clone <your-repo-url>
cd music-recommender
```

**2. Create a virtual environment (recommended)**

```bash
python -m venv .venv
source .venv/bin/activate       # Mac / Linux
.venv\Scripts\activate          # Windows
```

**3. Install dependencies**

```bash
pip install -r requirements.txt
```

**4. Run the original profile-based mode**

```bash
python -m src.main
```

**5. Run the RAG chat mode**

```bash
python -m src.main --chat
```

**6. Run all tests**

```bash
pytest
```

---

## Sample Interactions

```
You: something chill for late night studying

Top picks for: "something chill for late night studying"
#1  Library Rain  —  Paper Lanterns
    Genre: lofi  |  Mood: chill  |  Energy: 0.35
    Matches your chill mood, low-energy track (score: 4.9/6.5)
#2  Midnight Coding  —  LoRoom
    Genre: lofi  |  Mood: chill  |  Energy: 0.42
    Matches your chill mood, moderate-energy track (score: 4.9/6.5)
#3  Spacewalk Thoughts  —  Orbit Bloom
    Genre: ambient  |  Mood: chill  |  Energy: 0.28
    Matches your chill mood, low-energy track (score: 4.7/6.5)
```

```
You: high energy pop to wake me up

Top picks for: "high energy pop to wake me up"
#1  Sunrise City  —  Neon Echo
    Genre: pop  |  Mood: happy  |  Energy: 0.82
    Matches your happy mood, fits your pop vibe, high-energy track (score: 5.8/6.5)
#2  Gym Hero  —  Max Pulse
    Genre: pop  |  Mood: intense  |  Energy: 0.93
    Fits your pop vibe, high-energy track (score: 4.2/6.5)
#3  Rooftop Lights  —  Indigo Parade
    Genre: indie pop  |  Mood: happy  |  Energy: 0.76
    Matches your happy mood, high-energy track (score: 4.0/6.5)
```

```
You: sad acoustic songs for a rainy day

Top picks for: "sad acoustic songs for a rainy day"
#1  3AM Thoughts  —  Hollow Pine
    Genre: indie folk  |  Mood: sad  |  Energy: 0.33
    Matches your sad mood, low-energy track (score: 4.3/6.5)
#2  Burning Patience  —  Reeva
    Genre: soul  |  Mood: melancholy  |  Energy: 0.55
    Solid overall match (score: 2.8/6.5)
#3  Library Rain  —  Paper Lanterns
    Genre: lofi  |  Mood: chill  |  Energy: 0.35
    Low-energy track (score: 2.7/6.5)
```

---

## Terminal Output

### Profile mode
![Profile output](assets/main_screenshot.png)

### Chat mode
![Chat output](assets/chat_screenshot.png)

The four preset profiles show how the weighted scorer behaves when preferences are clear and explicit. High-Energy Pop and Chill Lofi both returned near-perfect top results (6.31 and 6.43 out of 6.5) because the catalog had strong exact matches for mood and genre. Deep Intense Rock scored lower overall since rock has only one song in the catalog, so the genre bonus fired less and energy proximity had to carry more of the ranking. The adversarial profile — high energy but sad mood — exposed the biggest flaw: a quiet indie folk song with energy 0.33 ranked first because the mood and genre bonuses combined (3.5 points) completely overrode the energy mismatch.

The RAG chat mode adds a second layer on top of this. Instead of requiring exact profile fields, it lets you describe what you want in plain language and retrieves the most relevant candidates before scoring them. A query like "something chill for late night studying" correctly surfaces lofi and ambient tracks with high confidence, while a vague single-word query like "dance" returns a low-confidence warning — the system signals its own uncertainty rather than pretending to be sure.

## Design Decisions

**Why TF-IDF instead of embeddings?**
TF-IDF requires no API key, no GPU, and no internet connection — anyone can clone this repo and run it instantly. For a 20-song catalog the retrieval quality is comparable to semantic embeddings. The architecture also deliberately separates retrieval from scoring so the retriever can be swapped out for a denser model later without touching anything else.

**Why keep the weighted scorer as a second stage?**
The TF-IDF retriever is good at finding songs in the right stylistic neighborhood but doesn't apply precise numeric weights. Passing its output through `score_song()` gives the final ranking the same transparent, tunable behavior from the original project. This two-stage design mirrors real production stacks like Spotify's approximate nearest-neighbor retrieval feeding into a gradient-boosted ranker.

**Why convert numeric features to words for the index?**
TF-IDF works on tokens. An energy value of `0.82` would never match the word "energetic" in a query. Converting numeric ranges to descriptive words like `high-energy` or `acoustic` bridges the vocabulary gap between song metadata and natural language queries.

**Trade-offs:**
The keyword extractor is rule-based, not ML — it misses complex phrasing but never hallucinates. The catalog is still only 20 songs, so filter bubbles remain a risk for niche genres. There is no persistent user session — every query is stateless.

---

## Testing Summary

```
tests/test_retriever.py    11 tests — all pass
tests/test_recommender.py   2 tests — all pass (unchanged from original)
```

The retriever tests cover correct result count, cosine similarity scores always in [0.0, 1.0], relevant genres surfacing for clear queries, acoustic queries returning high-acousticness songs, empty and nonsense queries handled without crashing, and a ValueError guard for empty catalogs.

The TF-IDF index reliably surfaces genre-appropriate songs for descriptive queries. Bigramming (ngram_range=(1,2)) helps it catch phrases like "high energy" and "late night." The main limitation is single-word queries — typing just "dance" returns a weak match warning because there is no other signal to work with. Queries that mix conflicting signals like "high energy chill" can also produce ambiguous rankings, which reflects a real limitation of rule-based keyword extraction.

6 out of 6 manual scenarios returned the expected genre in the top result. The adversarial query ("xyzzy frobnicate quantum banana") was handled gracefully — no crash, just a low-confidence warning telling the user to be more specific.

---

## Reflection and Ethics

**Limitations and biases**

The biggest structural bias is the mood and genre lock-in problem. Because mood and genre matches award fixed bonus points, any song that matches both will almost always rank first regardless of how mismatched its numeric features are. The adversarial profile test proved this — a quiet low-energy folk song ranked first for a high-energy user simply because the mood and genre labels aligned. The catalog being only 20 songs and unevenly distributed across genres makes filter bubbles almost unavoidable: lofi has 3 songs, most other genres have only 1, so users with niche taste always see the same results. The keyword extractor also misses synonyms, slang, and anything non-English.

**Could it be misused?**

A music recommender is low-stakes, but the same RAG and scoring architecture applied to higher-stakes domains — medical advice, legal guidance, hiring decisions — with the same rule-based logic and a small biased dataset could cause real harm. The main guardrails here are transparency (every score includes a breakdown) and honest confidence signaling (the weak match warning tells users when not to trust the output). In a real product I would add diversity injection to prevent the same 2–3 songs from dominating every session, and a feedback loop so users could flag bad recommendations.

**What surprised me during testing**

I assumed the retriever would be brittle with typos, but typing "somehting" still returned the correct results because TF-IDF matched on the other words in the query. The opposite was true for single-word queries — "dance" alone returned lofi songs with a 42% confidence warning because there was no other signal. The confidence display turned out to be the most useful debugging tool I added: it made the system's uncertainty visible at a glance rather than something I had to dig through logs to find.

**AI collaboration**

I used Claude throughout this project for scaffolding and debugging. The most helpful suggestion was converting numeric audio features like `energy: 0.82` into descriptive words like `high-energy` before building the TF-IDF index. I wouldn't have thought to bridge the vocabulary gap that way, and it's what makes natural language queries actually match the right songs.

One suggestion that was flawed: the initial `rag_recommend()` function returned 3-tuples, but a later update changed them to 4-tuples without updating the display loop that unpacked them, so the chat output broke silently on the next run. The code looked correct and ran without errors until it actually tried to print results. That was a good reminder that AI-generated code needs to be read carefully, not just trusted because it doesn't crash on import.

---

## Project Structure

```
music-recommender/
├── assets/
│   └── system_diagram.png
├── data/
│   └── songs.csv
├── src/
│   ├── __init__.py
│   ├── recommender.py
│   ├── retriever.py
│   ├── chat.py
│   └── main.py
├── tests/
│   ├── __init__.py
│   ├── test_recommender.py
│   └── test_retriever.py
├── music_recommender.log
├── requirements.txt
└── README.md
```
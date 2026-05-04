# Model Card: Music Recommender Simulation

## 1. Model Name

VibeFinder 1.0 — RAG Edition

---

## 2. Intended Use

This recommender suggests 5 songs from a 20-song catalog based on a user's preferred genre, mood, energy, valence, and danceability. In its original form it accepted hard-coded user profiles; the RAG edition accepts free-text descriptions like "something chill for late-night studying" and finds the best matches using a two-stage retrieval and scoring pipeline.

It assumes the user has a single, consistent taste profile within a session. There is no memory between queries. This is for classroom exploration only, not for real users or production deployment.

---

## 3. How the Model Works

Each song gets a score based on how well it matches what the user wants. If the mood matches exactly, the song gets a big bonus. If the genre matches, it gets a smaller bonus. For numeric features like energy and valence, the score is based on closeness — a song very close to your target energy scores nearly full points, while one far away scores almost nothing. All the points are added up, songs are sorted highest to lowest, and the top 5 are returned.

The RAG edition adds a step before scoring. When a user types something like "upbeat latin beats," the system first converts every song's tags into a short text description and finds the 10 most similar songs using a technique that measures word overlap. Only those 10 candidates are then passed to the scorer. This means the system can handle natural language instead of requiring exact profile fields — but it still relies on the same weighted scoring logic underneath.

---

## 4. Data

The catalog has 20 songs. The original 10 came with the starter project and cover pop, lofi, rock, ambient, jazz, synthwave, and indie pop. I added 10 more to include r&b, hip-hop, classical, metal, indie folk, latin, electronic, country, soul, and chillwave. Moods represented include happy, chill, intense, relaxed, focused, moody, romantic, confident, peaceful, angry, sad, euphoric, nostalgic, melancholy, and dreamy.

The dataset skews toward Western genres and does not represent global music styles like afrobeats, k-pop, or reggae. Lofi is the most represented genre with 3 songs; most others have only 1, which creates an uneven distribution that affects recommendation diversity.

---

## 5. Strengths

The system works best when the user has a clear, specific taste. The Chill Lofi and Deep Intense Rock profiles both produced near-perfect top results (6.43 and 6.31 out of 6.5) because the catalog had strong exact matches for mood and genre. The scoring is fully transparent — every recommendation includes an explanation of exactly why it ranked where it did, which makes it easy to understand and audit.

The RAG chat mode adds flexibility. Queries like "something chill for late night studying" correctly surface lofi and ambient tracks with high confidence, and the system handles typos gracefully because TF-IDF matches on all the other words in the query even when one is misspelled.

---

## 6. Limitations and Bias

The system has a strong mood and genre lock-in problem. Because mood and genre matches award fixed bonus points (2.0 and 1.5), a song that matches both will almost always rank first regardless of how far off its numeric features are. The adversarial profile proved this — a quiet low-energy folk song ranked first for a user who wanted high-energy music simply because the mood and genre labels matched.

The catalog is too small and unevenly distributed to avoid filter bubbles. A lofi user will always see the same 2-3 songs with very little variety. The system also treats all users identically with no concept of context — a user who wants chill music at midnight and high-energy music at the gym gets the same static profile for both.

In the RAG mode, single-word queries like "dance" produce weak results because there is not enough signal for the keyword extractor to work with. The system flags this with a low-confidence warning, but it still returns results rather than asking for clarification.

---

## 7. Evaluation

I tested four user profiles: High-Energy Pop, Chill Lofi, Deep Intense Rock, and an adversarial profile (high energy but sad mood). I also ran 6 free-text queries through the RAG chat mode and checked whether the top result matched the expected genre.

The Chill Lofi and Deep Intense Rock profiles returned results that matched intuition. The High-Energy Pop profile surfaced Sunrise City at #1, which makes sense, but Gym Hero only appeared at #3 because it missed the mood match despite being the most energetic pop song in the catalog.

The biggest surprise was the adversarial profile. Asking for high energy (0.90) but a sad mood returned 3AM Thoughts as #1 — a quiet indie folk song with energy of only 0.33. The mood and genre bonus combined (3.5 points) completely overrode the energy mismatch. In the RAG chat mode, 5 out of 6 queries returned the expected genre in the top result. The one exception was the nonsense query, which correctly returned a low-confidence warning instead of a confident wrong answer.

I also ran a weight shift experiment — doubling energy weight and halving genre weight — which caused rankings to shift noticeably, confirming the weights have a real and meaningful effect on output.

---

## 8. Future Work

- Add diversity enforcement so the top 5 always includes at least 3 different genres
- Support multiple mood preferences instead of one, such as "chill or focused"
- Replace fixed label bonuses with soft similarity scores so mood and genre do not completely dominate numeric features
- Expand the catalog significantly — 20 songs is too small to avoid repetition
- Add a feedback loop so users can flag bad recommendations and improve results over time

---

## 9. Personal Reflection

Building this made me realize how much hidden influence the weight values have. Small changes to a number like genre weight visibly changed which songs appeared in the top 5, which means real platforms like Spotify are making similar choices at massive scale — and those choices shape what music millions of people ever discover.

The adversarial experiment was the most interesting part. I expected the system to at least partially respect the high energy preference, but the mood bonus was so strong it overrode everything else. That made me think about how real apps might similarly lock users into a vibe they expressed once, even if their actual needs in the moment are different.

Adding the RAG layer made that problem more visible, not less. When a user types "something to dance to" and gets lofi songs back with a 42% confidence warning, the system is at least honest about not knowing. That kind of transparency felt more responsible than silently returning a confident wrong answer.
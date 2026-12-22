"""Score every candidate cheaply on the CPU, then promote the best ones to a reading, in order.

Modules, in the order one `collect` run uses them (screening_stage.py drives them):
    embedding_model_registry  the pinned sentence-embedding models: files, sha256 hashes, pooling, query instruction
    text_embedders            the in-process ONNX embedder (CPU) and a word-hashing stand-in for offline tests
    embedding_cache           vectors cached in SQLite by model identity and text hash
    phrase_matching           the lexical signal: approved phrases found verbatim (catches exact terms like "Dafny")
    topic_screening_profiles  what each topic is scored against: question text, active seeds, phrases, fingerprint
    screening_score           the pure combination of signals: documented normalization, renormalized weights
    feedback_similarity       the signal from the user's verdicts (paperwatch feedback)
    candidate_screening       which candidates need a (re)score, batch embedding, and storing the text signals
    lexical_relevance         BM25 against the topic's words within the pool
    discovery_evidence        independent discovery routes and routes tied to the topic's seeds and phrases
    citation_prior            citations compared with pool papers of similar age
    signal_normalization      each signal as its percentile within the topic's pool, so signals and topics compare
    signal_fusion             weighted and reciprocal rank fusion
    learned_fusion            per-topic weights fitted on labels, behind an evidence gate
    candidate_ranking         every topic's pool: all signals, percentiles, the fused score
    near_duplicates           how similar a candidate is to the papers already taken, over the cached embeddings
    promotion_selection       the day's reading slots, divided across the topics
    rated_promotion_selection the pure rule that fills them: the abstract's rating first, then the fused score
    review_promotion          promotion in the database: the daily limit, queueing the reading in its priority class
Ordinary Python code owns all of it; no model call is made, and nothing leaves the machine. The model's part, rating
the abstracts of each topic's short list, has its own modules (abstract_triage describes the flow).
"""

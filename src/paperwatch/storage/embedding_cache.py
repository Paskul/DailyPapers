"""Embeddings cached in SQLite by model identity and the sha256 of the exact model input.

A changed text has a new hash, and a changed model has a new identity, so a stale vector is never reused. New vectors
are stored in one short transaction; computing them (paperwatch.models.text_embedders.embed_texts_with_cache) happens
outside it.
"""

from __future__ import annotations

import hashlib
import sqlite3

import numpy as np

from paperwatch.core.clock import utc_now_timestamp
from paperwatch.storage.database import write_transaction

SQLITE_MAXIMUM_PARAMETERS_PER_QUERY = 500


def hash_model_input_text(model_input_text: str) -> str:
    return hashlib.sha256(model_input_text.encode("utf-8")).hexdigest()


def load_cached_vectors(
    connection: sqlite3.Connection, model_identity: str, text_hashes: set[str]
) -> dict[str, np.ndarray]:
    cached_vectors: dict[str, np.ndarray] = {}
    hash_list = sorted(text_hashes)
    for chunk_start in range(0, len(hash_list), SQLITE_MAXIMUM_PARAMETERS_PER_QUERY):
        hash_chunk = hash_list[chunk_start : chunk_start + SQLITE_MAXIMUM_PARAMETERS_PER_QUERY]
        placeholders = ", ".join("?" * len(hash_chunk))
        for vector_row in connection.execute(
            f"""SELECT text_sha256, vector_float32 FROM text_embeddings
                    WHERE embedding_model_identity = ? AND text_sha256 IN ({placeholders})""",  # noqa: S608  # only ? placeholders are interpolated
            (model_identity, *hash_chunk),
        ):
            cached_vectors[vector_row["text_sha256"]] = np.frombuffer(vector_row["vector_float32"], dtype="<f4")
    return cached_vectors


def store_vectors(connection: sqlite3.Connection, model_identity: str, vectors_by_hash: dict[str, np.ndarray]) -> None:
    created_at = utc_now_timestamp()
    with write_transaction(connection):
        connection.executemany(
            """INSERT OR IGNORE INTO text_embeddings (embedding_model_identity, text_sha256, dimensions, vector_float32,
                   created_at) VALUES (?, ?, ?, ?, ?)""",
            [
                (model_identity, text_hash, int(vector.shape[0]), vector.astype("<f4").tobytes(), created_at)
                for text_hash, vector in vectors_by_hash.items()
            ],
        )

"""Help-center search: the articles in help_center/, embedded and stored in SQLite.

Retrieval-augmented generation (RAG) in three steps:

    1. Indexing, done once (python -m support_agent.build_index): every article
       is split into its sections, each section is turned into a vector by an
       embedding model, and the vectors are stored with sqlite-vec.
    2. Searching, on every tool call: the customer's question is turned into a
       vector by the same model, and the closest sections are returned.
    3. Answering: the agent reads those sections as a tool result and answers
       from them. That last step is the model's, not this module's.

Articles live in help_center/<language>/<article>.md. Each "## " heading starts
a section, and a section is one searchable chunk.
"""

from __future__ import annotations

import sqlite3
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Protocol

import httpx2
import sqlite_vec

from support_agent.config import PROJECT_ROOT, load_help_center_settings

ARTICLES_DIR = PROJECT_ROOT / "help_center"
INDEX_PATH = PROJECT_ROOT / "data" / "help_center.db"

# Smaller than the model's 3072 default: Google reports little quality loss,
# and the index stays a fraction of the size.
DIMENSIONS = 768
TOP_K = 3

EMBED_URL = "https://generativelanguage.googleapis.com/v1beta/models/{model}:batchEmbedContents"
# The API takes at most 100 texts per batch request.
BATCH_SIZE = 100
# The free tier allows 100 texts a minute, counted per text, not per request
# (measured 2026-12-06 from a 429 answer). Bulk jobs stay a little under it.
FREE_TIER_TEXTS_PER_MINUTE = 90
# A paced job that still gets a 429 waits a minute and tries again, this many times in all.
RATE_LIMIT_ATTEMPTS = 3


class EmbeddingError(Exception):
    """The embedding service could not turn the texts into vectors."""

    # status_code is None when Gemini could not be reached at all.
    def __init__(self, message: str, status_code: int | None = None):
        super().__init__(message)
        self.status_code = status_code


class HelpCenterError(Exception):
    """The index is missing or was built with a different embedding model."""


@dataclass(frozen=True)
class Chunk:
    """One section of one article: the unit that is embedded and returned."""

    article: str  # file name without .md, the same in every language
    language: str  # es, ja or en
    title: str
    section: str
    text: str

    def text_to_embed(self) -> str:
        # The title and heading give a short section the context it lacks alone.
        return f"{self.title}\n{self.section}\n{self.text}"


class Embedder(Protocol):
    model: str

    def embed(self, texts: list[str], task_type: str) -> list[list[float]]: ...


def load_chunks(root: Path = ARTICLES_DIR) -> list[Chunk]:
    """Read every article and split it into its sections, in a stable order."""
    chunks = []
    for path in sorted(root.glob("*/*.md")):
        chunks.extend(parse_article(path.read_text(encoding="utf-8"), path.stem, path.parent.name))
    return chunks


def parse_article(markdown: str, article: str, language: str) -> list[Chunk]:
    title = ""
    sections: list[tuple[str, list[str]]] = []
    for line in markdown.splitlines():
        if line.startswith("# "):
            title = line[2:].strip()
        elif line.startswith("## "):
            sections.append((line[3:].strip(), []))
        elif line.strip() and sections:
            sections[-1][1].append(line.strip())
    if not title or not sections:
        raise ValueError(f"{language}/{article}.md needs a '# ' title and '## ' sections")
    return [
        Chunk(article, language, title, heading, " ".join(lines))
        for heading, lines in sections
    ]


class GeminiEmbedder:
    """Embeddings from the Gemini API: one HTTP POST per batch of up to 100 texts."""

    name = "gemini"

    def __init__(
        self,
        api_key: str,
        model: str,
        dimensions: int = DIMENSIONS,
        post: Callable[..., httpx2.Response] = httpx2.post,
        timeout_seconds: float = 30.0,
        texts_per_minute: int | None = None,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
    ):
        self._api_key = api_key
        self.model = model
        self.dimensions = dimensions
        self._post = post
        self._timeout_seconds = timeout_seconds
        # Optional pacing for bulk work (indexing, evals). The live tool leaves it
        # off: a customer should get an error, not a minute of silence.
        self._texts_per_minute = texts_per_minute
        self._clock = clock
        self._sleep = sleep
        self._sent: list[tuple[float, int]] = []  # (when, how many texts)

    def embed(self, texts: list[str], task_type: str) -> list[list[float]]:
        """`task_type` is RETRIEVAL_DOCUMENT for articles, RETRIEVAL_QUERY for questions.

        The model places a question and the passage that answers it closer
        together when it is told which one is which.
        """
        batch_size = min(BATCH_SIZE, self._texts_per_minute or BATCH_SIZE)
        vectors = []
        for start in range(0, len(texts), batch_size):
            batch = texts[start : start + batch_size]
            vectors.extend(self._embed_paced(batch, task_type))
        return vectors

    def _embed_paced(self, batch: list[str], task_type: str) -> list[list[float]]:
        for attempt in range(1, RATE_LIMIT_ATTEMPTS + 1):
            self._wait_for_quota(len(batch))
            try:
                return self._embed_batch(batch, task_type)
            except EmbeddingError as error:
                # Only paced (bulk) jobs wait out a rate limit or a network blip;
                # the live tool fails fast.
                retryable = error.status_code in (429, None)
                if not retryable or self._texts_per_minute is None:
                    raise
                if attempt == RATE_LIMIT_ATTEMPTS:
                    raise
                print(f"{error}. Waiting a minute before retrying.", file=sys.stderr)
                self._sleep(60)
        raise AssertionError("unreachable")

    def _wait_for_quota(self, count: int) -> None:
        """Sleep until sending `count` more texts keeps the last minute under the limit."""
        if self._texts_per_minute is None:
            return
        while True:
            now = self._clock()
            self._sent = [(when, sent) for when, sent in self._sent if now - when < 60]
            if sum(sent for _, sent in self._sent) + count <= self._texts_per_minute:
                self._sent.append((now, count))
                return
            self._sleep(self._sent[0][0] + 60 - now)

    def _embed_batch(self, texts: list[str], task_type: str) -> list[list[float]]:
        requests = [
            {
                "model": f"models/{self.model}",
                "content": {"parts": [{"text": text}]},
                "taskType": task_type,
                "outputDimensionality": self.dimensions,
            }
            for text in texts
        ]
        try:
            response = self._post(
                EMBED_URL.format(model=self.model),
                headers={"x-goog-api-key": self._api_key},
                json={"requests": requests},
                timeout=self._timeout_seconds,
            )
        except httpx2.HTTPError as error:
            raise EmbeddingError(f"Could not reach Gemini: {type(error).__name__}") from error

        if response.status_code != 200:
            raise EmbeddingError(
                f"Gemini answered {response.status_code}: {_error_message(response)}",
                status_code=response.status_code,
            )

        embeddings = response.json().get("embeddings") or []
        if len(embeddings) != len(texts):
            raise EmbeddingError(
                f"Gemini returned {len(embeddings)} vectors for {len(texts)} texts",
                status_code=response.status_code,
            )
        return [embedding["values"] for embedding in embeddings]


def _error_message(response: httpx2.Response) -> str:
    try:
        return str(response.json()["error"]["message"])
    except (ValueError, KeyError, TypeError):
        return response.text[:200]


def connect_index(path: Path | str) -> sqlite3.Connection:
    """Open a SQLite database with the sqlite-vec extension loaded."""
    conn = sqlite3.connect(path)
    conn.enable_load_extension(True)
    sqlite_vec.load(conn)
    conn.enable_load_extension(False)
    return conn


def build_index(conn: sqlite3.Connection, chunks: list[Chunk], embedder: Embedder) -> int:
    """Embed every chunk and store it. Replaces whatever the index held before."""
    vectors = embedder.embed([chunk.text_to_embed() for chunk in chunks], "RETRIEVAL_DOCUMENT")
    dimensions = len(vectors[0])

    conn.executescript(
        """
        DROP TABLE IF EXISTS chunks;
        DROP TABLE IF EXISTS chunk_vectors;
        DROP TABLE IF EXISTS index_info;
        CREATE TABLE chunks (
            id INTEGER PRIMARY KEY,
            article TEXT NOT NULL,
            language TEXT NOT NULL,
            title TEXT NOT NULL,
            section TEXT NOT NULL,
            text TEXT NOT NULL
        );
        CREATE TABLE index_info (key TEXT PRIMARY KEY, value TEXT NOT NULL);
        """
    )
    # Cosine distance: only the direction of a vector matters, not its length.
    conn.execute(
        f"CREATE VIRTUAL TABLE chunk_vectors USING vec0("
        f"id INTEGER PRIMARY KEY, embedding float[{dimensions}] distance_metric=cosine)"
    )
    for id_, (chunk, vector) in enumerate(zip(chunks, vectors), start=1):
        conn.execute(
            "INSERT INTO chunks VALUES (?, ?, ?, ?, ?, ?)",
            (id_, chunk.article, chunk.language, chunk.title, chunk.section, chunk.text),
        )
        conn.execute(
            "INSERT INTO chunk_vectors (id, embedding) VALUES (?, ?)",
            (id_, sqlite_vec.serialize_float32(vector)),
        )
    # A query must be embedded by the same model the articles were.
    conn.executemany(
        "INSERT INTO index_info VALUES (?, ?)",
        [("embedding_model", embedder.model), ("dimensions", str(dimensions))],
    )
    conn.commit()
    return len(chunks)


class HelpCenter:
    """Searches an index built by build_index."""

    def __init__(self, conn: sqlite3.Connection, embedder: Embedder, top_k: int = TOP_K):
        info = _index_info(conn)
        if info.get("embedding_model") != embedder.model:
            raise HelpCenterError(
                f"The help-center index was built with {info.get('embedding_model')!r} but "
                f"EMBEDDING_MODEL is {embedder.model!r}. Rebuild it with "
                "python -m support_agent.build_index."
            )
        self.conn = conn
        self.embedder = embedder
        self.top_k = top_k

    def search(self, query: str) -> list[dict]:
        """The sections closest in meaning to `query`, best first. Raises EmbeddingError."""
        [vector] = self.embedder.embed([query], "RETRIEVAL_QUERY")
        return self.search_vector(vector)

    def search_vector(self, vector: list[float]) -> list[dict]:
        """Like search, for a question that is already embedded (the evals embed in batches)."""
        rows = self.conn.execute(
            """
            SELECT chunks.article, chunks.language, chunks.title, chunks.section,
                   chunks.text, matches.distance
            FROM (
                SELECT id, distance FROM chunk_vectors
                WHERE embedding MATCH ? AND k = ?
            ) AS matches
            JOIN chunks ON chunks.id = matches.id
            ORDER BY matches.distance
            """,
            (sqlite_vec.serialize_float32(vector), self.top_k),
        ).fetchall()
        return [
            {
                "article": article,
                "language": language,
                "title": title,
                "section": section,
                "text": text,
                # 1 = same direction as the question, 0 = unrelated.
                "score": round(1 - distance, 3),
            }
            for article, language, title, section, text, distance in rows
        ]


def _index_info(conn: sqlite3.Connection) -> dict[str, str]:
    try:
        return dict(conn.execute("SELECT key, value FROM index_info"))
    except sqlite3.OperationalError:
        raise HelpCenterError(
            "The help-center index is empty. Build it with python -m support_agent.build_index."
        ) from None


def open_help_center(path: Path = INDEX_PATH) -> HelpCenter | None:
    """The live help center, or None when no index has been built.

    Raises ConfigError when the index exists but GEMINI_API_KEY or
    EMBEDDING_MODEL is missing, and HelpCenterError when it does not match.
    """
    if not Path(path).exists():
        return None
    settings = load_help_center_settings()
    embedder = GeminiEmbedder(settings.gemini_api_key, settings.embedding_model)
    return HelpCenter(connect_index(path), embedder)

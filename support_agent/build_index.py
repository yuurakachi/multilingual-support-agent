"""Build the help-center search index: python -m support_agent.build_index

Reads help_center/, embeds every section with the Gemini API and writes
data/help_center.db. Run it again after editing an article or changing
EMBEDDING_MODEL. It costs one embedding call per section (a few dozen).
"""

from __future__ import annotations

import sys

from support_agent.config import ConfigError, load_help_center_settings
from support_agent.help_center import (
    INDEX_PATH,
    FREE_TIER_TEXTS_PER_MINUTE,
    EmbeddingError,
    GeminiEmbedder,
    build_index,
    connect_index,
    load_chunks,
)


def main() -> int:
    try:
        settings = load_help_center_settings()
    except ConfigError as error:
        print(error, file=sys.stderr)
        return 2

    chunks = load_chunks()
    embedder = GeminiEmbedder(
        settings.gemini_api_key,
        settings.embedding_model,
        texts_per_minute=FREE_TIER_TEXTS_PER_MINUTE,
    )
    INDEX_PATH.parent.mkdir(exist_ok=True)
    conn = connect_index(INDEX_PATH)
    try:
        count = build_index(conn, chunks, embedder)
    except EmbeddingError as error:
        print(f"Could not build the index: {error}", file=sys.stderr)
        return 1
    finally:
        conn.close()

    articles = {(chunk.language, chunk.article) for chunk in chunks}
    print(f"Indexed {count} sections from {len(articles)} articles into {INDEX_PATH}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

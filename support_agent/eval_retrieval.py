"""Retrieval evals for the help center: python -m support_agent.eval_retrieval

Measures only the search step, without the agent: for each labelled question
in evals/retrieval_questions.json, does the search find an article that
answers it, and how high? Every variant gets a fresh in-memory index.

Metrics, all at article level (a hit is any article in the question's
"expected" list; questions with no expected article are left out of them):

    tool@3   an expected article is among the 3 sections the tool returns today
    hit@1    the best article is an expected one
    hit@3    an expected article is among the first 3 different articles
    MRR      mean of 1 / rank of the first expected article (0 if not in the top 10)

The top score of every question is also reported, split into answerable and
unanswerable questions, to see whether a score threshold could tell them apart.

Variants:
    all       the articles in Spanish, Japanese and English in one index (what the agent uses)
    en-only   only the English articles, searched with questions in every language
    --local-model NAME adds both variants with a local sentence-transformers
    model (for example intfloat/multilingual-e5-small; needs requirements-eval.txt)
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

from support_agent.config import PROJECT_ROOT, ConfigError, load_help_center_settings
from support_agent.help_center import (
    Chunk,
    Embedder,
    FREE_TIER_TEXTS_PER_MINUTE,
    EmbeddingError,
    GeminiEmbedder,
    HelpCenter,
    build_index,
    connect_index,
    load_chunks,
)

QUESTIONS_PATH = PROJECT_ROOT / "evals" / "retrieval_questions.json"
RESULTS_DIR = PROJECT_ROOT / "logs" / "retrieval_evals"
LANGUAGES = ("es", "ja", "en")
# Sections retrieved per question: enough to rank most articles for MRR.
DEPTH = 10
TOOL_K = 3


@dataclass(frozen=True)
class Question:
    id: str
    language: str
    text: str
    expected: tuple[str, ...]


def load_questions(path: Path = QUESTIONS_PATH, articles: set[str] | None = None) -> list[Question]:
    data = json.loads(path.read_text(encoding="utf-8"))
    questions = []
    for entry in data["questions"]:
        unknown = set(entry["expected"]) - articles if articles is not None else set()
        if unknown:
            raise ValueError(f"{entry['id']} expects articles that do not exist: {sorted(unknown)}")
        for language in LANGUAGES:
            questions.append(
                Question(entry["id"], language, entry[language], tuple(entry["expected"]))
            )
    return questions


def article_ranking(results: list[dict]) -> list[str]:
    """Articles in the order they first appear: three copies of one section count once."""
    return list(dict.fromkeys(result["article"] for result in results))


def score_question(question: Question, results: list[dict]) -> dict:
    """What one search returned for one question, and how it scores."""
    ranking = article_ranking(results)
    tool_articles = {result["article"] for result in results[:TOOL_K]}
    rank = next(
        (position for position, article in enumerate(ranking, 1) if article in question.expected),
        None,
    )
    return {
        "id": question.id,
        "language": question.language,
        "answerable": bool(question.expected),
        "top_score": results[0]["score"] if results else None,
        "top_language": results[0]["language"] if results else None,
        "tool@3": bool(tool_articles & set(question.expected)),
        "rank": rank,
        "ranking": ranking[:5],
    }


def summarize(scored: list[dict]) -> dict:
    """Metrics over answerable questions, plus top scores of both kinds."""
    answerable = [row for row in scored if row["answerable"]]
    unanswerable = [row for row in scored if not row["answerable"]]
    summary = {"questions": len(answerable)}
    if answerable:
        summary.update(
            {
                "tool@3": _share(row["tool@3"] for row in answerable),
                "hit@1": _share(row["rank"] == 1 for row in answerable),
                "hit@3": _share(row["rank"] is not None and row["rank"] <= 3 for row in answerable),
                "mrr": round(statistics.mean(1 / row["rank"] if row["rank"] else 0 for row in answerable), 3),
                "same_language_top": _share(row["top_language"] == row["language"] for row in answerable),
            }
        )
    summary["top_score_answerable"] = _spread(row["top_score"] for row in answerable)
    summary["top_score_unanswerable"] = _spread(row["top_score"] for row in unanswerable)
    return summary


def _share(values) -> float:
    values = list(values)
    return round(sum(values) / len(values), 3)


def _spread(values) -> dict | None:
    values = [value for value in values if value is not None]
    if not values:
        return None
    return {"min": min(values), "mean": round(statistics.mean(values), 3), "max": max(values)}


def run_variant(chunks: list[Chunk], questions: list[Question], embedder: Embedder) -> list[dict]:
    """Index `chunks` in memory, search every question, score every search."""
    conn = connect_index(":memory:")
    build_index(conn, chunks, embedder)
    help_center = HelpCenter(conn, embedder, top_k=DEPTH)
    # One batch for all questions instead of one request each.
    vectors = embedder.embed([question.text for question in questions], "RETRIEVAL_QUERY")
    return [
        score_question(question, help_center.search_vector(vector))
        for question, vector in zip(questions, vectors)
    ]


class LocalEmbedder:
    """A sentence-transformers model on this machine, for comparison. Free, slower, offline."""

    def __init__(self, model: str):
        # Imported here: it pulls in PyTorch, which the agent itself never needs.
        from sentence_transformers import SentenceTransformer

        self.model = model
        self._model = SentenceTransformer(model, device="cpu")

    def embed(self, texts: list[str], task_type: str) -> list[list[float]]:
        # E5 models were trained with these prefixes, the local equivalent of task_type.
        prefix = "query: " if task_type == "RETRIEVAL_QUERY" else "passage: "
        vectors = self._model.encode([prefix + text for text in texts], normalize_embeddings=True)
        return vectors.tolist()


def print_report(summaries: dict[str, dict]) -> None:
    columns = ("tool@3", "hit@1", "hit@3", "mrr", "same_language_top")
    width = max(len(name) for name in summaries) + 2
    print(f"{'variant':<{width}}{'lang':<6}" + "".join(f"{name:>19}" for name in columns))
    for name, per_language in summaries.items():
        for language, summary in per_language.items():
            print(
                f"{name:<{width}}{language:<6}"
                + "".join(f"{summary.get(column, '-'):>19}" for column in columns)
            )
    print("\nTop score (min / mean / max):")
    for name, per_language in summaries.items():
        overall = per_language["all"]
        print(
            f"  {name:<{width}}answerable {_format_spread(overall['top_score_answerable'])}"
            f"   unanswerable {_format_spread(overall['top_score_unanswerable'])}"
        )


def _format_spread(spread: dict | None) -> str:
    return "-" if spread is None else f"{spread['min']} / {spread['mean']} / {spread['max']}"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--local-model", help="also evaluate this sentence-transformers model (runs on CPU)"
    )
    parser.add_argument(
        "--no-gemini",
        action="store_true",
        help="skip the Gemini variants (slow on the free tier) and run only --local-model",
    )
    args = parser.parse_args(argv)
    if args.no_gemini and not args.local_model:
        parser.error("--no-gemini needs --local-model")
    for stream in (sys.stdout, sys.stderr):
        stream.reconfigure(encoding="utf-8")

    chunks = load_chunks()
    questions = load_questions(articles={chunk.article for chunk in chunks})
    english = [chunk for chunk in chunks if chunk.language == "en"]

    embedders = []
    if not args.no_gemini:
        try:
            settings = load_help_center_settings()
        except ConfigError as error:
            print(error, file=sys.stderr)
            return 2
        embedders.append(
            GeminiEmbedder(
                settings.gemini_api_key,
                settings.embedding_model,
                texts_per_minute=FREE_TIER_TEXTS_PER_MINUTE,
            )
        )
    if args.local_model:
        embedders.append(LocalEmbedder(args.local_model))

    results, summaries = {}, {}
    for embedder in embedders:
        for index_name, index_chunks in (("all", chunks), ("en-only", english)):
            name = f"{embedder.model} / {index_name}"
            print(f"Running {name} ...", file=sys.stderr)
            try:
                scored = run_variant(index_chunks, questions, embedder)
            except EmbeddingError as error:
                print(f"Could not run {name}: {error}", file=sys.stderr)
                return 1
            results[name] = scored
            summaries[name] = {"all": summarize(scored)} | {
                language: summarize([row for row in scored if row["language"] == language])
                for language in LANGUAGES
            }

    print_report(summaries)

    run_dir = RESULTS_DIR / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    run_dir.mkdir(parents=True)
    (run_dir / "summary.json").write_text(
        json.dumps({"summaries": summaries, "results": results}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"\nSaved to {run_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

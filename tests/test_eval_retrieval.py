import pytest
from test_help_center import CHUNKS, WordEmbedder

from support_agent.eval_retrieval import (
    QUESTIONS_PATH,
    Question,
    article_ranking,
    load_questions,
    run_variant,
    score_question,
    summarize,
)
from support_agent.help_center import load_chunks


def result(article, language="en", score=0.5):
    return {"article": article, "language": language, "score": score}


def test_question_file_only_expects_articles_that_exist():
    articles = {chunk.article for chunk in load_chunks()}
    questions = load_questions(QUESTIONS_PATH, articles)

    assert {question.language for question in questions} == {"es", "ja", "en"}
    # Every article is the answer to at least one question.
    assert articles <= {article for question in questions for article in question.expected}


def test_unknown_expected_article_is_rejected(tmp_path):
    path = tmp_path / "q.json"
    path.write_text(
        '{"questions": [{"id": "x", "expected": ["nope"], "es": "a", "ja": "b", "en": "c"}]}',
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="nope"):
        load_questions(path, {"shipping"})


def test_article_ranking_counts_each_article_once():
    results = [result("a", "es"), result("a", "ja"), result("b"), result("a", "en"), result("c")]
    assert article_ranking(results) == ["a", "b", "c"]


def test_score_question_finds_rank_after_duplicates():
    question = Question("q", "es", "?", ("c",))
    results = [result("a", "es", 0.9), result("a", "ja"), result("b"), result("c")]

    scored = score_question(question, results)

    # The tool's 3 sections hold only a and b, but c is the third distinct article.
    assert scored["tool@3"] is False
    assert scored["rank"] == 3
    assert scored["top_score"] == 0.9
    assert scored["top_language"] == "es"


def test_summarize_metrics():
    rows = [
        {"answerable": True, "rank": 1, "tool@3": True, "top_score": 0.8, "top_language": "es", "language": "es"},
        {"answerable": True, "rank": 2, "tool@3": True, "top_score": 0.7, "top_language": "en", "language": "es"},
        {"answerable": True, "rank": None, "tool@3": False, "top_score": 0.6, "top_language": "es", "language": "es"},
        {"answerable": False, "rank": None, "tool@3": False, "top_score": 0.5, "top_language": "es", "language": "es"},
    ]

    summary = summarize(rows)

    assert summary["questions"] == 3
    assert summary["hit@1"] == 0.333
    assert summary["hit@3"] == 0.667
    assert summary["tool@3"] == 0.667
    assert summary["mrr"] == 0.5  # (1 + 1/2 + 0) / 3
    assert summary["same_language_top"] == 0.667
    assert summary["top_score_answerable"] == {"min": 0.6, "mean": 0.7, "max": 0.8}
    assert summary["top_score_unanswerable"] == {"min": 0.5, "mean": 0.5, "max": 0.5}


def test_run_variant_embeds_all_questions_in_one_batch():
    embedder = WordEmbedder()
    questions = [
        Question("pay", "en", "accept paypal", ("payment",)),
        Question("pw", "en", "reset password", ("account",)),
    ]

    scored = run_variant(CHUNKS, questions, embedder)

    assert [row["rank"] for row in scored] == [1, 1]
    # One call for the documents, one for all the questions.
    assert [task for _, task in embedder.calls] == ["RETRIEVAL_DOCUMENT", "RETRIEVAL_QUERY"]

import json
import zlib

import httpx2
import pytest
from fakes import FakeClient, response, text, tool_use

from support_agent.agent import SupportAgent
from support_agent.config import ConfigError, HelpCenterSettings, Settings
from support_agent.tool_registry import HELP_CENTER_TOOL, TOOL_DEFINITIONS, execute_tool
from support_agent.help_center import (
    ARTICLES_DIR,
    BATCH_SIZE,
    Chunk,
    EmbeddingError,
    GeminiEmbedder,
    HelpCenter,
    HelpCenterError,
    build_index,
    connect_index,
    load_chunks,
    open_help_center,
    parse_article,
)

SETTINGS = Settings(model="test-model", max_iterations=4)


class WordEmbedder:
    """Deterministic stand-in for the embedding model: texts sharing words point the same way."""

    model = "fake-embedding"

    def __init__(self, dimensions=1024):
        self.dimensions = dimensions
        self.calls = []

    def embed(self, texts, task_type):
        self.calls.append((list(texts), task_type))
        vectors = []
        for text in texts:
            vector = [0.0] * self.dimensions
            for word in text.lower().split():
                vector[zlib.crc32(word.strip(".,?").encode()) % self.dimensions] += 1.0
            vectors.append(vector)
        return vectors


CHUNKS = [
    Chunk("shipping", "en", "Shipping", "Prices", "standard shipping costs money express is faster"),
    Chunk("payment", "en", "Payment", "Cards", "we accept visa mastercard paypal"),
    Chunk("account", "en", "Account", "Password", "reset your password with the link"),
]


@pytest.fixture
def index():
    conn = connect_index(":memory:")
    build_index(conn, CHUNKS, WordEmbedder())
    return conn


# --- The corpus ---


def test_every_article_exists_in_the_three_languages_with_the_same_sections():
    chunks = load_chunks()
    sections = {}
    for chunk in chunks:
        sections.setdefault(chunk.article, {}).setdefault(chunk.language, 0)
        sections[chunk.article][chunk.language] += 1

    assert len(sections) >= 8
    for article, per_language in sections.items():
        assert set(per_language) == {"es", "ja", "en"}, article
        assert len(set(per_language.values())) == 1, f"{article}: {per_language}"


def test_articles_never_promise_when_a_refund_arrives():
    """The system prompt forbids saying when refund money arrives; the articles must agree."""
    text = (ARTICLES_DIR / "en" / "returns-refunds.md").read_text(encoding="utf-8").lower()
    assert "business days" not in text


def test_parse_article_splits_sections():
    chunks = parse_article("# Title\n\n## One\nfirst line\nsecond line\n\n## Two\nmore\n", "a", "en")

    assert chunks == [
        Chunk("a", "en", "Title", "One", "first line second line"),
        Chunk("a", "en", "Title", "Two", "more"),
    ]


def test_parse_article_rejects_a_file_without_sections():
    with pytest.raises(ValueError):
        parse_article("# Title\njust text\n", "a", "en")


# --- Index and search ---


def test_search_returns_the_closest_section_first(index):
    results = HelpCenter(index, WordEmbedder()).search("accept paypal")

    assert results[0]["article"] == "payment"
    assert results[0]["score"] > results[1]["score"]
    assert set(results[0]) == {"article", "language", "title", "section", "text", "score"}


def test_search_returns_top_k_results(index):
    assert len(HelpCenter(index, WordEmbedder(), top_k=2).search("password")) == 2


def test_documents_and_queries_use_different_task_types(index):
    embedder = WordEmbedder()
    HelpCenter(index, embedder).search("password")
    assert embedder.calls[0][1] == "RETRIEVAL_QUERY"

    builder = WordEmbedder()
    build_index(connect_index(":memory:"), CHUNKS, builder)
    assert builder.calls[0][1] == "RETRIEVAL_DOCUMENT"


def test_rebuilding_replaces_the_old_index(index):
    build_index(index, CHUNKS[:1], WordEmbedder())
    assert index.execute("SELECT COUNT(*) FROM chunks").fetchone() == (1,)


def test_index_built_with_another_model_is_rejected(index):
    other = WordEmbedder()
    other.model = "another-model"
    with pytest.raises(HelpCenterError, match="build_index"):
        HelpCenter(index, other)


def test_empty_index_is_rejected():
    with pytest.raises(HelpCenterError, match="build_index"):
        HelpCenter(connect_index(":memory:"), WordEmbedder())


# --- Gemini embedder ---


class FakePost:
    def __init__(self, status_code=200, body=None, error=None):
        self.status_code = status_code
        self.body = body
        self.error = error
        self.requests = []

    def __call__(self, url, **kwargs):
        self.requests.append((url, kwargs))
        if self.error:
            raise self.error
        texts = kwargs["json"]["requests"]
        body = self.body if self.body is not None else {
            "embeddings": [{"values": [float(i), 1.0]} for i in range(len(texts))]
        }
        return httpx2.Response(self.status_code, content=json.dumps(body).encode())


def test_gemini_request_names_model_task_type_and_dimensions():
    post = FakePost()
    vectors = GeminiEmbedder("key", "embed-model", dimensions=768, post=post).embed(
        ["hello"], "RETRIEVAL_QUERY"
    )

    url, kwargs = post.requests[0]
    assert url.endswith("/models/embed-model:batchEmbedContents")
    assert kwargs["headers"] == {"x-goog-api-key": "key"}
    assert kwargs["json"]["requests"] == [
        {
            "model": "models/embed-model",
            "content": {"parts": [{"text": "hello"}]},
            "taskType": "RETRIEVAL_QUERY",
            "outputDimensionality": 768,
        }
    ]
    assert vectors == [[0.0, 1.0]]


def test_gemini_splits_large_inputs_into_batches():
    post = FakePost()
    vectors = GeminiEmbedder("key", "m", post=post).embed(["t"] * (BATCH_SIZE + 1), "RETRIEVAL_DOCUMENT")

    assert [len(kwargs["json"]["requests"]) for _, kwargs in post.requests] == [BATCH_SIZE, 1]
    assert len(vectors) == BATCH_SIZE + 1


def test_gemini_error_status_becomes_embedding_error():
    post = FakePost(status_code=429, body={"error": {"message": "quota exceeded"}})
    with pytest.raises(EmbeddingError, match="429: quota exceeded"):
        GeminiEmbedder("key", "m", post=post).embed(["t"], "RETRIEVAL_QUERY")


def test_gemini_network_failure_becomes_embedding_error():
    post = FakePost(error=httpx2.ConnectError("offline"))
    with pytest.raises(EmbeddingError, match="ConnectError"):
        GeminiEmbedder("key", "m", post=post).embed(["t"], "RETRIEVAL_QUERY")


def test_gemini_missing_vectors_become_embedding_error():
    post = FakePost(body={"embeddings": []})
    with pytest.raises(EmbeddingError, match="0 vectors for 1 texts"):
        GeminiEmbedder("key", "m", post=post).embed(["t"], "RETRIEVAL_QUERY")


# --- Settings ---


def test_help_center_settings_from_env():
    settings = HelpCenterSettings.from_env({"GEMINI_API_KEY": " k ", "EMBEDDING_MODEL": "m"})
    assert settings == HelpCenterSettings(gemini_api_key="k", embedding_model="m")


@pytest.mark.parametrize(
    "env, missing",
    [({"EMBEDDING_MODEL": "m"}, "GEMINI_API_KEY"), ({"GEMINI_API_KEY": "k"}, "EMBEDDING_MODEL")],
)
def test_help_center_settings_require_key_and_model(env, missing):
    with pytest.raises(ConfigError, match=missing):
        HelpCenterSettings.from_env(env)


# --- The tool, the registry and the agent ---


def test_search_tool_returns_results_with_the_model_name(index):
    result = execute_tool(None, "search_help_center", {"query": " accept paypal "}, HelpCenter(index, WordEmbedder()))

    assert result["ok"] is True
    assert result["query"] == "accept paypal"
    assert result["embedding_model"] == "fake-embedding"
    assert result["results"][0]["article"] == "payment"


@pytest.mark.parametrize("query", ["", "   ", "x" * 501])
def test_search_tool_rejects_empty_or_huge_queries(index, query):
    result = execute_tool(None, "search_help_center", {"query": query}, HelpCenter(index, WordEmbedder()))
    assert result["error_code"] == "invalid_input"


def test_search_tool_without_help_center_is_unavailable():
    result = execute_tool(None, "search_help_center", {"query": "hello"})
    assert result["error_code"] == "search_unavailable"


def test_search_tool_reports_embedding_failure_without_raising(index):
    class BrokenEmbedder(WordEmbedder):
        def embed(self, texts, task_type):
            raise EmbeddingError("quota exceeded for project 123")

    result = execute_tool(None, "search_help_center", {"query": "hello"}, HelpCenter(index, BrokenEmbedder()))

    assert result["error_code"] == "search_unavailable"
    assert "123" not in json.dumps(result)


def test_search_tool_rejects_extra_arguments(index):
    result = execute_tool(None, "search_help_center", {"query": "a", "k": 9}, HelpCenter(index, WordEmbedder()))
    assert result["error_code"] == "invalid_input"


def test_agent_offers_search_only_with_a_help_center(conn, index):
    without = SupportAgent(FakeClient(), conn, SETTINGS)
    with_help = SupportAgent(FakeClient(), conn, SETTINGS, help_center=HelpCenter(index, WordEmbedder()))

    assert without.tools == TOOL_DEFINITIONS
    assert with_help.tools == [*TOOL_DEFINITIONS, HELP_CENTER_TOOL]


def test_agent_runs_the_search_and_logs_the_results(conn, index):
    client = FakeClient(
        response(tool_use("t1", "search_help_center", query="accept paypal"), stop_reason="tool_use"),
        response(text("Yes, we accept PayPal.")),
    )
    agent = SupportAgent(client, conn, SETTINGS, help_center=HelpCenter(index, WordEmbedder()))

    reply = agent.reply("Can I pay with PayPal?")

    assert reply.text == "Yes, we accept PayPal."
    [call] = reply.tool_calls
    assert call.name == "search_help_center"
    assert call.result["results"][0]["article"] == "payment"
    assert client.requests[0]["tools"][-1] == HELP_CENTER_TOOL


def test_open_help_center_is_none_without_an_index(tmp_path):
    assert open_help_center(tmp_path / "missing.db") is None


def test_pacing_waits_when_the_last_minute_is_full():
    now = [0.0]
    slept = []

    def sleep(seconds):
        slept.append(seconds)
        now[0] += seconds

    embedder = GeminiEmbedder(
        "key", "m", post=FakePost(), texts_per_minute=10, clock=lambda: now[0], sleep=sleep
    )
    embedder.embed(["t"] * 25, "RETRIEVAL_DOCUMENT")

    # Batches of 10: the first goes at once, each later one a minute after the previous.
    assert slept == [60.0, 60.0]


def test_no_pacing_by_default():
    embedder = GeminiEmbedder("key", "m", post=FakePost(), sleep=lambda s: pytest.fail("slept"))
    embedder.embed(["t"] * 150, "RETRIEVAL_DOCUMENT")


class FlakyPost(FakePost):
    """Answers 429 the first `failures` times, then works."""

    def __init__(self, failures):
        super().__init__()
        self.failures = failures

    def __call__(self, url, **kwargs):
        if self.failures:
            self.failures -= 1
            self.requests.append((url, kwargs))
            return httpx2.Response(429, content=b'{"error": {"message": "quota"}}')
        return super().__call__(url, **kwargs)


def test_paced_job_waits_out_a_rate_limit():
    slept = []
    embedder = GeminiEmbedder(
        "key", "m", post=FlakyPost(failures=2), texts_per_minute=90, sleep=slept.append
    )

    assert len(embedder.embed(["t"], "RETRIEVAL_DOCUMENT")) == 1
    assert slept == [60, 60]


def test_paced_job_gives_up_after_three_rate_limits():
    embedder = GeminiEmbedder(
        "key", "m", post=FlakyPost(failures=3), texts_per_minute=90, sleep=lambda s: None
    )
    with pytest.raises(EmbeddingError, match="429"):
        embedder.embed(["t"], "RETRIEVAL_DOCUMENT")


def test_live_search_never_waits_on_a_rate_limit():
    embedder = GeminiEmbedder("key", "m", post=FlakyPost(failures=1), sleep=lambda s: pytest.fail("slept"))
    with pytest.raises(EmbeddingError) as error:
        embedder.embed(["t"], "RETRIEVAL_QUERY")
    assert error.value.status_code == 429


def test_paced_job_retries_a_network_failure():
    calls = []

    def post(url, **kwargs):
        calls.append(url)
        if len(calls) == 1:
            raise httpx2.ConnectError("blip")
        return FakePost()(url, **kwargs)

    embedder = GeminiEmbedder("key", "m", post=post, texts_per_minute=90, sleep=lambda s: None)
    assert len(embedder.embed(["t"], "RETRIEVAL_DOCUMENT")) == 1
    assert len(calls) == 2

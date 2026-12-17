import io
import json
import socket
import ssl
from urllib.error import HTTPError, URLError

import pymupdf
import pytest

from collegedimag.chunking import Chunk, chunk_pages
from collegedimag.index import DocumentIndex, build_index, prepare_chunks
from collegedimag.providers import OpenAIProvider, ProviderError
from collegedimag.rag import answer_question
from collegedimag.retrieval import cosine_similarity, search
from collegedimag.__main__ import main


class ControlledProvider:
    """Deterministic test fixture, NOT a production semantic embedding model."""
    embedding_model = "test-only-vectors"

    def embed(self, texts):
        return [[1.0, 0.0] if "margin" in text.lower() else [0.0, 1.0] for text in texts]

    def generate(self, instructions, user_input, schema):
        sources = json.loads(user_input)["sources"]
        return {"evidence_summary": "Fixture evidence", "status": "answer", "claims": [{
            "text": "SVM chooses a maximum margin boundary.",
            "source_ids": [sources[0]["id"]]}]}


def make_pdf(path):
    with pymupdf.open() as doc:
        doc.new_page().insert_text((72, 72), "SVM chooses a maximum margin boundary.")
        doc.new_page().insert_text((72, 72), "KNN uses nearby training examples.")
        doc.new_page()
        doc.save(path)


def test_chunk_coverage_offsets_overlap_and_blank_pages():
    text = "alpha beta gamma delta " * 15
    pages = [{"source": "a.pdf", "page_number": 7, "text": text},
             {"source": "a.pdf", "page_number": 8, "text": "  "}]
    chunks = chunk_pages(pages, chunk_size=50, overlap=10)
    assert len(chunks) > 1
    assert len({c.chunk_id for c in chunks}) == len(chunks)
    covered = set()
    for chunk in chunks:
        assert chunk.page_number == 7 and chunk.source == "a.pdf"
        assert chunk.text == text[chunk.start_char:chunk.end_char]
        assert len(chunk.text) <= 50
        covered.update(range(chunk.start_char, chunk.end_char))
    assert covered == set(range(len(text)))
    assert chunks[1].start_char == chunks[0].end_char - 10
    assert chunk_pages(pages, 50, 10) == chunks


@pytest.mark.parametrize("size,overlap", [(0, 0), (2001, 0), (10, 10), (10, -1)])
def test_invalid_chunk_settings(size, overlap):
    with pytest.raises(ValueError):
        chunk_pages([], size, overlap)


@pytest.mark.parametrize("a,b,expected", [([1, 0], [1, 0], 1),
                                         ([1, 0], [0, 1], 0),
                                         ([1, 0], [-1, 0], -1),
                                         ([3, 4], [6, 8], 1)])
def test_cosine(a, b, expected):
    assert cosine_similarity(a, b) == pytest.approx(expected)


@pytest.mark.parametrize("vector", [[], [0, 0], [float("nan")], [float("inf")], [True], ["1"]])
def test_invalid_vectors(vector):
    with pytest.raises(ValueError):
        cosine_similarity(vector, [1, 0])


def test_dimension_mismatch():
    with pytest.raises(ValueError, match="dimensions"):
        cosine_similarity([1], [1, 0])


def test_end_to_end_pdf_index_reload_search_and_citations(tmp_path):
    path = tmp_path / "lecture.pdf"
    make_pdf(path)
    provider = ControlledProvider()
    index = build_index([path], provider)
    assert len(index.chunks) == 2  # Blank page preserved by extraction, skipped for embedding.
    saved = tmp_path / "index.json"
    index.save(saved)
    loaded = DocumentIndex.load(saved)
    assert loaded == index
    hits = search(loaded, "What is maximum margin?", provider, top_k=1)
    assert hits[0].chunk.page_number == 1
    assert hits[0].score == pytest.approx(1)
    answer = answer_question(loaded, "What is maximum margin?", provider, top_k=1)
    assert "[S1]" in answer.text
    assert answer.sources[0]["page_number"] == 1
    assert answer.sources[0]["source"] == "lecture.pdf"


def small_index():
    return DocumentIndex("test-only-vectors", [Chunk("id", "a.pdf", 2, 0, 6, "margin")], [[1, 0]])


@pytest.mark.parametrize("response", [
    {"evidence_summary": "Fixture evidence", "status": "answer", "claims": [{"text": "Invented", "source_ids": ["S99"]}]},
    {"evidence_summary": "Fixture evidence", "status": "answer", "claims": [{"text": "No citation", "source_ids": []}]},
    {"evidence_summary": "Fixture evidence", "status": "answer", "claims": []},
    {"evidence_summary": "No supporting evidence", "status": "abstain", "claims": [{"text": "Contradiction", "source_ids": ["S1"]}]},
    {"claims": []},
    {"evidence_summary": "Evidence", "status": "unknown", "claims": []},
    {"evidence_summary": None, "status": "abstain", "claims": []},
])
def test_invalid_answers_fail_closed(response):
    provider = ControlledProvider()
    provider.generate = lambda *args: response
    with pytest.raises(ProviderError):
        answer_question(small_index(), "margin", provider)


def test_abstention_and_threshold():
    provider = ControlledProvider()
    provider.generate = lambda *args: {"evidence_summary": "No supporting evidence", "status": "abstain", "claims": []}
    assert answer_question(small_index(), "margin", provider).insufficient_context
    # Orthogonal fixture query is excluded before generation.
    provider.generate = lambda *args: pytest.fail("Should not generate without retrieved evidence")
    assert answer_question(small_index(), "unrelated", provider, min_score=0.5).insufficient_context


def test_model_mismatch_and_bad_queries():
    provider = ControlledProvider()
    index = small_index()
    with pytest.raises(ValueError):
        search(index, " ", provider)
    with pytest.raises(ValueError):
        search(index, "margin", provider, top_k=0)
    with pytest.raises(ValueError):
        search(index, "margin", provider, min_score=float("nan"))
    provider.embedding_model = "different"
    with pytest.raises(ValueError, match="models must match"):
        search(index, "margin", provider)


def test_corrupt_index(tmp_path):
    path = tmp_path / "bad.json"
    path.write_text('{"version": 42}')
    with pytest.raises(ValueError, match="Invalid index"):
        DocumentIndex.load(path)
    with pytest.raises(ValueError, match="counts"):
        DocumentIndex("test", [], [[1]])
    with pytest.raises(ValueError, match="Duplicate"):
        DocumentIndex("test", small_index().chunks * 2, [[1], [1]])


def test_no_text_and_duplicate_filenames(tmp_path):
    path = tmp_path / "blank.pdf"
    with pymupdf.open() as doc:
        doc.new_page()
        doc.save(path)
    with pytest.raises(ValueError, match="No extractable"):
        prepare_chunks([path])
    with pytest.raises(ValueError, match="unique"):
        prepare_chunks([path, path])


def test_api_key_missing(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    with pytest.raises(ProviderError, match="OPENAI_API_KEY"):
        OpenAIProvider().embed(["hello"])


def test_http_embedding_request_and_response_order(monkeypatch):
    calls = []

    def fake_open(request, timeout):
        calls.append((request, json.loads(request.data)))
        data = {"data": [{"index": 1, "embedding": [0, 1]},
                          {"index": 0, "embedding": [1, 0]}]}
        return io.BytesIO(json.dumps(data).encode())

    monkeypatch.setattr("collegedimag.providers.urlopen", fake_open)
    provider = OpenAIProvider(api_key="test-key")
    assert provider.embed(["first", "second"]) == [[1, 0], [0, 1]]
    assert calls[0][0].full_url == "https://api.openai.com/v1/embeddings"
    assert calls[0][1]["encoding_format"] == "float"


def test_embedding_batches_and_malformed_response(monkeypatch):
    provider = OpenAIProvider(api_key="test-key")
    batches = []

    def respond(endpoint, payload):
        batches.append(len(payload["input"]))
        return {"data": [{"index": i, "embedding": [1, 0]}
                         for i in range(len(payload["input"]))]}

    monkeypatch.setattr(provider, "_post", respond)
    assert len(provider.embed(["text"] * 65)) == 65
    assert batches == [32, 32, 1]
    monkeypatch.setattr(provider, "_post", lambda *args: {"data": []})
    with pytest.raises(ProviderError):
        provider.embed(["text"])


def test_response_api_payload(monkeypatch):
    provider = OpenAIProvider(api_key="test-key")
    captured = []

    def respond(endpoint, payload):
        captured.append((endpoint, payload))
        return {"status": "completed", "output": [{"type": "message", "content": [{
            "type": "output_text", "text": '{"insufficient_context":true,"claims":[]}'}]}]}

    monkeypatch.setattr(provider, "_post", respond)
    assert provider.generate("rules", "question", {})["insufficient_context"] is True
    assert captured[0][0] == "responses"
    assert captured[0][1]["store"] is False
    assert captured[0][1]["text"]["format"]["strict"] is True


@pytest.mark.parametrize("error", [HTTPError("url", 401, "bad", {}, None),
                                  URLError("offline")])
def test_http_errors_redact_key(monkeypatch, error):
    def fail(*args, **kwargs):
        raise error
    monkeypatch.setattr("collegedimag.providers.urlopen", fail)
    with pytest.raises(ProviderError) as caught:
        OpenAIProvider(api_key="secret-value").embed(["hello"])
    assert "secret-value" not in str(caught.value)


@pytest.mark.parametrize("code,kind,expected", [
    ("insufficient_quota", "insufficient_quota", "API quota exhausted"),
    ("credit_balance_exhausted", "insufficient_quota", "API credits exhausted"),
    ("project_spend_limit_exceeded", "insufficient_quota", "Project spend limit reached"),
    ("api_key_spend_limit_exceeded", "insufficient_quota", "API key spend limit reached"),
    ("organization_spend_limit_exceeded", "insufficient_quota", "Organization spend limit reached"),
    ("organization_usage_limit_exceeded", "insufficient_quota", "Organization usage limit reached"),
    ("rate_limit_exceeded", "rate_limit_error", "Temporary rate limit"),
    ("slow_down", "rate_limit_error", "Temporary rate limit"),
    (None, "insufficient_quota", "API quota exhausted"),
    ("secret-value", "unknown", "did not provide a recognized error code"),
])
def test_429_identifies_limits_without_exposing_body(monkeypatch, code, kind, expected):
    body = json.dumps({"error": {"code": code, "type": kind,
                                "message": "secret-value"}}).encode()
    def fail(*args, **kwargs):
        raise HTTPError("url", 429, "limited", {}, io.BytesIO(body))
    monkeypatch.setattr("collegedimag.providers.urlopen", fail)
    with pytest.raises(ProviderError) as caught:
        OpenAIProvider(api_key="secret-value").embed(["hello"])
    assert expected in str(caught.value)
    assert "secret-value" not in str(caught.value)


@pytest.mark.parametrize("body", [b"not json", b"[]", b'{"error":null}'])
def test_429_malformed_body_falls_back_safely(monkeypatch, body):
    def fail(*args, **kwargs):
        raise HTTPError("url", 429, "limited", {}, io.BytesIO(body))
    monkeypatch.setattr("collegedimag.providers.urlopen", fail)
    with pytest.raises(ProviderError, match="recognized error code"):
        OpenAIProvider(api_key="test-key").embed(["hello"])


@pytest.mark.parametrize("reason,expected", [
    (ssl.SSLCertVerificationError(1, "secret-value"), "certificate verification"),
    (ssl.SSLError(1, "secret-value"), "TLS connection"),
    (TimeoutError("secret-value"), "timed out"),
    (socket.gaierror(-2, "secret-value"), "DNS lookup"),
    (ConnectionRefusedError("secret-value"), "Connection refused"),
    (ConnectionResetError("secret-value"), "Connection reset"),
    ("secret-value", "Network request failed"),
])
def test_connection_errors_are_actionable_and_redacted(monkeypatch, reason, expected):
    def fail(*args, **kwargs):
        raise URLError(reason)
    monkeypatch.setattr("collegedimag.providers.urlopen", fail)
    with pytest.raises(ProviderError) as caught:
        OpenAIProvider(api_key="secret-value").embed(["hello"])
    assert expected in str(caught.value)
    assert "secret-value" not in str(caught.value)


def test_cli_inspect_and_missing_key(tmp_path, capsys, monkeypatch):
    path = tmp_path / "lecture.pdf"
    make_pdf(path)
    assert main(["inspect", str(path)]) == 0
    assert "No API calls made" in capsys.readouterr().out
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    assert main(["index", str(path), "--provider", "openai", "--output", str(tmp_path / "index.json")]) == 1
    assert "OPENAI_API_KEY" in capsys.readouterr().err
    assert not (tmp_path / "index.json").exists()


def test_cli_index_search_and_ask_json(tmp_path, capsys, monkeypatch):
    path = tmp_path / "lecture.pdf"
    index_path = tmp_path / "saved.json"
    make_pdf(path)
    provider = ControlledProvider()
    monkeypatch.setattr("collegedimag.__main__.OpenAIProvider", lambda **kwargs: provider)
    assert main(["index", str(path), "--provider", "openai", "--output", str(index_path)]) == 0
    capsys.readouterr()
    assert main(["search", "margin", "--index", str(index_path), "--top-k", "1", "--json"]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result[0]["page_number"] == 1
    assert main(["ask", "margin", "--index", str(index_path), "--json"]) == 0
    answer = json.loads(capsys.readouterr().out)
    assert answer["insufficient_context"] is False
    assert answer["sources"][0]["source"] == "lecture.pdf"


def test_encrypted_and_non_pdf_documents(tmp_path):
    from collegedimag.pdf_extractor import extract_pdf_pages
    path = tmp_path / "locked.pdf"
    with pymupdf.open() as doc:
        doc.new_page()
        doc.save(path, encryption=pymupdf.PDF_ENCRYPT_AES_256,
                 owner_pw="owner", user_pw="reader")
    with pytest.raises(ValueError, match="Password-protected"):
        extract_pdf_pages(path)
    text_path = tmp_path / "plain.txt"
    text_path.write_text("This is not a PDF.")
    with pytest.raises((ValueError, RuntimeError)):
        extract_pdf_pages(text_path)

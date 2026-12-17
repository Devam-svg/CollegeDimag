import io
import json
from urllib.error import HTTPError, URLError

import pytest

from collegedimag.__main__ import main
from collegedimag.chunking import Chunk
from collegedimag.index import DocumentIndex
from collegedimag.providers import OllamaProvider, ProviderError
from collegedimag.retrieval import search


def test_embedding_request_is_local_and_has_no_key(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "must-not-send")
    captured = []
    def respond(request, timeout):
        captured.append(request)
        return io.BytesIO(b'{"embeddings":[[1,0],[0,1]]}')
    monkeypatch.setattr("collegedimag.providers.urlopen", respond)
    assert OllamaProvider().embed(["one", "two"]) == [[1, 0], [0, 1]]
    request = captured[0]
    assert request.full_url == "http://127.0.0.1:11434/api/embed"
    assert request.get_header("Authorization") is None
    assert json.loads(request.data)["truncate"] is False


def test_local_chat_uses_schema_and_no_streaming(monkeypatch):
    captured = []
    provider = OllamaProvider()
    def respond(endpoint, payload):
        captured.append((endpoint, payload))
        return {"done": True, "done_reason": "stop", "message": {"content":
            '{"insufficient_context":true,"claims":[]}'}}
    monkeypatch.setattr(provider, "_post", respond)
    schema = {"type": "object"}
    assert provider.generate("rules", "question", schema)["insufficient_context"]
    assert captured[0][0] == "chat"
    assert captured[0][1]["stream"] is False
    assert captured[0][1]["format"] == schema


@pytest.mark.parametrize("payload", [{}, {"embeddings": []}, {"embeddings": [[0,0]]},
                                     {"embeddings": [[float("nan")]]}])
def test_local_bad_embeddings_rejected(monkeypatch, payload):
    provider = OllamaProvider()
    monkeypatch.setattr(provider, "_post", lambda *args: payload)
    with pytest.raises(ProviderError):
        provider.embed(["text"])


@pytest.mark.parametrize("payload", [{"done": False}, {"done": True, "done_reason": "length"},
                                     {"done": True, "message": {"content": "not-json"}}])
def test_local_incomplete_answers_rejected(monkeypatch, payload):
    provider = OllamaProvider()
    monkeypatch.setattr(provider, "_post", lambda *args: payload)
    with pytest.raises(ProviderError):
        provider.generate("rules", "question", {})


@pytest.mark.parametrize("model", ["gemma:cloud", "gpt-oss:20b-cloud", "https://server/model"])
def test_local_provider_rejects_cloud_models(model):
    with pytest.raises(ValueError):
        OllamaProvider(chat_model=model)


@pytest.mark.parametrize("error,message", [(URLError("secret-value"), "Cannot reach local"),
    (HTTPError("url", 404, "secret-value", {}, None), "Model not installed")])
def test_local_errors_are_actionable(monkeypatch, error, message):
    def fail(*args, **kwargs):
        raise error
    monkeypatch.setattr("collegedimag.providers.urlopen", fail)
    with pytest.raises(ProviderError) as caught:
        OllamaProvider().embed(["text"])
    assert message in str(caught.value)
    assert "secret-value" not in str(caught.value)


def test_provider_metadata_roundtrip_and_legacy_index(tmp_path):
    chunk = Chunk("id", "a.pdf", 1, 0, 4, "text")
    index = DocumentIndex("embeddinggemma", [chunk], [[1,0]], "ollama")
    path = tmp_path / "index.json"
    index.save(path)
    assert DocumentIndex.load(path).provider == "ollama"
    data = json.loads(path.read_text())
    data["version"] = 1
    del data["provider"]
    path.write_text(json.dumps(data))
    assert DocumentIndex.load(path).provider == "openai"
    with pytest.raises(ValueError, match="providers must match"):
        search(DocumentIndex.load(path), "question", OllamaProvider())


def test_cli_defaults_to_local_and_reuses_index_provider(monkeypatch, tmp_path, capsys):
    from test_phase1 import ControlledProvider, make_pdf
    class LocalFixture(ControlledProvider):
        provider_name = "ollama"
    provider = LocalFixture()
    monkeypatch.setattr("collegedimag.__main__.OllamaProvider", lambda **kwargs: provider)
    def forbid_cloud(**kwargs):
        pytest.fail("Default commands must not use OpenAI")
    monkeypatch.setattr("collegedimag.__main__.OpenAIProvider", forbid_cloud)
    pdf, saved = tmp_path / "lecture.pdf", tmp_path / "index.json"
    make_pdf(pdf)
    assert main(["index", str(pdf), "--output", str(saved)]) == 0
    assert DocumentIndex.load(saved).provider == "ollama"
    assert main(["search", "margin", "--index", str(saved)]) == 0
    assert main(["ask", "margin", "--index", str(saved)]) == 0
    assert main(["ask", "margin", "--index", str(saved), "--provider", "openai"]) == 1
    assert "rebuild" in capsys.readouterr().err

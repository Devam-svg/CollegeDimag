import pytest

from collegedimag.chunking import Chunk, chunk_pages
from collegedimag.index import DocumentIndex
from collegedimag.providers import OpenAIProvider, ProviderError
from collegedimag.rag import answer_question
from collegedimag.retrieval import cosine_similarity, search
from test_phase1 import ControlledProvider, small_index


def test_high_overlap_still_preserves_requested_overlap():
    chunks = chunk_pages([{"source": "x.pdf", "page_number": 1,
                           "text": "word x " * 30}], chunk_size=50, overlap=49)
    for left, right in zip(chunks, chunks[1:]):
        assert left.end_char - right.start_char == 49


@pytest.mark.parametrize("field,value", [("source", 17), ("chunk_id", 17),
    ("page_number", True), ("start_char", True), ("page_number", 1.5)])
def test_index_rejects_wrong_metadata_types(field, value):
    values = dict(chunk_id="id", source="x.pdf", page_number=1,
                  start_char=0, end_char=6, text="margin")
    values[field] = value
    if field == "start_char": values["end_char"] = 7
    with pytest.raises(ValueError):
        DocumentIndex("test", [Chunk(**values)], [[1, 0]])


def test_search_does_not_silently_drop_chunks_after_vector_mutation():
    index = small_index()
    index.vectors.clear()
    with pytest.raises(ValueError):
        search(index, "margin", ControlledProvider())


def test_save_revalidates_mutated_index(tmp_path):
    index = small_index()
    index.vectors.clear()
    with pytest.raises(ValueError):
        index.save(tmp_path / "bad.json")
    assert not (tmp_path / "bad.json").exists()


@pytest.mark.parametrize("scale", [1e-200, 1e200])
def test_cosine_is_scale_invariant_for_finite_nonzero_vectors(scale):
    assert cosine_similarity([scale, 0], [1, 0]) == pytest.approx(1)


@pytest.mark.parametrize("payload", [[], None, {"status": "completed", "output": [None]}])
def test_malformed_openai_generation_is_a_provider_error(monkeypatch, payload):
    provider = OpenAIProvider(api_key="test")
    monkeypatch.setattr(provider, "_post", lambda *args: payload)
    with pytest.raises(ProviderError):
        provider.generate("rules", "input", {})


def test_unknown_inline_citation_cannot_bypass_structured_id_validation():
    provider = ControlledProvider()
    provider.generate = lambda *args: {"evidence_summary": "Evidence", "status": "answer",
        "claims": [{"text": "A claim [S99]", "source_ids": ["S1"]}]}
    with pytest.raises(ProviderError):
        answer_question(small_index(), "margin", provider)


def test_known_inline_citation_is_rendered_once():
    provider = ControlledProvider()
    provider.generate = lambda *args: {"evidence_summary": "Evidence", "status": "answer",
        "claims": [{"text": "A claim [S1]", "source_ids": ["S1"]}]}
    answer = answer_question(small_index(), "margin", provider)
    assert answer.text.count("[S1]") == 1


@pytest.mark.parametrize('marker', ['[S1, S99]', '[S99, S1]'])
def test_grouped_inline_markers_cannot_bypass_validation(marker):
    provider = ControlledProvider()
    provider.generate = lambda *args: {'evidence_summary': 'Evidence', 'status': 'answer',
        'claims': [{'text': 'A claim ' + marker, 'source_ids': ['S1']}]}
    with pytest.raises(ProviderError):
        answer_question(small_index(), 'margin', provider)


def test_redundant_grouped_markers_are_normalized():
    provider = ControlledProvider()
    provider.generate = lambda *args: {'evidence_summary': 'Evidence', 'status': 'answer',
        'claims': [{'text': 'A claim [S1, S1]', 'source_ids': ['S1']}]}
    assert answer_question(small_index(), 'margin', provider).text == 'A claim [S1]'


def test_model_prompt_excludes_internal_document_ids_and_similarity_scores():
    provider = ControlledProvider()
    original = provider.generate
    def checked(instructions, user_input, schema):
        import json
        source = json.loads(user_input)['sources'][0]
        assert set(source) == {'id', 'source', 'page_number', 'text'}
        return original(instructions, user_input, schema)
    provider.generate = checked
    answer_question(small_index(), 'margin', provider)

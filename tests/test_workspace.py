import json
from pathlib import Path

import pymupdf
import pytest

from collegedimag.chunking import Chunk
from collegedimag.index import DocumentIndex
from collegedimag.providers import ProviderError
from collegedimag.workspace import Workspace


class FixtureProvider:
    provider_name = 'ollama'
    embedding_model = 'fixture-embeddings'

    def __init__(self):
        self.embed_calls = 0
        self.fail = False
        self.rewrites = []

    def embed(self, texts):
        self.embed_calls += 1
        if self.fail:
            raise ProviderError('Simulated local model failure')
        return [[1.0, 0.1] if 'margin' in text.lower() else [0.1, 1.0] for text in texts]

    def generate(self, instructions, user_input, schema):
        data = json.loads(user_input)
        if 'history' in data:
            self.rewrites.append(data)
            return {'question': 'Explain the maximum margin principle in SVM.'}
        return {'evidence_summary': 'The lecture explains margin.', 'status': 'answer',
                'claims': [{'text': 'SVM maximizes the margin.', 'source_ids': ['S1']}]}


def pdf_bytes(text='Support vector machines maximize the margin.'):
    with pymupdf.open() as document:
        page = document.new_page()
        if text:
            page.insert_text((50, 50), text)
        return document.tobytes()


@pytest.fixture
def setup(tmp_path):
    provider = FixtureProvider()
    store = Workspace(tmp_path / 'workspace', provider)
    subject = store.create_subject('Machine Learning')
    return store, provider, subject


def test_upload_append_same_filename_and_deduplicate(setup):
    store, provider, subject = setup
    content = pdf_bytes()
    one = store.upload(subject, 'lecture.pdf', content)
    calls = provider.embed_calls
    assert store.upload(subject, 'renamed.pdf', content)['id'] == one['id']
    assert provider.embed_calls == calls
    two = store.upload(subject, 'lecture.pdf', pdf_bytes('KNN uses neighboring training samples.'))
    assert one['id'] != two['id']
    index = store.load_index(subject)
    assert {chunk.document_id for chunk in index.chunks} == {one['id'], two['id']}
    assert len({chunk.chunk_id for chunk in index.chunks}) == len(index.chunks)
    assert {chunk.source for chunk in index.chunks} == {'lecture.pdf'}


def test_failure_retains_working_index_and_can_retry(setup):
    store, provider, subject = setup
    store.upload(subject, 'a.pdf', pdf_bytes())
    before = store.subject(subject)
    provider.fail = True
    content = pdf_bytes('Another lecture on kernels.')
    with pytest.raises(ProviderError):
        store.upload(subject, 'b.pdf', content)
    assert store.subject(subject) == before
    assert len(store.load_index(subject).chunks) == 1
    assert [doc['status'] for doc in store.documents(subject)] == ['ready', 'failed']
    provider.fail = False
    store.upload(subject, 'b.pdf', content)
    assert len(store.load_index(subject).chunks) == 2
    assert all(doc['status'] == 'ready' for doc in store.documents(subject))


def test_publish_failure_preserves_previous_index(setup, monkeypatch):
    store, provider, subject = setup
    store.upload(subject, 'a.pdf', pdf_bytes())
    before = store.subject(subject)
    monkeypatch.setattr(store, '_publish', lambda *args: (_ for _ in ()).throw(OSError('Disk full')))
    with pytest.raises(OSError):
        store.upload(subject, 'b.pdf', pdf_bytes('Different lecture.'))
    assert store.subject(subject) == before
    assert len(store.load_index(subject).chunks) == 1


@pytest.mark.parametrize('filename,content', [
    ('notes.txt', b'hello'), ('bad.pdf', b'not a PDF'), ('empty.pdf', b''),
    ('blank.pdf', pdf_bytes('')), ('huge.pdf', b'x' * (25 * 1024 * 1024 + 1))])
def test_rejects_unusable_uploads(setup, filename, content):
    store, _, subject = setup
    with pytest.raises((ValueError, pymupdf.FileDataError)):
        store.upload(subject, filename, content)
    assert not store.load_index(subject).chunks


def test_encrypted_pdf_rejected(setup):
    store, _, subject = setup
    with pymupdf.open(stream=pdf_bytes(), filetype='pdf') as doc:
        content = doc.tobytes(encryption=pymupdf.PDF_ENCRYPT_AES_256, owner_pw='owner', user_pw='secret')
    with pytest.raises(ValueError, match='unlocked'):
        store.upload(subject, 'locked.pdf', content)


def test_delete_is_offline_and_history_survives_restart(setup):
    store, provider, subject = setup
    one = store.upload(subject, 'one.pdf', pdf_bytes())
    two = store.upload(subject, 'two.pdf', pdf_bytes('Kernel functions define similarities.'))
    answer = store.ask(subject, 'Explain maximum margin')
    source = answer['sources'][0]
    content, image = store.source_pdf(subject, source)
    assert content.startswith(b'%PDF') and image.startswith(b'\x89PNG')
    provider.fail = True
    store.delete_document(subject, one['id'])
    assert {chunk.document_id for chunk in store.load_index(subject).chunks} == {two['id']}
    restarted = Workspace(store.root, provider)
    assert restarted.turns(subject)[0]['answer'] == answer
    with pytest.raises(ValueError, match='removed'):
        restarted.source_pdf(subject, source)
    assert not (store.root / 'uploads' / (one['id'] + '.pdf')).exists()
    store.clear_history(subject)
    assert not store.turns(subject)


def test_subject_isolation_and_follow_up(setup):
    store, provider, subject = setup
    store.upload(subject, 'one.pdf', pdf_bytes())
    other = store.create_subject('Physics')
    store.ask(subject, 'What is maximum margin?')
    store.ask(subject, 'Explain it more')
    assert provider.rewrites[0]['history'][0]['question'] == 'What is maximum margin?'
    assert store.turns(subject)[1]['resolved_question'].startswith('Explain the maximum')
    assert store.turns(other) == [] and not store.load_index(other).chunks
    source = store.turns(subject)[0]['answer']['sources'][0]
    with pytest.raises(ValueError):
        store.source_pdf(other, source)
    with pytest.raises(ValueError):
        store.delete_document(other, source['document_id'])


def test_duplicate_subject_and_invalid_questions(setup):
    store, _, subject = setup
    with pytest.raises(ValueError, match='already exists'):
        store.create_subject(' MACHINE LEARNING ')
    for question in ['', 'x' * 2001]:
        with pytest.raises(ValueError):
            store.ask(subject, question)
    with pytest.raises(ValueError, match='Upload'):
        store.ask(subject, 'What is margin?')


def test_provider_failure_saved_without_fabricated_answer(setup):
    store, provider, subject = setup
    store.upload(subject, 'one.pdf', pdf_bytes())
    provider.fail = True
    with pytest.raises(ProviderError):
        store.ask(subject, 'What is margin?')
    turn = store.turns(subject)[0]
    assert turn['answer'] is None and 'Simulated' in turn['error']


def test_model_mismatch_does_not_modify_index(setup):
    store, provider, subject = setup
    store.upload(subject, 'one.pdf', pdf_bytes())
    provider.embedding_model = 'different-model'
    with pytest.raises(ValueError, match='another embedding model'):
        store.upload(subject, 'two.pdf', pdf_bytes('Second document.'))
    assert len(store.load_index(subject).chunks) == 1


def test_concurrent_update_is_rejected(setup):
    store, provider, subject = setup
    with store.locked(subject):
        with pytest.raises(ValueError, match='busy'):
            Workspace(store.root, provider).upload(subject, 'one.pdf', pdf_bytes())


def test_document_change_during_answer_discards_stale_answer(setup):
    store, provider, subject = setup
    doc = store.upload(subject, 'one.pdf', pdf_bytes())
    original = provider.generate
    def change_during_generate(*args):
        result = original(*args)
        store.delete_document(subject, doc['id'])
        return result
    provider.generate = change_during_generate
    with pytest.raises(ValueError, match='changed'):
        store.ask(subject, 'Explain margin')
    assert store.turns(subject)[0]['answer'] is None


def test_reupload_deleted_document_restores_search(setup):
    store, _, subject = setup
    content = pdf_bytes()
    doc = store.upload(subject, '../../one.pdf', content)
    assert doc['filename'] == 'one.pdf'
    store.delete_document(subject, doc['id'])
    assert not store.load_index(subject).chunks
    restored = store.upload(subject, 'one.pdf', content)
    assert restored['id'] == doc['id'] and restored['status'] == 'ready'


def test_legacy_index_still_loads(tmp_path):
    path = tmp_path / 'legacy.json'
    path.write_text(json.dumps({'version': 2, 'provider': 'ollama', 'embedding_model': 'test',
        'chunks': [{'chunk_id': 'one', 'source': 'one.pdf', 'page_number': 1,
                    'start_char': 0, 'end_char': 4, 'text': 'test'}], 'vectors': [[1, 0]]}))
    assert DocumentIndex.load(path).chunks[0].document_id is None


def test_obsolete_indexes_do_not_accumulate(setup):
    store, _, subject = setup
    first = store.upload(subject, 'one.pdf', pdf_bytes())
    store.upload(subject, 'two.pdf', pdf_bytes('Kernels compare inputs.'))
    assert len(list((store.root / 'indexes' / subject).glob('*.json'))) == 1
    store.delete_document(subject, first['id'])
    assert len(list((store.root / 'indexes' / subject).glob('*.json'))) == 1


def test_wrong_shape_rewrite_saved_as_failure(setup):
    store, provider, subject = setup
    store.upload(subject, 'one.pdf', pdf_bytes())
    store.ask(subject, 'Explain maximum margin')
    provider.generate = lambda *args: {'question': 15}
    with pytest.raises(ValueError, match='standalone'):
        store.ask(subject, 'Explain it')
    assert store.turns(subject)[-1]['answer'] is None


def test_invalid_source_page_rejected(setup):
    store, _, subject = setup
    doc = store.upload(subject, 'one.pdf', pdf_bytes())
    for page in [0, 2, True, '1']:
        with pytest.raises(ValueError):
            store.source_pdf(subject, {'document_id': doc['id'], 'page_number': page})


def test_deleted_source_cannot_escape_managed_directory(setup):
    store, _, subject = setup
    with pytest.raises(ValueError):
        store.source_pdf(subject, {'document_id': '../../private', 'page_number': 1})

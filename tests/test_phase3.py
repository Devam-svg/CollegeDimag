from dataclasses import replace
import json
from pathlib import Path
import tomllib

import pytest

from collegedimag.chunking import Chunk
from collegedimag.index import DocumentIndex
from collegedimag.lexical import bm25_scores, tokens
from collegedimag.providers import ProviderError
from collegedimag.retrieval import search
from collegedimag.summarization import summarize_document
from collegedimag.workspace import Workspace
from test_workspace import FixtureProvider, pdf_bytes


class SummaryProvider(FixtureProvider):
    chat_model = 'fixture-summary'
    def __init__(self):
        super().__init__()
        self.generated = []
        self.bad_ids = False
    def generate(self, instructions, user_input, schema):
        payload = json.loads(user_input)
        self.generated.append({**payload,'instructions':instructions})
        candidates = payload['candidates']
        groups = payload['groups']
        return {'selection_reason':'Cover lecture sections.', 'selections':{
            key:'F9999' if self.bad_ids else ids[0] for key,ids in groups.items()}}



def test_bm25_prefers_distinctive_terms_and_handles_unicode():
    assert '1' in tokens('x₁') or 'x1' in tokens('x₁')
    scores = bm25_scores(['margin margin', 'w is perpendicular to the hyperplane', ''], 'perpendicular w')
    assert scores[1] > scores[0] == scores[2]
    assert bm25_scores([], 'margin') == []
    assert bm25_scores(['the a of', ''], 'the') == [0, 0]


def test_hybrid_recovers_keyword_miss_preserves_cosine_score():
    chunks = [Chunk(str(i), 'one.pdf', i+1, 0, len(text), text)
              for i, text in enumerate(['margin geometry', 'classification', 'kernel learning', 'perpendicular normal w'])]
    index = DocumentIndex('fixture-embeddings', chunks, [[1,.01], [1,.1], [1,.2], [.1,1]], 'ollama')
    provider = FixtureProvider()
    provider.embed = lambda texts: [[1,0]]
    baseline = search(index, 'perpendicular normal w', provider, top_k=3)
    hybrid = search(index, 'perpendicular normal w', provider, top_k=3, strategy='hybrid')
    assert all(hit.chunk.page_number != 4 for hit in baseline)
    assert hybrid[0].chunk.page_number == 4
    assert hybrid[0].score < baseline[0].score  # score remains raw cosine, not fusion rank
    filtered = search(index, 'perpendicular normal w', provider, strategy='hybrid', min_score=.5)
    assert all(hit.score >= .5 for hit in filtered)
    with pytest.raises(ValueError):
        search(index, 'margin', provider, strategy='unknown')


def test_hybrid_without_keyword_match_keeps_semantic_order():
    chunk = Chunk('a','a.pdf',1,0,6,'margin')
    index = DocumentIndex('fixture-embeddings',[chunk,replace(chunk,chunk_id='b',text='kernel')],[[1,.1],[.1,1]],'ollama')
    provider = FixtureProvider()
    assert search(index,'unseenword',provider) == search(index,'unseenword',provider,strategy='hybrid')


def test_hierarchical_summary_processes_every_chunk_and_keeps_ids():
    chunks = [Chunk(str(i),'lecture.pdf',i+1,0,900,'margin ' * 128 + 'xxxx', 'a'*32) for i in range(9)]
    provider = SummaryProvider()
    summary = summarize_document(chunks, provider)
    mapped = [source['id'] for call in provider.generated if call['instructions'].startswith('Select up to five distinct, important') for source in call['candidates']]
    assert mapped == [f'F{i}' for i in range(1,10)]
    assert summary['covered_pages'] == list(range(1,10))
    assert len(summary['sections']) == 3
    assert summary['method']=='extractive'
    for block in [summary['overview']]+[section['answer'] for section in summary['sections']]:
        for source in block['sources']:
            assert source['text'] == chunks[source['page_number']-1].text


def test_summary_rejects_unknown_citations_and_empty_input():
    provider = SummaryProvider(); provider.bad_ids = True
    with pytest.raises(ProviderError):
        summarize_document([Chunk('a','a.pdf',1,0,6,'margin','a'*32)], provider)
    with pytest.raises(ValueError):
        summarize_document([], provider)


def test_summary_is_persistent_cached_isolated_and_removed_with_pdf(tmp_path):
    provider = SummaryProvider()
    store = Workspace(tmp_path, provider)
    subject = store.create_subject('ML')
    other = store.create_subject('Physics')
    doc = store.upload(subject,'one.pdf',pdf_bytes())
    summary = store.summarize(subject,doc['id'])
    count = len(provider.generated)
    assert store.summarize(subject,doc['id']) == summary
    assert len(provider.generated) == count
    assert Workspace(tmp_path,provider).saved_summary(subject,doc['id']) == summary
    assert store.saved_summary(other,doc['id']) is None
    with pytest.raises(ValueError): store.summarize(other,doc['id'])
    store.delete_document(subject,doc['id'])
    assert store.saved_summary(subject,doc['id']) is None
    with store.connection() as db:
        assert db.execute('SELECT count(*) FROM summaries').fetchone()[0] == 0


def test_failed_summary_does_not_save_partial_result(tmp_path):
    provider = SummaryProvider()
    store = Workspace(tmp_path,provider);subject=store.create_subject('ML')
    doc=store.upload(subject,'one.pdf',pdf_bytes())
    provider.bad_ids = True
    with pytest.raises(ProviderError): store.summarize(subject,doc['id'])
    assert store.saved_summary(subject,doc['id']) is None
    assert store.documents(subject)[0]['status'] == 'ready'


def test_changed_document_revision_prevents_summary_publication(tmp_path):
    provider=SummaryProvider();store=Workspace(tmp_path,provider);subject=store.create_subject('ML')
    doc=store.upload(subject,'one.pdf',pdf_bytes())
    original=provider.generate
    changed=False
    def change(*args):
        nonlocal changed
        response=original(*args)
        if not changed:
            changed=True;store.delete_document(subject,doc['id'])
        return response
    provider.generate=change
    with pytest.raises(ValueError,match='changed'):store.summarize(subject,doc['id'])
    assert store.saved_summary(subject,doc['id']) is None


def test_evaluation_fixture_has_real_page_labels_and_holdout():
    fixture=json.loads(Path('evaluation/svm_questions.json').read_text())
    cases=fixture['cases']
    assert len(cases)==30 and len({c['id'] for c in cases})==30
    assert {c['split'] for c in cases}=={'dev','holdout'}
    assert sum(not c['answerable'] for c in cases)==6
    assert all(c['expected_answer'] and c['answerable']==bool(c['expected_pages']) for c in cases)
    assert all(1<=page<=16 for c in cases for page in c['expected_pages'])


def test_dark_theme_uses_streamlit_configuration():
    configuration=tomllib.loads(Path('.streamlit/config.toml').read_text())
    assert configuration['theme']['base']=='dark'
    assert configuration['theme']['textColor'] == '#E8EDF7'
    assert configuration['browser']['gatherUsageStats'] is False


def test_summary_rejects_changed_review_ratings():
    from collegedimag.evaluation import answer_fingerprint, verified_review
    answer={'text':'A cited claim. [S1]','insufficient_context':False,
            'sources':[{'id':'S1','page_number':1,'chunk_id':'abc'}]}
    row={'id':'case','strategy':'hybrid','answer':answer}
    reviews={'hybrid:case':{'answer_sha256':answer_fingerprint(answer),
                            'rating':'correct_complete','note':'Reviewed against source.'}}
    assert verified_review(row,reviews)['rating']=='correct_complete'
    answer['text']='A different answer. [S1]'
    with pytest.raises(ValueError,match='changed'):
        verified_review(row,reviews)


def test_summary_preserves_parent_formula_and_drops_heading():
    from collegedimag.summarization import candidates_for
    source={'text':'A long slide heading about a mathematical formula\n●\nThe functional classification margin is defined as:\n○\ny(wT x+b)\n●\nGeometric margin is functional margin divided by norm(w).'}
    candidates=candidates_for(source)
    assert any('functional classification margin' in item and 'y(wT x+b)' in item for item in candidates)
    assert all('long slide heading' not in item for item in candidates)


def test_long_summary_combination_stays_bounded_and_covers_pages():
    provider=SummaryProvider()
    chunks=[Chunk(str(i),'lecture.pdf',i+1,0,900,'margin '*128+'xxxx','a'*32) for i in range(24)]
    summary=summarize_document(chunks,provider)
    assert summary['covered_pages']==list(range(1,25))
    assert len(summary['overview']['sources']) <= 5
    assert all(sum(len(item['text']) for item in call['candidates'])<=6000 for call in provider.generated)


def test_summary_cache_version_and_model_are_checked(tmp_path):
    provider=SummaryProvider();store=Workspace(tmp_path,provider);subject=store.create_subject('ML')
    doc=store.upload(subject,'a.pdf',pdf_bytes());store.summarize(subject,doc['id'])
    provider.chat_model='changed-model'
    assert store.saved_summary(subject,doc['id']) is None
    provider.chat_model='fixture-summary'
    with store.connection() as db:
        content=json.loads(db.execute('SELECT content FROM summaries').fetchone()[0]);content['version']=-1
        db.execute('UPDATE summaries SET content=?',(json.dumps(content),))
    assert store.saved_summary(subject,doc['id']) is None

from pathlib import Path

from streamlit.testing.v1 import AppTest

from collegedimag.workspace import Workspace
from test_workspace import FixtureProvider, pdf_bytes

APP = Path(__file__).resolve().parents[1] / 'app.py'


def test_empty_workspace_can_create_subject(tmp_path, monkeypatch):
    monkeypatch.setenv('COLLEGEDIMAG_DATA_DIR', str(tmp_path))
    app = AppTest.from_file(str(APP), default_timeout=10).run()
    assert not app.exception
    assert app.title[0].value == 'CollegeDimag'
    app.text_input[0].set_value('Physics')
    app.button[0].click().run()
    assert not app.exception
    assert Workspace(tmp_path).subjects()[0]['name'] == 'Physics'
    assert any(item.value == 'Physics' for item in app.subheader)


def test_saved_chat_citation_preview_and_deleted_source(tmp_path, monkeypatch):
    monkeypatch.setenv('COLLEGEDIMAG_DATA_DIR', str(tmp_path))
    store = Workspace(tmp_path, FixtureProvider())
    subject = store.create_subject('ML')
    document = store.upload(subject, 'svm.pdf', pdf_bytes())
    store.ask(subject, 'Explain maximum margin')
    app = AppTest.from_file(str(APP), default_timeout=10).run()
    assert not app.exception
    citation = next(button for button in app.button if '[S1]' in button.label)
    citation.click().run()
    assert not app.exception
    assert app.code[0].value == store.turns(subject)[0]['answer']['sources'][0]['text']
    store.delete_document(subject, document['id'])
    app.run()
    assert not app.exception
    assert any('removed' in item.value for item in app.info)


def test_subject_switch_clears_previous_source(tmp_path, monkeypatch):
    monkeypatch.setenv('COLLEGEDIMAG_DATA_DIR', str(tmp_path))
    store = Workspace(tmp_path, FixtureProvider())
    first = store.create_subject('A subject')
    second = store.create_subject('B subject')
    store.upload(first, 'svm.pdf', pdf_bytes())
    store.ask(first, 'Explain margin')
    app = AppTest.from_file(str(APP), default_timeout=10).run()
    next(button for button in app.button if '[S1]' in button.label).click().run()
    app.selectbox[0].select(second).run()
    assert not app.exception
    assert 'selected_source' not in app.session_state
    assert len(app.chat_message) == 0


def test_summary_view_has_saved_sections_and_working_citation(tmp_path, monkeypatch):
    from test_phase3 import SummaryProvider
    monkeypatch.setenv('COLLEGEDIMAG_DATA_DIR',str(tmp_path))
    provider=SummaryProvider();provider.chat_model='gemma3:4b'
    store=Workspace(tmp_path,provider);subject=store.create_subject('ML')
    doc=store.upload(subject,'svm.pdf',pdf_bytes())
    summary=store.summarize(subject,doc['id'])
    app=AppTest.from_file(str(APP),default_timeout=10).run()
    app.get('button_group')[0].set_value('Lecture summaries').run()
    assert not app.exception
    assert any(element.value=='#### Lecture overview' for element in app.markdown)
    citation=next(button for button in app.button if '[S1]' in button.label)
    citation.click().run()
    assert not app.exception
    assert app.code[0].value==summary['overview']['sources'][0]['text']

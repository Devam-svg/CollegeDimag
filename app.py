"""CollegeDimag's local browser interface; run with scripts/run_app.sh."""
import html
from urllib.request import urlopen

import streamlit as st

from collegedimag.access import require_password
from collegedimag.exam_ui import show_exam
from collegedimag.workspace import Workspace, default_data_dir

st.set_page_config(page_title='CollegeDimag', page_icon='📚', layout='wide')
st.html('''<style>
:root {color-scheme:dark;}
.stApp {background:#0d111a;color:#e8edf7;}
.block-container {max-width:1440px;padding-top:2.5rem;}
h1,h2,h3 {color:#f1f4ff;letter-spacing:-.025em;}
h1 {font-weight:750;}
[data-testid="stSidebar"] {background:#111724;border-right:1px solid #263044;}
[data-testid="stSidebar"] .block-container {padding-top:1.5rem;}
[data-testid="stHeader"] {background:rgba(13,17,26,.95);}
[data-testid="stChatMessage"] {background:#151c2b;border:1px solid #263044;border-radius:16px;}
[data-testid="stExpander"] {border-color:#2b354a;border-radius:12px;}
.stButton>button,.stDownloadButton>button {border:1px solid #35415a;border-radius:10px;}
.stButton>button:hover,.stDownloadButton>button:hover {border-color:#9b9cff;color:#c6c7ff;}
[data-testid="stCaptionContainer"] {color:#a7b4cd;}
.safe-message {white-space:pre-wrap;overflow-wrap:anywhere;line-height:1.75;color:#e8edf7;}
@media (max-width: 720px) {
    .stMain .block-container {padding: 3.5rem 1rem 2rem;}
    .stMain [data-testid="stHorizontalBlock"] {flex-direction: column; gap: 1rem;}
    .stMain [data-testid="stColumn"] {flex: 1 1 auto; width: 100%; min-width: 0;}
    [data-testid="stButtonGroup"] [role="group"],
    [data-testid="stRadio"] [role="radiogroup"] {flex-wrap: wrap;}
    .stButton button, .stDownloadButton button,
    [data-testid="stButtonGroup"] button {min-height: 44px; white-space: normal;}
    .stButton button p, .stDownloadButton button p {overflow-wrap: anywhere;}
    [data-testid="stSidebar"] {max-width: calc(100vw - 2.5rem);}
    [data-testid="stChatMessage"] {min-width: 0;}
    [data-testid="stChatInput"] textarea,
    [data-testid="stTextArea"] textarea,
    [data-testid="stTextInput"] input {font-size: 16px;}
    .stMain [data-testid="stMarkdownContainer"] p {overflow-wrap: anywhere;}
    .stMain .katex-display {overflow-x: auto; overflow-y: hidden; padding-bottom: .25rem;}
}
</style>''')

@st.cache_resource
def workspace(root):
    return Workspace(root)

@st.cache_data(ttl=10)
def online():
    try:
        with urlopen('http://127.0.0.1:11434/api/tags', timeout=2) as response:
            import json
            models = {item['name'] for item in json.load(response).get('models', [])}
            return {'embeddinggemma:latest', 'gemma3:4b'} <= models
    except Exception:
        return False


def safe_text(text):
    st.html('<div class="safe-message">' + html.escape(text) + '</div>')


require_password()
store = workspace(str(default_data_dir()))
st.title('CollegeDimag')
st.caption('Your private study space. Every answer starts with your notes.')
with st.sidebar:
    st.header('Your subjects')
    with st.form('create_subject', clear_on_submit=True):
        name = st.text_input('New subject', max_chars=80, placeholder='e.g. Introduction to ML')
        if st.form_submit_button('Create subject'):
            try:
                st.session_state['chosen_subject'] = store.create_subject(name)
                st.rerun()
            except ValueError as exc:
                st.error(str(exc))
    subjects = store.subjects()
    if not subjects:
        st.info('Create your first subject to add lecture PDFs.')
        st.stop()
    names = {subject['id']: subject['name'] for subject in subjects}
    if st.session_state.get('chosen_subject') not in names:
        st.session_state['chosen_subject'] = subjects[0]['id']
    for subject in subjects:
        identity = subject['id']
        count = sum(doc['status'] == 'ready' for doc in store.documents(identity))
        if st.button(f"{subject['name']} · {count} lectures", key=f"subject:{identity}",
                     width="stretch", type="primary" if st.session_state['chosen_subject'] == identity else "secondary"):
            st.session_state['chosen_subject'] = identity
    subject_id = st.selectbox('Current subject', list(names), format_func=names.get, key='chosen_subject')
    if st.session_state.get('previous_subject') != subject_id:
        st.session_state.pop('selected_source', None)
        st.session_state['previous_subject'] = subject_id
    st.divider()
    st.subheader('Lecture PDFs')
    with st.form('upload_' + subject_id, clear_on_submit=True):
        uploads = st.file_uploader('Add PDFs', type=['pdf'], accept_multiple_files=True,
                                   help='Up to 25 MB and 500 pages per PDF. Text PDFs only.')
        if st.form_submit_button('Add to subject'):
            if not uploads:
                st.warning('Choose a PDF first.')
            else:
                for upload in uploads:
                    try:
                        with st.status('Adding ' + upload.name, expanded=True) as status:
                            store.upload(subject_id, upload.name, upload.getvalue(), st.write)
                            status.update(label=upload.name + ' is ready', state='complete')
                    except Exception as exc:
                        st.error(str(exc))
    documents = store.documents(subject_id)
    for doc in documents:
        with st.expander(doc['filename']):
            st.caption(f"{doc['status'].capitalize()} · {doc['pages']} pages · {doc['chunks']} excerpts")
            if doc['error']:
                st.warning(doc['error'])
            if doc['status'] == 'processing':
                st.caption('If an upload was interrupted, select and add the same PDF again.')
            confirm = st.checkbox('Remove this PDF', key='confirm_' + doc['id'])
            if st.button('Delete PDF', key='delete_' + doc['id'], disabled=not confirm):
                try:
                    store.delete_document(subject_id, doc['id'])
                    st.rerun()
                except Exception as exc:
                    st.error(str(exc))
    st.divider()
    if st.checkbox('Clear saved conversation', key='clear_confirm_' + subject_id):
        if st.button('Clear conversation'):
            store.clear_history(subject_id)
            st.rerun()

ready = [doc for doc in documents if doc['status'] == 'ready']
healthy = online()
st.subheader(names[subject_id])
st.caption(f"{len(ready)} PDFs · {sum(doc['pages'] for doc in ready)} pages · Saved on this Mac")
if not healthy:
    st.warning('Local models are not ready. Start Ollama with both CollegeDimag models, then refresh. You can still read saved conversations.')
    if st.button('Check models again'):
        online.clear()
        st.rerun()
mode = st.segmented_control('Workspace view', ['Ask your notes', 'Lecture summaries', 'Exam preparation'],
                            default='Ask your notes', key='workspace_view')
chat, preview = st.columns([1.5, 1], gap='large')
def cite(source, key):
    label = f"[{source['id']}] {source['source']} · page {source['page_number']}"
    if st.button(label, key=key, help=f"Supporting source {source['id']}"):
        st.session_state['selected_source'] = source


with chat:
    if mode == 'Exam preparation':
        show_exam(store, subject_id, ready, healthy, safe_text, cite)
    elif mode != 'Lecture summaries':
        st.subheader('Academic assistant')
        question = st.chat_input('Ask your lecture notes…', max_chars=2000, disabled=not ready or not healthy)
        turns = store.turns(subject_id)
        if not turns:
            st.info('Ask about a concept, compare ideas, or request an explanation from your lecture notes.')
        for turn in turns:
            with st.chat_message('user'):
                safe_text(turn['question'])
            with st.chat_message('assistant'):
                if turn['error']:
                    st.error(turn['error'])
                    continue
                answer = turn['answer']
                safe_text(answer['text'])
                if answer['sources']:
                    st.caption('Check the supporting pages')
                for source in answer['sources']:
                    cite(source, turn['id'] + source['id'])
        if question:
            try:
                with st.spinner('Reading the relevant pages and preparing your answer…'):
                    store.ask(subject_id, question)
                st.rerun()
            except Exception as exc:
                st.error(str(exc))
    else:
        st.subheader('Lecture summaries')
        st.caption('Key passages in the original wording, organized into a cited overview and section notes.')
        if not ready:
            st.info('Add a readable PDF to create a lecture summary.')
        else:
            choices = {doc['id']:doc['filename'] for doc in ready}
            document_id = st.selectbox('Lecture to summarize', list(choices),
                                       format_func=choices.get, key='summary_document_' + subject_id)
            summary = store.saved_summary(subject_id, document_id)
            if not summary:
                if st.button('Generate lecture summary', disabled=not healthy, type='primary'):
                    try:
                        with st.status('Reading all lecture sections…', expanded=True) as status:
                            summary = store.summarize(subject_id, document_id, st.write)
                            status.update(label='Lecture summary saved', state='complete')
                    except Exception as exc:
                        st.error(str(exc))
            if summary:
                st.caption(f"{len(summary['covered_pages'])} text pages processed · Saved on this Mac")
                blocks = [('Lecture overview', summary['overview'])] + [
                    (section['title'], section['answer']) for section in summary['sections']]
                for number, (title, answer) in enumerate(blocks):
                    st.markdown('#### ' + title)
                    safe_text(answer['text'])
                    for source in answer['sources']:
                        label = f"[{source['id']}] {source['source']} · page {source['page_number']}"
                        if st.button(label, key=f"summary_{document_id}_{number}_{source['id']}"):
                            st.session_state['selected_source'] = source
                from collegedimag.summarization import summary_markdown
                st.download_button('Download summary with citations',
                                   summary_markdown(summary),
                                   file_name='lecture-summary.md', mime='text/markdown')
with preview:
    st.subheader('Evidence')
    source = st.session_state.get('selected_source')
    if source:
        st.caption(f"{source['source']} · page {source['page_number']}")
        try:
            if source.get('document_id'):
                content, image = store.source_pdf(subject_id, source)
                st.image(image, width='stretch')
                st.download_button('Download PDF', content, source['source'], mime='application/pdf')
        except (ValueError, OSError) as exc:
            st.info(str(exc))
        st.caption('Retrieved excerpt')
        st.code(source['text'], language=None, wrap_lines=True)
    else:
        st.info('Select a citation in an answer to view its original PDF page and excerpt.')
st.caption('Answers may contain mistakes. Check the cited pages before relying on them. Scanned PDFs require OCR.')

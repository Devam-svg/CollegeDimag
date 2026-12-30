"""Streamlit controls for exam work."""
from dataclasses import asdict
from functools import partial
from pathlib import Path

import streamlit as st

from .exam import analyse_papers, grade_answer
from .formula_sheet import REVIEWED, compile_pdf, formula_entries, latex_source


def show_exam(store, subject_id, ready, healthy, safe_text, cite):
    st.subheader("Exam preparation")
    tool = st.radio("Choose a tool", ["Analyse PYQs", "Evaluate answer", "Formula sheet"],
                    horizontal=True, key="exam_tool")
    result_key = f"exam:{subject_id}:{tool}"
    if tool == "Analyse PYQs":
        st.caption("Compare topics and question types across your past-year exam papers.")
        with st.form("pyq"):
            papers = st.file_uploader("Past exam PDFs", type=["pdf"], accept_multiple_files=True,
                                      help="Text PDFs, up to 12 pages per paper. Select up to three.")
            submit = st.form_submit_button("Analyse papers", disabled=not healthy)
        if submit:
            st.session_state.pop(result_key, None)
            try:
                if not 1 <= len(papers) <= 3 or len({p.name for p in papers}) != len(papers):
                    raise ValueError("Select one to three exam PDFs with distinct filenames.")
                with st.spinner("Reading the exam papers…"):
                    report = analyse_papers([(p.name, p.getvalue()) for p in papers], store.provider)
                    st.session_state[result_key] = (None, None, asdict(report))
            except Exception as exc:
                st.error(str(exc))
    elif tool == "Evaluate answer":
        st.caption("Get provisional marks and feedback against your rubric and lecture notes.")
        with st.form("grade"):
            question = st.text_area("Exam question", max_chars=1500)
            submission = st.text_area("Your answer", max_chars=2500)
            rubric = st.text_area("Marking criteria", max_chars=1200, placeholder="Paste the marking scheme or describe what earns credit.")
            maximum = st.number_input("Maximum marks", 1, 100, 10)
            submit = st.form_submit_button("Evaluate answer", disabled=not healthy or not ready)
        if submit:
            st.session_state.pop(result_key, None)
            try:
                with st.spinner("Checking your answer against the notes…"):
                    marks, feedback = grade_answer(store.load_index(subject_id), question, submission,
                                                   rubric, maximum, store.provider)
                    st.session_state[result_key] = (marks, maximum, asdict(feedback))
            except Exception as exc:
                st.error(str(exc))
    else:
        choices = {doc["id"]: doc["filename"] for doc in ready}
        selected = st.multiselect("Lectures", list(choices), default=[],
                                  format_func=choices.get, key=f"formula:{subject_id}")
        documents = [doc for doc in ready if doc["id"] in selected]
        selection = tuple(doc["id"] for doc in documents)
        sheet_key = f"formula-result:{subject_id}"
        sheet = st.session_state.get(sheet_key)
        if sheet and sheet[0] != selection:
            st.session_state.pop(sheet_key)
            sheet = None
        needs_model = any(doc.get("digest") not in REVIEWED for doc in documents)
        if st.button("Generate formula sheet", disabled=not documents or (needs_model and not healthy),
                     type="primary"):
            try:
                with st.spinner("Selecting formulas…"):
                    entries = formula_entries(store.load_index(subject_id), documents, store.provider)
                    if not entries:
                        raise ValueError("No reusable formulas were found in the selected lectures.")
                    title = (Path(documents[0]["filename"]).stem.replace("_", " ") if len(documents) == 1
                             else store.subject(subject_id)["name"])
                    source = latex_source(entries, title)
                    sheet = (selection, entries, source)
                    st.session_state[sheet_key] = sheet
            except Exception as exc:
                st.error(str(exc))
        if sheet:
            _, entries, source = sheet[:3]
            for entry in entries:
                st.text(entry.name)
                st.latex(entry.math)
                safe_text(entry.note)
                cite(entry.source, f"formula:{entry.source['id']}")
            st.download_button("Download PDF", data=partial(compile_pdf, source),
                               file_name="formula-sheet.pdf", mime="application/pdf",
                               on_click="ignore")
    result = st.session_state.get(result_key)
    if result:
        marks, maximum, report = result
        if marks is not None:
            st.metric("Provisional marks", f"{marks} / {maximum}")
        safe_text(report["text"])
        for source in report["sources"]:
            cite(source, f"exam:{source['id']}")

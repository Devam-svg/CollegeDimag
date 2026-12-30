"""Live local validation; also seeds the user's first subject and conversation."""
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from collegedimag.workspace import Workspace

store = Workspace()
subjects = store.subjects()
subject = next((item['id'] for item in subjects if item['name'] == 'Introduction to Machine Learning'), None)
if subject is None:
    subject = store.create_subject('Introduction to Machine Learning')
pdf = Path('data/sample_pdfs/iml_Week 9_SVM_Lecture_1.pdf')
print('Uploading SVM lecture with local embeddings...', flush=True)
document = store.upload(subject, pdf.name, pdf.read_bytes(), lambda message: print(message, flush=True))
print('Asking a grounded question...', flush=True)
answer = store.ask(subject, 'What is the maximum margin principle?')
assert not answer['insufficient_context'] and answer['sources'], answer
_, image = store.source_pdf(subject, answer['sources'][0])
assert image.startswith(b'\x89PNG')
print('Checking unrelated-question abstention...', flush=True)
unrelated = store.ask(subject, 'How should I grow tomatoes indoors?')
assert unrelated['insufficient_context'], unrelated
reopened = Workspace()
assert reopened.turns(subject)[-1]['answer'] == unrelated
report = {'subject_id': subject, 'document_id': document['id'], 'pages': document['pages'],
          'chunks': document['chunks'], 'answer': answer, 'unrelated': unrelated,
          'page_preview': 'PNG rendered successfully', 'persistence': 'reopened successfully'}
Path('data/phase2-validation.json').write_text(json.dumps(report, indent=2))
print('Phase 2 live validation passed.', flush=True)

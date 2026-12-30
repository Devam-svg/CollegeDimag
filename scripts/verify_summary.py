"""Generate and verify the user's first cached lecture summary locally."""
import json
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from collegedimag.workspace import Workspace
store=Workspace()
subject=next(row for row in store.subjects() if row['name']=='Introduction to Machine Learning')
document=next(doc for doc in store.documents(subject['id']) if doc['filename']=='iml_Week 9_SVM_Lecture_1.pdf')
summary=store.summarize(subject['id'],document['id'],lambda message:print(message,flush=True))
assert summary['overview']['sources'] and len(summary['covered_pages'])==15
source=summary['overview']['sources'][0]
_,image=store.source_pdf(subject['id'],source)
assert image.startswith(b'\x89PNG')
assert Workspace().saved_summary(subject['id'],document['id'])==summary
Path('data/summary-validation.json').write_text(json.dumps(summary,indent=2,ensure_ascii=False))
print('Live summary, citation page and persistence verified.',flush=True)

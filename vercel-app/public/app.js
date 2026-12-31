import {chunkPages,rank,formatAnswer,validateBackup} from './core.js';
import * as pdfjs from '/vendor/pdfjs/build/pdf.mjs';
pdfjs.GlobalWorkerOptions.workerSrc='/vendor/pdfjs/build/pdf.worker.mjs';
const $=id=>document.getElementById(id);
let state={version:1,revision:0,subjects:[],docs:[],turns:[],summaries:[]};
let subjectId,mode='ask',tool='papers',busy=false,selectedSource=null,model='',formulaResult=null;
const drafts={question:'',gradeQuestion:'',submission:'',rubric:'',maximum:10};
const pdfCache=new Map();let previewVersion=0;
const database=new Promise((resolve,reject)=>{const request=indexedDB.open('CollegeDimag',1);request.onupgradeneeded=()=>request.result.createObjectStore('workspace');request.onsuccess=()=>resolve(request.result);request.onerror=()=>reject(Error('Browser storage is unavailable. Enable storage for this site.'));});
async function load(){const db=await database;return new Promise((resolve,reject)=>{const request=db.transaction('workspace').objectStore('workspace').get('state');request.onsuccess=()=>resolve(request.result);request.onerror=()=>reject(request.error);});}
async function save(){
 const db=await database;const snapshot=structuredClone(state);const expected=state.revision;snapshot.revision++;
 await new Promise((resolve,reject)=>{
  const transaction=db.transaction('workspace','readwrite'),store=transaction.objectStore('workspace'),request=store.get('state');let conflict=false;
  request.onsuccess=()=>{if((request.result?.revision||0)!==expected){conflict=true;transaction.abort();}else store.put(snapshot,'state');};
  transaction.oncomplete=resolve;transaction.onerror=()=>reject(Error('The browser could not save this workspace. Export a backup and check available storage.'));transaction.onabort=()=>reject(Error(conflict?'Another tab changed this workspace. Reload this page before continuing.':'The browser could not save the workspace.'));
 }).catch(async error=>{state=(await load())||{version:1,revision:0,subjects:[],docs:[],turns:[],summaries:[]};throw error;});state=snapshot;
}
function element(tag,className,text){const e=document.createElement(tag);if(className)e.className=className;if(text!==undefined)e.textContent=text;return e;}
function button(label,callback,className=''){const e=element('button',className,label);e.type='button';e.onclick=callback;e.disabled=busy;return e;}
function notice(message){$('notice').textContent=message;$('notice').hidden=!message;}
function fail(message){$('error').textContent=message;$('error').hidden=false;}
function clearError(){$('error').hidden=true;}
async function perform(action){if(busy)return;busy=true;clearError();document.querySelectorAll('button,input,textarea,select').forEach(e=>{if(!e.closest('dialog'))e.disabled=true;});try{await action();}catch(error){fail(error.message||'This operation failed.');}finally{busy=false;document.querySelectorAll('button,input,textarea,select').forEach(e=>e.disabled=false);notice('');render();}}
function requireSubject(){const subject=state.subjects.find(s=>s.id===subjectId);if(!subject)throw Error('Create a subject first.');return subject;}
function subjectDocs(){return state.docs.filter(d=>d.subjectId===subjectId);}
async function consent(){
 if(localStorage.getItem('collegedimag-gemini-consent')==='v1')return true;
 const dialog=$('consent');dialog.showModal();
 return new Promise(resolve=>{
  $('accept-ai').onclick=()=>{localStorage.setItem('collegedimag-gemini-consent','v1');dialog.close();resolve(true);};
  $('decline-ai').onclick=()=>{dialog.close();resolve(false);};
  dialog.oncancel=()=>resolve(false);
 });
}
async function api(action,payload={}){
 if(action!=='health'&&action!=='pdf'&&!await consent())throw Error('The AI request was cancelled.');
 const response=await fetch(`/api/${action}`,{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(payload)});
 if(!response.ok){let message='The request failed. Please retry.';try{message=(await response.json()).error||message;}catch{}throw Error(message);}
 return action==='pdf'?response.blob():response.json();
}
async function extractPDF(file){
 if(!file.name.toLowerCase().endsWith('.pdf')||file.size>25*1024*1024||!file.size)throw Error('Choose a nonempty PDF under 25 MB.');
 const bytes=await file.arrayBuffer(),pdf=await pdfjs.getDocument({data:new Uint8Array(bytes.slice(0)),cMapUrl:'/vendor/pdfjs/cmaps/',cMapPacked:true,standardFontDataUrl:'/vendor/pdfjs/standard_fonts/',wasmUrl:'/vendor/pdfjs/wasm/'}).promise;
 try{
  if(pdf.numPages>500)throw Error('Use PDFs of at most 500 pages.');
  const pages=[];
  for(let page=1;page<=pdf.numPages;page++){
   const content=await(await pdf.getPage(page)).getTextContent();let text='';
   for(const item of content.items){if('str'in item)text+=item.str+(item.hasEOL?'\n':' ');}
   pages.push({page,text:text.trim()});
  }
  const hash=await crypto.subtle.digest('SHA-256',bytes);const digest=[...new Uint8Array(hash)].map(x=>x.toString(16).padStart(2,'0')).join('');
  return {name:file.name,bytes,pages,digest,pageCount:pdf.numPages};
 }finally{await pdf.destroy();}
}
async function upload(files){
 const subject=requireSubject();
 for(let i=0;i<files.length;i++){
  notice(`Reading ${files[i].name} (${i+1}/${files.length})…`);
  const doc=await extractPDF(files[i]);
  if(state.docs.some(d=>d.subjectId===subject.id&&d.digest===doc.digest)){notice(`${doc.name} is already in this subject.`);continue;}
  const chunks=chunkPages(doc.pages);if(!chunks.length)throw Error(`${doc.name} has no extractable text. Scanned pages need OCR.`);
  const vectors=[];let embeddingModel;
  for(let start=0;start<chunks.length;start+=16){notice(`Indexing ${doc.name} · ${Math.min(start+16,chunks.length)} of ${chunks.length} excerpts…`);const result=await api('embed',{texts:chunks.slice(start,start+16).map(c=>c.text)});vectors.push(...result.vectors);embeddingModel=result.model;}
  const saved={...doc,id:crypto.randomUUID(),subjectId:subject.id,chunks,vectors,embeddingModel};
  state.docs.push(saved);await save();
 }
}
async function retrieve(question,scope=subjectId){
 const docs=state.docs.filter(d=>d.subjectId===scope);if(!docs.length)throw Error('Add a lecture PDF first.');
 if(model&&docs.some(d=>d.embeddingModel!==model))throw Error('The embedding model changed. Delete and re-upload these lectures to rebuild the index.');
 const response=await api('embed',{texts:[question],query:true});
 const chunks=[],vectors=[];
 for(const doc of docs)for(let i=0;i<doc.chunks.length;i++){chunks.push({...doc.chunks[i],docId:doc.id,name:doc.name});vectors.push(doc.vectors[i]);}
 return rank(chunks,vectors,question,response.vectors[0],3).map((hit,i)=>({id:`S${i+1}`,...hit.chunk}));
}
function payloadSources(sources){return sources.map(s=>({id:s.id,page:s.page,name:s.name,text:s.text}));}
function attachSources(answer,sources){return {...answer,sources:answer.sources.map(s=>({...s,docId:sources.find(x=>x.id===s.id)?.docId}))};}
function renderAnswer(answer,container,key){
 if(answer.marks!==undefined&&answer.marks!==null)container.append(element('p','score',`${answer.marks} / ${answer.maximum} provisional marks`));
 if(answer.status==='abstain')container.append(element('p','claim','The selected notes do not provide enough information to answer.'));
 for(const claim of answer.claims||[])container.append(element('p','claim',claim.text+' '+claim.source_ids.map(id=>`[${id}]`).join(' ')));
 const row=element('div','citation-row');
 for(const source of answer.sources||[]){const cite=button(`[${source.id}] ${source.name} · page ${source.page}`,()=>openSource(source),'citation');cite.dataset.key=key+source.id;row.append(cite);}
 container.append(row);
}
async function openSource(source){selectedSource=source;await renderSource();if(innerWidth<1100)$('source-content').scrollIntoView({behavior:'smooth',block:'start'});}
async function renderSource(){
 const version=++previewVersion,root=$('source-content');root.replaceChildren();$('close-source').hidden=!selectedSource;
 if(!selectedSource){root.append(element('div','empty-reader','Open a citation to see the original lecture page and supporting passage.'));return;}
 const source=selectedSource;root.append(element('p','muted',`${source.name} · PDF page ${source.page}`));
 const doc=state.docs.find(d=>d.id===source.docId)||paperDocuments.find(d=>d.id===source.docId);
 if(doc){
  try{
   let pdf=pdfCache.get(doc.id);
   if(!pdf){pdf=await pdfjs.getDocument({data:new Uint8Array(doc.bytes.slice(0)),cMapUrl:'/vendor/pdfjs/cmaps/',cMapPacked:true,standardFontDataUrl:'/vendor/pdfjs/standard_fonts/',wasmUrl:'/vendor/pdfjs/wasm/'}).promise;pdfCache.set(doc.id,pdf);}
   if(version!==previewVersion)return;
   const page=await pdf.getPage(source.page),width=Math.max(250,root.clientWidth||400),scale=Math.min(1.7,width/page.getViewport({scale:1}).width*devicePixelRatio);
   const viewport=page.getViewport({scale}),canvas=element('canvas');canvas.width=viewport.width;canvas.height=viewport.height;canvas.setAttribute('aria-label',`Original PDF page ${source.page}`);
   await page.render({canvasContext:canvas.getContext('2d'),viewport}).promise;if(version!==previewVersion)return;
   root.append(canvas,button('Open original PDF',()=>{const url=URL.createObjectURL(new Blob([doc.bytes],{type:'application/pdf'}));window.open(url+`#page=${source.page}`,'_blank','noopener');setTimeout(()=>URL.revokeObjectURL(url),120000);},'secondary'));
  }catch{root.append(element('p','muted','This page could not be rendered. Open the original PDF to inspect it.'));}
 }else root.append(element('p','muted','This PDF has been removed. The saved excerpt is shown below.'));
 root.append(element('h3',null,'Supporting passage'),element('pre',null,source.text||'Use the original page to verify this reviewed formula.'));
}
function render(){
 if(!state.subjects.some(s=>s.id===subjectId))subjectId=state.subjects[0]?.id;
 const subject=state.subjects.find(s=>s.id===subjectId),docs=subjectDocs();
 $('subject-name').textContent=subject?.name||'Welcome to CollegeDimag';$('subject-stats').textContent=subject?`${docs.length} lectures · ${docs.reduce((n,d)=>n+d.pageCount,0)} pages · Saved in this browser`:'Create a subject, then add your lecture PDFs.';
 $('subjects').replaceChildren();
 for(const s of state.subjects){const count=state.docs.filter(d=>d.subjectId===s.id).length;const card=button('',()=>{subjectId=s.id;selectedSource=null;formulaResult=null;examResult=null;render();renderSource();if(innerWidth<700)$('sidebar').classList.remove('open');},'subject-card'+(s.id===subjectId?' active':''));card.append(element('strong',null,s.name),element('small',null,`${count} lectures`));$('subjects').append(card);}
 $('documents').replaceChildren();
 for(const doc of docs){const row=element('div','doc-row'),label=element('span',null,doc.name);label.append(element('small',null,`${doc.pageCount} pages`));row.append(label,button('×',()=>perform(async()=>{if(!confirm(`Remove ${doc.name}? Saved conversations keep their text excerpts.`))return;if(pdfCache.has(doc.id)){await pdfCache.get(doc.id).destroy();pdfCache.delete(doc.id);}state.docs=state.docs.filter(d=>d.id!==doc.id);state.summaries=state.summaries.filter(s=>s.docId!==doc.id);formulaResult=null;await save();await renderSource();})));row.lastChild.setAttribute('aria-label',`Remove ${doc.name}`);$('documents').append(row);}
 document.querySelectorAll('[data-mode]').forEach(b=>{b.classList.toggle('active',b.dataset.mode===mode);b.disabled=busy;});
 const main=$('main');main.replaceChildren();
 if(!subject){const empty=element('div','empty-state');empty.append(element('h2',null,'Start with one subject'),element('p',null,'Organize lecture PDFs, ask cited questions, and prepare for exams.'),button('Create a subject',addSubject,'primary'));main.append(empty);return;}
 if(mode==='ask')renderChat(main);if(mode==='summary')renderSummary(main);if(mode==='exam')renderExam(main);
 $('lecture-upload').disabled=busy;$('add-subject').disabled=busy;$('backup').disabled=busy;$('restore').disabled=busy;
}
function addSubject(){perform(async()=>{const name=prompt('Subject name');if(name===null)return;const trimmed=name.trim();if(!trimmed||trimmed.length>80)throw Error('Use a subject name between 1 and 80 characters.');if(state.subjects.some(s=>s.name.toLowerCase()===trimmed.toLowerCase()))throw Error('That subject already exists.');subjectId=crypto.randomUUID();state.subjects.push({id:subjectId,name:trimmed});await save();});}
function renderChat(main){
 const form=element('form'),row=element('div','question-row'),question=element('textarea');question.placeholder='Ask a question about your lecture notes…';question.setAttribute('aria-label','Ask your notes');question.maxLength=1800;question.value=drafts.question;question.oninput=()=>drafts.question=question.value;
 const send=element('button','primary','Ask');send.type='submit';send.disabled=busy||!subjectDocs().length;row.append(question,send);form.append(row);
 form.onsubmit=event=>{event.preventDefault();const original=question.value.trim(),scope=subjectId;if(!original)return;perform(async()=>{
  notice('Finding the relevant lecture pages…');let resolved=original;
  const previous=state.turns.filter(t=>t.subjectId===scope&&t.answer.status==='answer').slice(-3);
  if(previous.length&&/\b(it|this|that|these|those|them|they)\b|^(why|explain more|give an example)\b/i.test(original)){
   resolved=(await api('rewrite',{question:original,history:previous.map(t=>({question:t.question,answer:formatAnswer(t.answer).slice(0,6000)}))})).question;
  }
  const sources=await retrieve(resolved,scope);notice('Preparing a cited answer…');const answer=attachSources(await api('ask',{question:resolved,sources:payloadSources(sources)}),sources);
  state.turns.push({id:crypto.randomUUID(),subjectId:scope,question:original,answer});await save();drafts.question='';
 });};main.append(form);
 const turns=state.turns.filter(t=>t.subjectId===subjectId);
 if(!turns.length){const empty=element('div','empty-state');empty.append(element('h2',null,'Understand your lecture notes'),element('p',null,subjectDocs().length?'Ask for an explanation, compare ideas, or check a concept. Answers link back to the supporting pages.':'Add a lecture PDF using the subject menu to start asking questions.'));main.append(empty);}
 else{const bar=element('div','toolbar');bar.append(element('span','muted','Saved conversation'),button('Clear conversation',()=>perform(async()=>{if(!confirm('Clear this subject’s saved conversation?'))return;state.turns=state.turns.filter(t=>t.subjectId!==subjectId);await save();}),'text-button'));main.append(bar);}
 for(const turn of turns){const wrapper=element('article','turn'),answer=element('div','answer');wrapper.append(element('div','user-question',turn.question),answer);renderAnswer(turn.answer,answer,turn.id);main.append(wrapper);}
}
function field(label,node){const wrapper=element('label','field',label);wrapper.append(node);return wrapper;}
function lectureSelect(docs){const select=element('select');select.setAttribute('aria-label','Lecture to summarize');for(const doc of docs){const option=element('option',null,doc.name);option.value=doc.id;select.append(option);}return select;}
let summaryDocId;
function renderSummary(main){
 const docs=subjectDocs();main.append(element('h2',null,'Lecture summaries'),element('p','muted','Original passages selected across the lecture, with a cited overview and section notes.'));
 if(!docs.length){main.append(element('p',null,'Add a lecture PDF first.'));return;}
 if(!docs.some(d=>d.id===summaryDocId))summaryDocId=docs[0].id;
 const select=lectureSelect(docs);select.value=summaryDocId;select.onchange=()=>{summaryDocId=select.value;render();};main.append(field('Lecture',select));
 const doc=docs.find(d=>d.id===summaryDocId),saved=state.summaries.find(s=>s.docId===doc.id);
 if(!saved){main.append(button('Generate lecture summary',()=>perform(async()=>{
  const sections=[];const passages=doc.chunks;
  for(let start=0;start<passages.length;start+=3){notice(`Summarizing section ${Math.floor(start/3)+1} of ${Math.ceil(passages.length/3)}…`);const sources=passages.slice(start,start+3).map((c,i)=>({...c,id:`S${start+i+1}`,name:doc.name,docId:doc.id}));const answer=attachSources(await api('summary',{sources:payloadSources(sources)}),sources);sections.push({pages:[...new Set(sources.map(s=>s.page))],answer});}
  if(!sections.length)throw Error('No readable passages were found.');
  // Assemble a small overview across the entire lecture from original section passages.
  const chosen=[];for(let i=0;i<Math.min(5,sections.length);i++){const section=sections[Math.floor(i*sections.length/Math.min(5,sections.length))];if(section.answer.claims[0])chosen.push(section.answer.claims[0]);}
  const ids=new Set(chosen.flatMap(c=>c.source_ids));const allSources=sections.flatMap(s=>s.answer.sources);
  const overview={status:'answer',claims:chosen,sources:[...new Map(allSources.filter(s=>ids.has(s.id)).map(s=>[s.id,s])).values()]};
  state.summaries.push({docId:doc.id,sections,overview});await save();
 }),'primary'));return;}
 main.append(element('p','muted',`${doc.pageCount} pages processed · Saved in this browser`));
 const blocks=[{title:'Lecture overview',answer:saved.overview},...saved.sections.map(s=>({title:`Pages ${s.pages[0]}–${s.pages.at(-1)}`,answer:s.answer}))];
 for(let i=0;i<blocks.length;i++){const block=element('section','section');block.append(element('h3',null,blocks[i].title));renderAnswer(blocks[i].answer,block,`summary${doc.id}${i}`);main.append(block);}
 main.append(button('Download summary',()=>download(blocks.map(b=>'## '+b.title+'\n\n'+formatAnswer(b.answer)+'\n\n'+b.answer.sources.map(s=>`[${s.id}] ${s.name}, PDF page ${s.page}`).join('\n')).join('\n\n'),'lecture-summary.md','text/markdown'),'secondary'));
}
let paperDocuments=[],examResult=null;
function renderExam(main){
 const nav=element('div','tool-buttons');for(const [id,title]of[['papers','Analyse PYQs'],['grade','Evaluate answer'],['formulas','Formula sheet']])nav.append(button(title,()=>{tool=id;examResult=null;render();},tool===id?'active':''));main.append(nav);
 if(tool==='papers'){
  main.append(element('p','muted','Compare observed topics and question types across your past exam papers.'));
  const form=element('form'),input=element('input');input.type='file';input.multiple=true;input.accept='application/pdf';input.setAttribute('aria-label','Past exam PDFs');form.append(field('Select up to three papers',input));const submit=element('button','primary','Analyse papers');submit.type='submit';form.append(submit);
  form.onsubmit=e=>{e.preventDefault();const files=[...input.files];perform(async()=>{
   if(!files.length||files.length>3||new Set(files.map(f=>f.name)).size!==files.length)throw Error('Choose one to three exam PDFs with distinct names.');
   paperDocuments=[];const sources=[];let length=0;
   for(const file of files){notice(`Reading ${file.name}…`);const doc={...await extractPDF(file),id:crypto.randomUUID()};if(doc.pageCount>12)throw Error('Use exam papers of at most 12 pages.');paperDocuments.push(doc);for(const chunk of chunkPages(doc.pages,2200,0)){length+=chunk.text.length;if(length>15000||sources.length>=8)throw Error('Choose fewer or shorter papers for a complete analysis.');sources.push({...chunk,id:`S${sources.length+1}`,docId:doc.id,name:doc.name});}}
   notice('Analyzing topics and question types…');examResult=attachSources(await api('papers',{sources:payloadSources(sources)}),sources);
  });};main.append(form);
 }
 if(tool==='grade'){
  main.append(element('p','muted','Provisional feedback based on your rubric and selected subject notes.'));
  const form=element('form');const fields={};
  for(const [key,label,max]of[['gradeQuestion','Exam question',1800],['submission','Your answer',4000],['rubric','Marking criteria',1600]]){const input=element('textarea');input.maxLength=max;input.value=drafts[key];input.oninput=()=>drafts[key]=input.value;fields[key]=input;form.append(field(label,input));}
  const maximum=element('input');maximum.type='number';maximum.min=1;maximum.max=100;maximum.value=drafts.maximum;maximum.oninput=()=>drafts.maximum=maximum.value;form.append(field('Maximum marks',maximum));const submit=element('button','primary','Evaluate answer');submit.type='submit';submit.disabled=!subjectDocs().length;form.append(submit);
  form.onsubmit=e=>{e.preventDefault();const data={question:fields.gradeQuestion.value.trim(),submission:fields.submission.value.trim(),rubric:fields.rubric.value.trim(),maximum:Number(maximum.value)},scope=subjectId;perform(async()=>{
   if(!data.question||!data.submission||!data.rubric)throw Error('Fill in the question, your answer and marking criteria.');
   notice('Checking the relevant lecture pages…');const sources=await retrieve(data.question,scope);examResult=attachSources(await api('grade',{...data,sources:payloadSources(sources)}),sources);
  });};main.append(form);
 }
 if(tool==='formulas')renderFormulas(main);
 if(examResult&&tool!=='formulas'){const report=element('section','section');renderAnswer(examResult,report,'exam');main.append(report);}
}
let formulaSelection=[];
function renderFormulas(main){
 const docs=subjectDocs();formulaSelection=formulaSelection.filter(id=>docs.some(d=>d.id===id));
 main.append(element('p','muted','Reusable equations with definitions and source pages. Select the lecture you want to revise.'));
 if(!docs.length){main.append(element('p',null,'Add a lecture PDF first.'));return;}
 const choices=element('div','checkbox-list');
 for(const doc of docs){const check=element('input');check.type='checkbox';check.checked=formulaSelection.includes(doc.id);check.onchange=()=>{formulaSelection=check.checked?[...formulaSelection,doc.id]:formulaSelection.filter(id=>id!==doc.id);formulaResult=null;render();};const label=element('label');label.append(check,document.createTextNode(doc.name));choices.append(label);}main.append(choices);
 const selected=docs.filter(d=>formulaSelection.includes(d.id));
 const generateButton=button('Generate formula sheet',()=>perform(async()=>{
  if(!selected.length)throw Error('Choose a lecture first.');const formulas=[];
  for(const doc of selected){
   const passages=chunkPages(doc.pages,2200,0);
   for(let start=0;start<passages.length;start+=3){notice(`Selecting formulas in ${doc.name} · section ${Math.floor(start/3)+1}…`);const sources=passages.slice(start,start+3).map((c,i)=>({...c,id:`S${i+1}`,name:doc.name,docId:doc.id}));const result=await api('formulas',{digest:doc.digest,sources:payloadSources(sources)});
    for(const f of result.formulas){if(!formulas.some(g=>g.docId===doc.id&&g.math.replace(/\s/g,'')===f.math.replace(/\s/g,'')))formulas.push({...f,docId:doc.id});}
    if(result.reviewed)break;
   }
  }
  if(!formulas.length)throw Error('No reusable formulas were found in the text. Some equations may be embedded as images. Check the original lecture pages.');
  if(formulas.length>40)throw Error('Choose fewer lectures to keep this formula sheet readable.');
  formulaResult={title:selected.length===1?selected[0].name:requireSubject().name,formulas};
 }),'primary');generateButton.disabled=busy||!selected.length;main.append(generateButton);
 if(!formulaResult)return;
 main.append(element('p','muted','Preview · check the cited pages for original definitions and assumptions.'));
 for(const f of formulaResult.formulas){const section=element('section','section');section.append(element('h3',null,f.name));const math=element('div','formula');math.textContent='Typesetting…';section.append(math,element('p','formula-note',f.note));const doc=state.docs.find(d=>d.id===f.docId),source={id:f.source_id,docId:f.docId,page:f.page,name:f.source_name,text:doc?.pages.find(p=>p.page===f.page)?.text||''};section.append(button(`${f.source_name} · page ${f.page}`,()=>openSource(source),'citation'));main.append(section);renderMath(math,f.math);}
 main.append(button('Download PDF',()=>perform(async()=>{notice('Typesetting the PDF…');const pdf=await api('pdf',formulaResult);download(pdf,'formula-sheet.pdf','application/pdf');}),'primary'));
}
async function renderMath(node,math){
 for(let i=0;i<50&&!window.MathJax?.tex2svgPromise;i++)await new Promise(resolve=>setTimeout(resolve,100));
 if(!node.isConnected)return;
 try{if(!window.MathJax?.tex2svgPromise)throw Error();const svg=await window.MathJax.tex2svgPromise(math,{display:true});if(node.isConnected)node.replaceChildren(svg);}catch{node.textContent=math;}
}
function download(content,name,type){const url=URL.createObjectURL(content instanceof Blob?content:new Blob([content],{type})),a=element('a');a.href=url;a.download=name;document.body.append(a);a.click();a.remove();setTimeout(()=>URL.revokeObjectURL(url),120000);}
function toBase64(buffer){let binary='';const bytes=new Uint8Array(buffer);for(let i=0;i<bytes.length;i+=32768)binary+=String.fromCharCode(...bytes.subarray(i,i+32768));return btoa(binary);}
$('backup').onclick=()=>perform(async()=>{const snapshot={...state,docs:state.docs.map(d=>({...d,bytes:undefined,pdf:toBase64(d.bytes)}))};download(JSON.stringify(snapshot),'collegedimag-backup.json','application/json');});
$('restore').onchange=e=>{const file=e.target.files[0];if(!file)return;perform(async()=>{
 if(file.size>200*1024*1024)throw Error('Use backups smaller than 200 MB.');const backup=validateBackup(JSON.parse(await file.text()));if(!confirm('Replace this browser’s current study workspace with the backup?'))return;
 const restored={...backup,revision:state.revision,docs:backup.docs.map(d=>{const binary=atob(d.pdf);const bytes=Uint8Array.from(binary,c=>c.charCodeAt(0)).buffer;const {pdf,...rest}=d;return {...rest,bytes};})};state=restored;await save();subjectId=state.subjects[0]?.id;selectedSource=null;await renderSource();
});};
$('add-subject').onclick=addSubject;
$('lecture-upload').onchange=e=>{const files=[...e.target.files];e.target.value='';if(files.length)perform(()=>upload(files));};
$('menu').onclick=()=>{const open=$('sidebar').classList.toggle('open');$('menu').setAttribute('aria-expanded',String(open));};
$('close-menu').onclick=()=>{$('sidebar').classList.remove('open');$('menu').setAttribute('aria-expanded','false');};
$('close-source').onclick=()=>{selectedSource=null;renderSource();};
document.querySelectorAll('[data-mode]').forEach(b=>b.onclick=()=>{mode=b.dataset.mode;render();});
document.addEventListener('click',e=>{if(innerWidth<700&&!e.target.closest('#sidebar')&&!e.target.closest('#menu')){$('sidebar').classList.remove('open');$('menu').setAttribute('aria-expanded','false');}});
try{
 const saved=await load();if(saved)state=saved;subjectId=state.subjects[0]?.id;render();const health=await api('health');model=health.embeddingModel;$('connection').textContent=health.configured?'AI ready':'AI key needed';if(!health.configured)fail('The server needs its Gemini API key before AI tools can run.');
}catch(error){fail(error.message);render();}

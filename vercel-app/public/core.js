export function chunkPages(pages,size=1200,overlap=150){
 const chunks=[];
 for(const page of pages){
  let start=0;
  while(start<page.text.length){
   let end=Math.min(start+size,page.text.length);
   if(end<page.text.length){for(let i=end-1;i>=start+Math.floor(size*.75);i--){if(/\s/.test(page.text[i])&&i+1-start>overlap){end=i+1;break;}}}
   const text=page.text.slice(start,end);if(text.trim())chunks.push({page:page.page,text,start,end});
   if(end===page.text.length)break;start=Math.max(start+1,end-overlap);
  }
 }
 return chunks;
}
export function cosine(a,b){
 if(!Array.isArray(a)||!Array.isArray(b)||a.length!==b.length||!a.length||a.some(x=>!Number.isFinite(x))||b.some(x=>!Number.isFinite(x)))throw Error('Incompatible embedding vectors. Re-upload the lecture.');
 const na=Math.hypot(...a),nb=Math.hypot(...b);if(!na||!nb)throw Error('An embedding has no usable direction.');
 return Math.max(-1,Math.min(1,a.reduce((sum,x,i)=>sum+x/na*(b[i]/nb),0)));
}
const stop=new Set('a an the is are was were be been of to in on at for from by and or as with what which how when where why do does did this that these those it its can could would should may might will have has we you they their our'.split(' '));
function tokens(text){return (text.normalize('NFKC').toLowerCase().match(/[\p{L}\p{N}]+/gu)||[]).filter(t=>!stop.has(t));}
export function rank(chunks,vectors,query,queryVector,k=3){
 if(chunks.length!==vectors.length)throw Error('The saved index is incomplete. Re-upload the lecture.');
 const semantic=chunks.map((chunk,i)=>({chunk,index:i,score:cosine(vectors[i],queryVector)})).sort((a,b)=>b.score-a.score);
 const queryWords=new Set(tokens(query)),docs=chunks.map(c=>tokens(c.text));
 const average=docs.reduce((sum,d)=>sum+d.length,0)/(docs.length||1)||1;
 const frequencies=new Map([...queryWords].map(t=>[t,docs.filter(d=>d.includes(t)).length]));
 const lexical=docs.map((words,i)=>{
  let score=0;for(const word of queryWords){const count=words.filter(t=>t===word).length;if(count)score+=Math.log(1+(docs.length-frequencies.get(word)+.5)/(frequencies.get(word)+.5))*count*2.5/(count+1.5*(.25+.75*words.length/average));}
  return {i,score};
 }).sort((a,b)=>b.score-a.score);
 const ranks=new Map(lexical.filter(x=>x.score>0).map((x,i)=>[x.i,i+1]));
 if(!ranks.size)return semantic.slice(0,k);
 return semantic.map((h,i)=>({...h,fusion:.5/(60+i+1)+(ranks.has(h.index)?.5/(60+ranks.get(h.index)):0)})).sort((a,b)=>b.fusion-a.fusion).slice(0,k);
}
export function formatAnswer(answer){return answer.status==='abstain'?'The selected notes do not provide enough information to answer.':answer.claims.map(c=>c.text+' '+c.source_ids.map(id=>`[${id}]`).join(' ')).join('\n\n');}
export function validateBackup(data){
 const invalid=()=>{throw Error('This backup contains invalid or incomplete study data.');};
 const string=(v,max)=>typeof v==='string'&&v.length>0&&v.length<=max;
 const page=p=>p&&Number.isInteger(p.page)&&p.page>0&&typeof p.text==='string';
 const unique=items=>new Set(items.map(s=>s.id)).size===items.length;
 if(!data||data.version!==1||!Array.isArray(data.subjects)||!Array.isArray(data.docs)||!Array.isArray(data.turns)||!Array.isArray(data.summaries))invalid();
 if(!unique(data.subjects)||!unique(data.docs)||data.subjects.some(s=>!string(s.id,100)||!string(s.name,80)))invalid();
 const subjects=new Set(data.subjects.map(s=>s.id));
 for(const doc of data.docs){
  if(!string(doc.id,100)||!string(doc.name,180)||!subjects.has(doc.subjectId)||!string(doc.embeddingModel,200)||!Array.isArray(doc.pages)||!doc.pages.length||doc.pages.some(p=>!page(p))||doc.pages.length!==doc.pageCount||!Array.isArray(doc.chunks)||!doc.chunks.length||doc.chunks.some(p=>!page(p)||p.text.length>2600||!doc.pages.some(s=>s.page===p.page))||!Array.isArray(doc.vectors)||doc.chunks.length!==doc.vectors.length||typeof doc.pdf!=='string'||!doc.pdf||!/^[a-f0-9]{64}$/.test(doc.digest))invalid();
  const dimension=doc.vectors[0]?.length;
  for(const vector of doc.vectors){if(!Array.isArray(vector)||!vector.length||vector.length!==dimension||vector.some(x=>!Number.isFinite(x))||!Math.hypot(...vector))invalid();}
 }
 const answer=a=>{
  if(!a||!['answer','abstain'].includes(a.status)||!Array.isArray(a.claims)||!Array.isArray(a.sources))invalid();
  if(a.sources.some(s=>!page(s)||!string(s.id,50)||!string(s.name,180)))invalid();
  const ids=new Set(a.sources.map(s=>s.id));
  if(a.claims.some(c=>!string(c.text,20000)||!Array.isArray(c.source_ids)||!c.source_ids.length||c.source_ids.some(id=>!ids.has(id))))invalid();
 };
 for(const turn of data.turns){if(!string(turn.id,100)||!subjects.has(turn.subjectId)||!string(turn.question,1800))invalid();answer(turn.answer);}
 for(const summary of data.summaries){if(!data.docs.some(d=>d.id===summary.docId)||!Array.isArray(summary.sections))invalid();answer(summary.overview);for(const section of summary.sections){if(!Array.isArray(section.pages)||!section.pages.length||section.pages.some(p=>!Number.isInteger(p)||p<1))invalid();answer(section.answer);}}
 return data;
}

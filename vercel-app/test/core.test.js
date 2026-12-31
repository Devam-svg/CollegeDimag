import test from 'node:test';
import assert from 'node:assert/strict';
import {chunkPages,cosine,rank,validateBackup} from '../public/core.js';
import {safeMath,formulaPDF} from '../lib/formulas.js';
import {validateAnswer} from '../lib/ai.js';
import {handle} from '../api/index.js';
test('page chunks retain physical page and exact overlapping offsets',()=>{
 const pages=[{page:1,text:''},{page:2,text:'margin '.repeat(400)}];
 const chunks=chunkPages(pages);assert.ok(chunks.length>1);
 for(const chunk of chunks){assert.equal(chunk.page,2);assert.equal(chunk.text,pages[1].text.slice(chunk.start,chunk.end));}
 assert.equal(chunks[0].end-chunks[1].start,150);
});
test('hybrid retrieval selects a relevant chunk and rejects incompatible indexes',()=>{
 const chunks=[{page:1,text:'The cafeteria opens at noon.'},{page:2,text:'The SVM margin is the distance between support hyperplanes.'}];
 assert.equal(rank(chunks,[[0,1],[1,0]],'SVM margin',[1,0])[0].chunk.page,2);
 assert.equal(cosine([1,0],[0,1]),0);
 assert.throws(()=>cosine([0,0],[1,1]));assert.throws(()=>rank(chunks,[], 'margin',[1,0]));
});
test('answer citations must resolve to supplied source IDs',()=>{
 const sources=[{id:'S1',page:3,name:'Notes',text:'The margin is 2 / norm(w).'}];
 assert.throws(()=>validateAnswer({status:'answer',claims:[{text:'An unsupported answer',source_ids:['S99']}]},sources));
 const answer=validateAnswer({status:'answer',claims:[{text:'The margin is 2 / norm(w).',source_ids:['S1']}]},sources);
 assert.equal(answer.sources[0].page,3);
});
test('invalid index and grading requests fail before any model request',async()=>{
 await assert.rejects(handle('embed',{texts:[]}));
 await assert.rejects(handle('grade',{maximum:101,sources:[{id:'S1',page:1,name:'Notes',text:'Margin definition.'}]}));
 assert.throws(()=>validateBackup({version:1}));
});
test('formula export handles objectives and refuses unsafe TeX',async()=>{
 assert.equal(safeMath(String.raw`\href{https://example.com}{x}`),false);
 assert.equal(safeMath(String.raw`\input{secret}`),false);
 await assert.rejects(formulaPDF({title:'SVM',formulas:[{name:'Invalid',math:String.raw`x = \input{secret}`,note:'Invalid',page:1,source_name:'Notes'}]}));
 const pdf=await formulaPDF({title:'SVM',formulas:[{name:'Primal objective',math:String.raw`\min_{w,b} \frac{1}{2}\lVert w\rVert^2`,note:'Minimize squared norm subject to margin constraints.',page:4,source_name:'SVM notes'}]});
 assert.equal(pdf.subarray(0,5).toString(),'%PDF-');assert.ok(pdf.length>2000);
});

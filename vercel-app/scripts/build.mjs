import {cp,mkdir} from 'node:fs/promises';
await mkdir('public/vendor/pdfjs',{recursive:true});
for(const name of ['build','cmaps','standard_fonts','wasm']) await cp(`node_modules/pdfjs-dist/${name}`,`public/vendor/pdfjs/${name}`,{recursive:true});
await cp('node_modules/mathjax/es5','public/vendor/mathjax',{recursive:true});
console.log('Browser PDF reader and local math renderer copied.');

// Node 24, no external packages. Run from project root.
'use strict';
const fs = require('node:fs'), z = require('node:zlib'), assert = require('node:assert/strict');
const data = z.gunzipSync(fs.readFileSync('data/digits.csv.gz')).toString().trim()
  .split(/\r?\n/).map(line => line.split(',').map(Number));
assert.equal(data.length,1797);
let seed = 42;
const random = () => (seed = (Math.imul(seed,1664525)+1013904223)>>>0)/4294967296;
function shuffle(a) {
  for(let i=a.length-1;i>0;i--){
    const j = Math.floor(random()*(i+1));
    [a[i],a[j]] = [a[j],a[i]];
  }
}
shuffle(data);
const test = data.splice(0,360);
fs.mkdirSync('results',{recursive:true});
fs.writeFileSync('data/test.json',JSON.stringify(test));

function experiment(h) {
  const name = 'MLP-'+h;
  // Layout: input weights, hidden biases, output weights, output biases
  const b=64*h, o=b+h, c=o+10*h;
  const w=new Float32Array(c+10), a=new Float64Array(h), logits=new Float64Array(10);
  for(let i=0;i<c;i++){
    if(i<b || i>=o) w[i]=(random()*2-1)*Math.sqrt(6/(i<b?64:h));
  }
  function forward(v,x) {
    for(let j=0;j<h;j++){
      let s=v[b+j];
      for(let i=0;i<64;i++) s+=v[j*64+i]*x[i]/16;
      a[j]=Math.max(0,s);
    }
    for(let k=0;k<10;k++){
      let s=v[c+k];
      for(let j=0;j<h;j++) s+=v[o+k*h+j]*a[j];
      logits[k]=s;
    }
    return logits.indexOf(Math.max(...logits));
  }
  // SGD on softmax cross-entropy
  for(let epoch=0;epoch<35;epoch++){
    shuffle(data);
    const lr=.035/(1+epoch*.1);
    for(const x of data){
      forward(w,x);
      const peak=Math.max(...logits);
      let sum=0;
      for(let k=0;k<10;k++) sum+=(logits[k]=Math.exp(logits[k]-peak));
      for(let k=0;k<10;k++){
        logits[k]=lr*(logits[k]/sum-Number(k===x[64]));
        w[c+k]-=logits[k];
      }
      for(let j=0;j<h;j++) if(a[j]>0){
        let delta=0;
        for(let k=0;k<10;k++){
          const pos=o+k*h+j;
          delta+=logits[k]*w[pos];
          w[pos]-=logits[k]*a[j];
        }
        w[b+j]-=delta;
        for(let i=0;i<64;i++) w[j*64+i]-=delta*x[i]/16;
      }
    }
  }
  const raw=Buffer.from(w.buffer);
  fs.writeFileSync('results/'+name+'.bin',raw);
  const rows=[], samples=Array.from({length:10},(_,label)=>({
    pixels:test.find(x=>x[64]===label).slice(0,64),label,predictions:[]
  }));
  function time(fn){
    const times=[];
    let value;
    for(let i=0;i<12;i++){
      const start=performance.now();
      value=fn();
      if(i) times.push(performance.now()-start);
    }
    return [value,+times.sort((x,y)=>x-y)[5].toFixed(5)];
  }
  function run(method,encode,decode,lossless=false){
    const [file,encodeMs]=time(encode), [buf,decodeMs]=time(()=>decode(file));
    if(lossless) assert.ok(raw.equals(buf));
    const v=new Float32Array(buf.buffer,buf.byteOffset,buf.length/4);
    assert.equal(v.length,w.length);
    assert.ok(v.every(Number.isFinite));
    const correct=test.filter(x=>forward(v,x)===x[64]).length;
    for(const s of samples) s.predictions.push(forward(v,s.pixels));
    rows.push({method,bytes:file.length,accuracy:+(100*correct/test.length).toFixed(4),
      encodeMs:method==='FP32'?0:encodeMs,decodeMs:method==='FP32'?0:decodeMs,verified:lossless});
  }
  run('FP32',()=>raw,x=>x);
  run('Gzip',()=>z.gzipSync(raw),z.gunzipSync,true);
  run('Brotli',()=>z.brotliCompressSync(raw),z.brotliDecompressSync,true);
  run('Zstandard',()=>z.zstdCompressSync(raw),z.zstdDecompressSync,true);
  run('FP16',()=>Buffer.from(new Float16Array(w).buffer),
    f=>Buffer.from(new Float32Array(new Float16Array(f.buffer)).buffer));
  run('INT8',()=>{
    const file=Buffer.alloc(w.length+4);
    let max=0;
    for(const n of w) max=Math.max(max,Math.abs(n));
    const scale=Math.fround(max/127);
    file.writeFloatLE(scale);
    w.forEach((n,i)=>file.writeInt8(Math.round(n/scale),i+4));
    return file;
  },f=>Buffer.from(Float32Array.from(new Int8Array(f.buffer,4),n=>n*f.readFloatLE()).buffer));
  function prune(percent){
    const v=w.slice();
    const indices=Array.from(w.keys()).filter(i=>i<b || (i>=o && i<c));
    indices.sort((i,j)=>Math.abs(w[i])-Math.abs(w[j]));
    for(let i=0;i<Math.round(indices.length*percent/100);i++) v[indices[i]]=0;
    return Buffer.from(v.buffer);
  }
  for(const p of [30,50,70]) run('Prune '+p+'%',()=>prune(p),x=>x);
  run('Prune 70% + Gzip',()=>z.gzipSync(prune(70)),f=>{
    return z.gunzipSync(f);
  });
  console.table(rows);
  return {name,architecture:'64 → '+h+' → 10',params:w.length,rows,samples};
}
const models=[16,64].map(experiment);
fs.writeFileSync('results/data.js','window.LAB = '+JSON.stringify({models})+';\n');
require('./build-live.js');

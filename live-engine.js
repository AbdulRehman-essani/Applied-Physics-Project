(() => {
  'use strict';
  const {models, test} = window.liveData;
  const methods = ['FP32','Gzip','LZ4','FP16','INT8','Prune 30%','Prune 50%','Prune 70%','Prune 70% + Gzip'];
  const originals = models.map(s => Uint8Array.from(atob(s), c => c.charCodeAt(0)));
  function predictor(bytes) {
    const w = new Float32Array(bytes.buffer);
    const h = (w.length-10)/75, b = 64*h, o = b+h, c = o+10*h;
    const hidden = new Float64Array(h);
    return x => {
      for(let j=0;j<h;j++){
        let s = w[b+j];
        for(let i=0;i<64;i++) s += w[64*j+i]*x[i]/16;
        hidden[j] = Math.max(0,s);
      }
      let best = -Infinity, digit;
      for(let k=0;k<10;k++){
        let s = w[c+k];
        for(let j=0;j<h;j++) s += hidden[j]*w[o+k*h+j];
        if(s>best) { best=s; digit=k; }
      }
      return digit;
    };
  }
  async function gzip(bytes,decode=false){
    const stream = decode ? new DecompressionStream('gzip') : new CompressionStream('gzip');
    const output = new Blob([bytes]).stream().pipeThrough(stream);
    return new Uint8Array(await new Response(output).arrayBuffer());
  }

  // Raw LZ4 block. The decoder receives the original byte count separately.
  function lz4(src){
    const out = [], seen = new Map(), view = new DataView(src.buffer);
    function extra(n){
      if(n<15) return;
      n-=15;
      while(n>=255){ out.push(255); n-=255; }
      out.push(n);
    }
    let start=0, i=0;
    function literals(match){
      const size = i-start;
      out.push((Math.min(size,15)<<4) | Math.min(match,15));
      extra(size);
      for(let p=start;p<i;p++) out.push(src[p]);
    }
    while(i<=src.length-12){
      const key=view.getUint32(i), prev=seen.get(key);
      seen.set(key,i);
      if(prev===undefined || i-prev>65535){ i++; continue; }
      let n=4;
      while(i+n<src.length-5 && src[prev+n]===src[i+n]) n++;
      literals(n-4);
      out.push((i-prev)&255,(i-prev)>>8);
      extra(n-4);
      i+=n;
      start=i;
    }
    i=src.length;
    literals(0);
    return Uint8Array.from(out);
  }
  function unlz4(src,size){
    const dst=new Uint8Array(size);
    let i=0, pos=0;
    function length(n){
      if(n===15){
        let value;
        do { value=src[i++]; n+=value; } while(value===255);
      }
      return n;
    }
    while(i<src.length){
      const token=src[i++], n=length(token>>4);
      dst.set(src.subarray(i,i+n),pos);
      pos+=n; i+=n;
      if(i===src.length) break;
      const offset=src[i++] + 256*src[i++], count=4+length(token&15);
      for(let j=0;j<count;j++){ dst[pos]=dst[pos-offset]; pos++; }
    }
    if(pos!==size) throw Error('Unexpected LZ4 output length');
    return dst;
  }
  // Round finite model weights to binary16, including subnormals and ties to even.
  function half(x){
    const a=Math.abs(x), e=Math.max(-14,Math.floor(Math.log2(a)));
    const n=a*2**(10-e), lo=Math.floor(n);
    const rounded=n-lo===0.5 ? lo+(lo&1) : Math.round(n);
    return (x<0 ? 32768 : 0)+(e+14)*1024+rounded;
  }
  function expand(v){
    const e=(v>>10)&31;
    return (v&32768 ? -1 : 1)*((v&1023)+(e?1024:0))*2**(Math.max(e,1)-25);
  }
  function encode(raw,method){
    const w=new Float32Array(raw.buffer);
    if(method==='FP32') return raw.slice();
    if(method==='Gzip') return gzip(raw);
    if(method==='LZ4') return lz4(raw);
    if(method==='FP16') return new Uint8Array(Uint16Array.from(w,half).buffer);
    if(method==='INT8'){
      const file=new Uint8Array(w.length+4);
      const scale=Math.fround(Math.max(...w.map(Math.abs))/127);
      new DataView(file.buffer).setFloat32(0,scale,true);
      w.forEach((x,i)=>file[i+4]=Math.round(x/scale));
      return file;
    }
    const h=(w.length-10)/75, v=w.slice();
    const rank=Array.from(w.keys()).filter(i=>i<h*64 || (i>=h*65 && i<h*75));
    rank.sort((i,j)=>Math.abs(w[i])-Math.abs(w[j]));
    const count=Math.round(rank.length*parseInt(method.slice(6),10)/100);
    for(let i=0;i<count;i++) v[rank[i]]=0;
    const bytes=new Uint8Array(v.buffer);
    return method.endsWith('Gzip') ? gzip(bytes) : bytes;
  }
  function decode(file,method,size){
    if(method.endsWith('Gzip')) return gzip(file,true);
    if(method==='LZ4') return unlz4(file,size);
    if(method==='FP16') return new Uint8Array(Float32Array.from(new Uint16Array(file.buffer),expand).buffer);
    if(method==='INT8'){
      const scale=new DataView(file.buffer).getFloat32(0,true);
      return new Uint8Array(Float32Array.from(new Int8Array(file.buffer,4),x=>x*scale).buffer);
    }
    return file.slice();
  }
  async function run(index,method){
    const raw=originals[index];
    if(!raw || !methods.includes(method)) throw Error('Unknown model or method');
    const start=performance.now();
    const file=await encode(raw,method);
    const middle=performance.now();
    const restored=await decode(file,method,raw.length);
    const end=performance.now();
    const verified=raw.length===restored.length && raw.every((v,i)=>v===restored[i]);
    const predict=predictor(restored);
    const accuracy=100*test.filter(x=>predict(x)===x[64]).length/test.length;
    return {file,restored,verified,predict,accuracy,encodeMs:middle-start,decodeMs:end-middle};
  }
  window.Engine={methods,run,original:i=>predictor(originals[i])};
})();

'use strict';
(() => {
  const $ = id => document.getElementById(id);
  const exportSaved = $('export').onclick;
  const cnn = window.pretrainedRows;
  if(cnn?.length) {
    $('cnnTab').hidden=false;
    const select=$('cnnModel');
    select.replaceChildren(...Array.from(new Set(cnn.map(r=>r.model)),name=>new Option(name)));
    select.onchange=()=>{
      const rows=cnn.filter(r=>r.model===select.value);
      const base=rows[0];
      $('cnnTitle').textContent=base.model+' · '+(+base.bytes/4).toLocaleString('en-US')+' parameters';
      $('cnnNote').textContent=base.n+' validation images · One prediction changes accuracy by '+(100/base.n).toFixed(1)+' percentage points. Bars show stored size relative to FP32.';
      const body=$('cnnRows');
      body.replaceChildren();
      for(const r of rows) {
        const tr=body.insertRow();
        tr.style.setProperty('--width',Math.min(100,100*r.bytes/base.bytes)+'%');
        for(const v of [r.method,(r.bytes/1e6).toFixed(3),Number(r.ratio).toFixed(2)+'×',r.correct+'/'+r.n,r.accuracy_pct+'%',r.encode_ms,r.decode_ms,r.verification]) tr.insertCell().textContent=v||'—';
      }
    };
    select.onchange();
  }
  const history = [];
  const exportLive = () => {
    const columns = ['Network','Method','Original bytes','Stored bytes','Accuracy (%)','Encode ms','Decode ms','Exact recovery'];
    saveCSV([columns,...history],'live-experiments.csv');
  };
  function saveCSV(rows,name) {
    const csv = rows.map(row=>row.join(',')).join('\r\n');
    const link = document.createElement('a');
    link.href=URL.createObjectURL(new Blob([csv],{type:'text/csv'}));
    link.download=name;
    link.click(); setTimeout(()=>URL.revokeObjectURL(link.href),1000);
  };
  function setExport(live,pretrained=false) {
    if(pretrained) {
      $('export').disabled=false;
      $('export').title='Export both pretrained models';
      $('export').onclick=()=>saveCSV([Object.keys(cnn[0]),...cnn.map(r=>Object.values(r))],'pretrained.csv');
      return;
    }
    $('export').title=live?'Export completed runs from this session':'Export saved benchmarks for both models';
    $('export').disabled=live ? !history.length : !exportSaved;
    $('export').onclick=live?exportLive:exportSaved;
  }
  for (const tab of $('switch').children) tab.onclick = () => {
    setExport(tab.getAttribute('aria-controls')==='live',tab.id==='cnnTab');
    for (const other of $('switch').children) {
      other.setAttribute('aria-pressed', other === tab);
      $(other.getAttribute('aria-controls')).hidden = other !== tab;
    }
  };
  setExport(true);
  if (!window.LAB || typeof Engine === 'undefined') return;
  const net = $('network'), codec = $('codec'), pad = $('pad');
  const pen = pad.getContext('2d', {willReadFrequently:true});
  const tiny = $('input').getContext('2d');
  let result, original, pixels, index = 0, drawing = null;
  net.replaceChildren(...LAB.models.map(m => new Option(m.name)));
  codec.replaceChildren(...Engine.methods.map(name => new Option(name)));
  codec.value = 'INT8';
  const bytes = n => n.toLocaleString('en-US') + ' B';
  const percent = n => n.toFixed(2) + '%';
  const metric = (title, value) => '<div><small>'+title+'</small><strong>'+value+'</strong></div>';

  function predict() {
    const a = pixels && original ? original(pixels) : '—';
    const b = pixels && result ? result.predict(pixels) : '—';
    $('answers').innerHTML = metric('Original prediction',a) + metric('Restored prediction',b);
  }

  function renderInput(values, message) {
    pixels = values;
    $('source').textContent = message;
    tiny.fillStyle = '#10272c';
    tiny.fillRect(0,0,8,8);
    if (values) values.forEach((v,i) => {
      tiny.fillStyle = 'rgba(202,255,232,' + v / 16 + ')';
      tiny.fillRect(i%8,Math.floor(i/8),1,1);
    });
    predict();
  }

  function example() {
    custom = false;
    const samples = LAB.models[net.selectedIndex].samples;
    const sample = samples[index % samples.length];
    renderInput(sample.pixels.flat(), 'Test example · true label ' + sample.label);
    pen.imageSmoothingEnabled = false;
    pen.drawImage($('input'),0,0,256,256);
    pen.imageSmoothingEnabled = true;
  }
  $('example').onclick = () => { index++; example(); };
  function clear() {
    pen.fillStyle = '#10272c';
    pen.fillRect(0,0,256,256);
    renderInput(null,'Draw on the dark square to predict.');
  }
  $('clear').onclick = clear;

  // Estimate the paper colour from the border, crop foreground and average
  // brightness into 8x8 cells. Preserve the digit's aspect ratio.
  function normalize(source) {
    const rgba = pen.getImageData(0,0,256,256).data;
    const gray = new Float32Array(65536);
    let bg = 0;
    for (let i=0;i<gray.length;i++) {
      gray[i] = (rgba[4*i]+rgba[4*i+1]+rgba[4*i+2])/3;
      if (i<256 || i>=65280 || i%256===0 || i%256===255) bg += gray[i]/1020;
    }
    let x0=256,y0=256,x1=-1,y1=-1,peak=0;
    for (let i=0;i<gray.length;i++) {
      const v = gray[i] = Math.abs(gray[i]-bg);
      if (v<40) continue;
      const x=i%256, y=i>>8;
      x0=Math.min(x,x0); y0=Math.min(y,y0);
      x1=Math.max(x,x1); y1=Math.max(y,y1);
      peak=Math.max(peak,v);
    }
    if (!peak) return renderInput(null,'No digit detected. Try a higher-contrast image.');
    const side = Math.max((x1-x0+1)/6.3,(y1-y0+1)/7.8);
    const values = [];
    for (let k=0;k<64;k++) {
      let sum=0;
      for (let s=0;s<256;s++) {
        const x=Math.round((x1+x0)/2 + (k%8-4+(s%16+0.5)/16)*side);
        const y=Math.round((y1+y0)/2 + ((k>>3)-4+((s>>4)+0.5)/16)*side);
        if (x>=0 && x<256 && y>=0 && y<256) sum+=gray[y*256+x];
      }
      values.push(Math.round(sum/peak/16));
    }
    renderInput(values,source+' · normalized to 8 × 8 pixels');
  }
  function point(event) {
    const box = pad.getBoundingClientRect();
    return [(event.clientX-box.left)*256/box.width,(event.clientY-box.top)*256/box.height];
  }
  let custom = false;
  pad.onpointerdown = e => {
    if (drawing !== null) return;
    if (!custom) clear();
    custom = true;
    drawing = e.pointerId;
    pad.setPointerCapture(drawing);
    pen.lineCap='round'; pen.lineJoin='round'; pen.lineWidth=26; pen.strokeStyle='#caffea';
    pen.beginPath(); pen.moveTo(...point(e));
  };
  pad.onpointermove = e => {
    if (drawing !== e.pointerId) return;
    pen.lineTo(...point(e)); pen.stroke();
  };
  pad.onlostpointercapture = e => {
    if (drawing !== e.pointerId) return;
    drawing=null; normalize('Drawing');
  };
  $('upload').onclick = () => $('image').click();
  $('image').onchange = async event => {
    const file = event.target.files[0];
    if (!file) return;
    event.target.value='';
    try {
      const img = await createImageBitmap(file);
      const scale = 256 / Math.max(img.width,img.height);
      const w=img.width*scale,h=img.height*scale;
      pen.fillStyle='white'; pen.fillRect(0,0,256,256);
      pen.drawImage(img,(256-w)/2,(256-h)/2,w,h);
      img.close();
      // Replicate the image border into letterboxing to handle dark backgrounds.
      if (w<256) {
        const left = Math.ceil((256-w)/2);
        pen.drawImage(pad,left,0,1,256,0,0,left,256);
        pen.drawImage(pad,255-left,0,1,256,256-left,0,left,256);
      } else if (h<256) {
        const top = Math.ceil((256-h)/2);
        pen.drawImage(pad,0,top,256,1,0,0,256,top);
        pen.drawImage(pad,0,255-top,256,1,0,256-top,256,top);
      }
      custom=false;
      normalize('Uploaded image');
    } catch {
      $('source').textContent='Could not read this image. Try PNG or JPEG.';
    }
  };

  function bars(title,a,b,limit,format) {
    const line=(name,n,color) => '<div class="bar"><span>'+name+'</span><div class="track"><i style="width:'+100*n/limit+'%;background:'+color+'"></i></div><span>'+format(n)+'</span></div>';
    return '<h3>'+title+'</h3>'+line('FP32',a,'#577384')+line('Selected',b,'#006957');
  }
  function download(key) {
    const link=document.createElement('a');
    link.href=URL.createObjectURL(new Blob([result[key]],{type:'application/octet-stream'}));
    link.download=(net.value+'-'+codec.value+'-'+key).replace(/[^a-z0-9-]+/gi,'_')+'.bin';
    link.click(); setTimeout(()=>URL.revokeObjectURL(link.href),1000);
  }
  $('stored').onclick=()=>download('file');
  $('restored').onclick=()=>download('restored');
  function pending() {
    result=null;
    original=Engine.original(net.selectedIndex);
    for (const id of ['verified','description','figures','bars','times']) $(id).textContent='';
    $('status').textContent='Selection changed. Run compression to measure this configuration.';
    $('stored').disabled=$('restored').disabled=true;
    predict();
  }
  net.onchange=codec.onchange=pending;
  async function run() {
    pending();
    const model=LAB.models[net.selectedIndex];
    const method=codec.value;
    net.disabled=codec.disabled=$('run').disabled=true;
    $('status').textContent='Encoding weights and evaluating restored model…';
    try {
      result=await Engine.run(net.selectedIndex,method);
      const a=result.restored.length, b=result.file.length;
      history.push([model.name,method,a,b,result.accuracy.toFixed(4),result.encodeMs,result.decodeMs,result.verified]);
      setExport(!$('live').hidden,!$('cnn').hidden);
      $('status').textContent='Completed · '+model.name+' · '+model.architecture+' · '+model.params.toLocaleString('en-US')+' parameters · '+method;
      $('verified').textContent=result.verified?'Byte-for-byte match':'Weights changed';
      $('verified').className=result.verified?'good':'bad';
      $('description').textContent=method==='FP32'?'Original 32-bit weights, used as the reference.':
        method.startsWith('Prune')?'Small weights become zeros. Dense storage still reserves space for each zero.':
        method==='INT8'?'Each weight uses one signed byte, with extra space for scale information.':
        method==='FP16'?'Half precision stores each weight in two bytes.':
        'Lossless compression preserves all original weight values.';
      $('figures').innerHTML=metric('Size ratio',(a/b).toFixed(2)+'×')+metric(b>a?'Size increase':'Size reduction',percent(100*Math.abs(1-b/a)))+metric('Test accuracy',percent(result.accuracy));
      $('bars').innerHTML=bars('Stored size',a,b,Math.max(a,b),bytes)+bars('Test accuracy',model.rows[0].accuracy,result.accuracy,100,percent);
      $('times').textContent='Encode '+result.encodeMs.toFixed(3)+' ms · Decode '+result.decodeMs.toFixed(3)+' ms';
      $('stored').disabled=$('restored').disabled=false;
      predict();
    } catch (error) {
      $('status').textContent='Run failed: '+error.message+'. Try INT8 or see saved benchmarks.';
    } finally {
      net.disabled=codec.disabled=$('run').disabled=false;
    }
  }
  $('run').onclick=run;
  example();
  run();
})();

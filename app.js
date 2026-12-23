'use strict';
const el = id => document.getElementById(id);
const num = x => x.toLocaleString('en-US');
const pc = x => x.toFixed(2) + '%';
let network, method = 0, sample = 0, accuracyMode = false;

function pickModel() {
  network = LAB.models[el('model').selectedIndex];
  sample = 0;
  el('method').replaceChildren(...network.rows.map(row => new Option(row.method)));
  el('meta').textContent = network.architecture + '  •  ' + num(network.params) + ' parameters';
  selectRow(Math.min(method, network.rows.length - 1));
}

function selectRow(index) {
  method = index;
  el('method').selectedIndex = method;
  const rows = network.rows;
  const base = rows[0];
  const row = rows[method];
  const delta = row.accuracy - base.accuracy;
  const ratio = r => (base.bytes / r.bytes).toFixed(2) + '×';
  const saved = base.bytes - row.bytes;
  const metrics = [
    ['Stored size', num(row.bytes) + ' B', 'Original ' + num(base.bytes) + ' B'],
    ['Compression ratio', ratio(row), pc(100 * Math.abs(saved) / base.bytes) + (saved >= 0 ? ' saved' : ' larger')],
    ['Test accuracy', pc(row.accuracy), (delta > 0 ? '+' : '') + delta.toFixed(2) + ' pp vs FP32'],
    ['Decode time', method ? row.decodeMs.toFixed(4) + ' ms' : '—', method ? 'Per model' : 'Uncompressed']
  ];
  el('stats').innerHTML = metrics.map(([label,value,detail]) =>
    '<div><small>'+label+'</small><strong>'+value+'</strong><small>'+detail+'</small></div>').join('');
  el('hint').textContent = accuracyMode ? 'Longer bars indicate higher accuracy. Scale 0–100%.' : 'Shorter bars indicate smaller files. Sizes in bytes.';
  const max = Math.max(...rows.map(r => r.bytes));
  el('chart').innerHTML = rows.map((r,i) => {
    const width = accuracyMode ? r.accuracy : r.bytes * 100 / max;
    return '<button data-i="'+i+'" aria-pressed="'+(i===method)+'"><span>'+r.method+'</span><span class="track"><i style="width:'+width+'%"></i></span><span>'+(accuracyMode ? pc(r.accuracy) : num(r.bytes)+' B')+'</span></button>';
  }).join('');
  el('table').innerHTML = rows.map((r,i) => {
    const cells = ['<button>'+r.method+'</button>',num(r.bytes),ratio(r),pc(r.accuracy),i ? r.encodeMs.toFixed(4) : '—',i ? r.decodeMs.toFixed(4) : '—',i ? (r.verified ? 'Verified' : 'Lossy') : 'Reference'];
    return '<tr data-i="'+i+'" class="'+(i===method?'active':'')+'"><td>'+cells.join('</td><td>')+'</td></tr>';
  }).join('');
  showDigit(0);
}

function showDigit(step) {
  const samples = network.samples;
  sample = (sample + step + samples.length) % samples.length;
  const {pixels,label,predictions} = samples[sample];
  el('count').textContent = (sample + 1) + ' / ' + samples.length;
  const ctx = el('digit').getContext('2d');
  pixels.flat().forEach((p,i) => {
    ctx.fillStyle = 'rgb(' + [12 + p * 10, 38 + p * 13, 45 + p * 11].join(',') + ')';
    ctx.fillRect(i % 8, Math.floor(i / 8), 1, 1);
  });
  el('pred').innerHTML = [['Label',label],['FP32',predictions[0]],['Selected',predictions[method]]].map(([key,v],i) =>
    '<div><small>'+key+'</small><strong class="'+(i ? (v===label?'good':'bad'):'')+'">'+v+'</strong></div>').join('');
  const name = network.rows[method].method;
  el('note').textContent = name + (predictions[method] === label ? ' correctly identifies this digit.' : ' misclassifies this digit.') + ' Test accuracy covers the full test split.';
}

function exportResults() {
  const fields = ['method','bytes','accuracy','encodeMs','decodeMs','verified'];
  const records = LAB.models.flatMap(m => m.rows.map(r => [m.name,...fields.map(f => r[f])]));
  const csv = [['model',...fields],...records].map(record => record.map(v => '"'+String(v).replaceAll('"','""')+'"').join(',')).join('\r\n');
  const link = document.createElement('a');
  link.href = URL.createObjectURL(new Blob([csv], {type:'text/csv'}));
  link.download = 'neurocompress-results.csv';
  link.click();
  setTimeout(() => URL.revokeObjectURL(link.href),1000);
}

if (window.LAB?.models?.length) {
  el('model').replaceChildren(...LAB.models.map(m => new Option(m.name)));
  el('model').onchange = pickModel;
  el('method').onchange = e => selectRow(e.target.selectedIndex);
  for (const id of ['table','chart']) {
    el(id).onclick = event => {
      const target = event.target.closest('[data-i]');
      if (!target) return;
      selectRow(Number(target.dataset.i));
      const updated = el(id).querySelector('[data-i="'+method+'"]');
      (id === 'table' ? updated.querySelector('button') : updated).focus({preventScroll:true});
    };
  }
  Array.from(el('tabs').children).forEach((tab,i) => tab.onclick = () => {
    accuracyMode = Boolean(i);
    for (const button of el('tabs').children) button.setAttribute('aria-pressed',button === tab);
    selectRow(method);
  });
  el('prev').onclick = () => showDigit(-1);
  el('next').onclick = () => showDigit(1);
  method = Math.max(0,LAB.models[0].rows.findIndex(r => r.method === 'INT8'));
  pickModel();
  el('export').onclick = exportResults;
  el('export').disabled = false;
  el('error').hidden = true;
  el('lab').hidden = false;
}

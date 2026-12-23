const fs=require('node:fs');
const [header,...lines]=fs.readFileSync('pretrained/metrics.csv','utf8').trim().split(/\r?\n/);
const columns=header.split(',');
const rows=lines.map(line=>{
  const cells=line.split(',');
  if(cells.length!==columns.length) throw Error('Unexpected CSV format');
  return Object.fromEntries(columns.map((key,i)=>[key,cells[i]]));
});
if(!rows.length || rows.some(r=>!(+r.bytes>0 && +r.n>0 && +r.correct<=+r.n)))throw Error('Invalid metrics');
fs.writeFileSync('results/pretrained.js','window.pretrainedRows='+JSON.stringify(rows)+';\n');

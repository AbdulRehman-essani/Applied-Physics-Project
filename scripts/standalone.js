// Build a portable HTML copy with the same local styles, weights and scripts.
const fs = require('node:fs');
const read = path => fs.readFileSync(path,'utf8');
const html = read('scripts/dashboard.template')
  .replace(/<link rel="stylesheet" href="([\w.-]+)">/g, (_,file)=>'<style>'+read(file)+'</style>')
  .replace(/<script src="([\w./-]+)"><\/script>/g, (_,file)=>'<script>'+read(file).replace(/<\/script/gi,'<\\/script')+'</script>');
if (/<script src=|<link rel="stylesheet"/.test(html)) throw Error('Unresolved asset');
fs.writeFileSync('NeuroCompress.html',html);
fs.writeFileSync('index.html',html);

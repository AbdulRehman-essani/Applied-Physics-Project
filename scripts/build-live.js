const fs = require('node:fs');
const models = [16,64].map(h => fs.readFileSync('results/MLP-'+h+'.bin','base64'));
const test = JSON.parse(fs.readFileSync('data/test.json','utf8'));
fs.writeFileSync('live-data.js','window.liveData = '+JSON.stringify({models,test})+';\n');

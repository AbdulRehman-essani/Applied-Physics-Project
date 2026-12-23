const assert=require('node:assert/strict');
global.window=global;
require('../live-data.js');
require('../live-engine.js');
require('../results/data.js');
(async()=>{
  for(const [i,model] of LAB.models.entries()){
    const raw=Buffer.from(liveData.models[i],'base64');
    for(const method of Engine.methods){
      const r=await Engine.run(i,method);
      const ref=model.rows.find(row=>row.method===method) || model.rows[0];
      assert.equal(r.verified,['Gzip','FP32','LZ4'].includes(method));
      assert.equal(+r.accuracy.toFixed(4),ref.accuracy);
      if(method==='FP16') assert.deepEqual(Buffer.from(r.file),Buffer.from(new Float16Array(new Float32Array(Uint8Array.from(raw).buffer)).buffer));
      console.log(model.name,method,r.file.length,r.accuracy.toFixed(2));
    }
  }
})();

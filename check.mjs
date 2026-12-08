import assert from 'node:assert/strict';
import {hardware,models,quants,speed} from './dist/data.mjs';
import {fitSpeed,predictSpeed,fitQuality,memory,recommend,modelFile} from './dist/engine.mjs';
import {cleanModelPatch,updateProfile,nextQuestion,toProfile} from './dist/chat.mjs';

const avg=xs=>xs.reduce((a,b)=>a+b,0)/xs.length;
const error=(estimated,measured)=>({abs:Math.abs(estimated-measured),pct:Math.abs(estimated/measured-1)*100});
const gb=speed.filter(r=>r.device==='gb10');
const speedFold=[],qualityFold=[];
for(const model of models){
  const fit=fitSpeed(gb.filter(r=>r.model!==model.id));
  for(const row of gb.filter(r=>r.model===model.id)){
    const pred=predictSpeed(model,row.quant,273,fit);
    speedFold.push({model:model.id,quant:row.quant,measured:row.tps,predicted:pred,...error(pred,row.tps)});
  }
  const expected=fitQuality(models.filter(m=>m.id!==model.id));
  for(const quant of quants){
    const measured=100*model.variants.F16.ppl/model.variants[quant].ppl;
    qualityFold.push({model:model.id,quant,measured,predicted:expected[quant],...error(expected[quant],measured)});
  }
}
const transfer=speed.find(r=>r.device==='rtx3060');
const transferPred=predictSpeed(models[1],transfer.quant,hardware.rtx3060.bandwidth,fitSpeed(gb));
const transferError=error(transferPred,transfer.tps);

const scenarios=[
 ['12 GiB desktop / 7B quality','rtx3060',12,4096,'7B','quality','Q8_0','quality'],
 ['8 GiB Apple / 7B, 8k','m1',8,8192,'7B','balanced','Q4_K_M','tie'],
 ['24 GiB desktop / 32B quality, 2k','rtx4090',24,2048,'32B','quality','Q5_K_M','quality'],
 ['3.7 GiB GPU budget / 3B, 16k','rtx3060',3.7,16384,'3B','balanced','Q3_K_M','fit'],
 ['8 GiB CPU / 7B quality','cpu',8,4096,'7B','quality','Q4_K_M','tie'],
 ['128 GiB GB10 / 14B speed','gb10',128,4096,'14B','speed','Q3_K_M','speed-estimate'],
 ['4 GiB CPU / 32B, 32k','cpu',4,32768,'32B','quality',null,'neither-fit'],
];
const outcomes=scenarios.map(([name,device,capacity,context,target,priority,expected,decision])=>{
  const {ranked,candidates}=recommend({device,capacity,context,target,priority});
  const top=ranked[0], baseline=candidates.find(c=>c.q==='Q4_K_M');
  assert.equal(top?.q??null,expected,name);
  assert.ok(ranked.every(c=>c.footprint.total<=capacity),name);
  if(decision==='quality') assert.ok(top.quality>baseline.quality && baseline.fits);
  if(decision==='fit') assert.ok(top.fits&&!baseline.fits);
  if(decision==='tie') assert.equal(top.q,baseline.q);
  if(decision==='speed-estimate') assert.ok(top.tps>baseline.tps && top.evidence.includes('estimate'));
  if(decision==='neither-fit') assert.ok(!top&&!baseline.fits);
  return {name,decision,advisor:top?{q:top.q,mem:top.footprint.total,quality:top.quality,tps:top.tps}:null,
    baseline:{q:baseline.q,mem:baseline.footprint.total,quality:baseline.quality,tps:baseline.tps,fits:baseline.fits}};
});
const chats=[
 {turns:['I have an RTX 3060','12 GB VRAM','7B for coding, 4k context'],expected:{device:'rtx3060',capacity:12,context:4096,target:'7B',use:'coding'}},
 {turns:['8 GB unified memory','MacBook with base M1, fastest'],expected:{device:'m1',capacity:8,priority:'speed'}},
 {turns:['CPU only with 16 GB RAM, 3B','Actually make that 8 GB RAM and 2k context'],expected:{device:'cpu',capacity:8,target:'3B',context:2048}},
 {turns:['RTX 3060 12 GB VRAM','Switch to RTX 4090','24 GB VRAM'],expected:{device:'rtx4090',capacity:24}},
 {turns:['DGX Spark with 128 GB unified memory, 32B and 8k context'],expected:{device:'gb10',capacity:128,target:'32B',context:8192}},
 {turns:['RTX 4090 laptop with 16 GB VRAM'],question:/which hardware/i},
 {turns:['3060 Ti and 8 GB VRAM'],question:/which hardware/i},
 {turns:['Base M1, 8 GB, 70B'],question:/catalog model/i},
 {turns:['RTX 3060, 12 GB, 64k context'],question:/32,768/},
 {turns:['RTX 3060 with 32 GB system RAM'],question:/dedicated vram/i},
 {turns:['I want a 7B model'],question:/which hardware/i},
 {turns:['Xeon E5-2665, 16 GB RAM and 7B'],expected:{device:'cpu',cpuMatch:true,capacity:16,target:'7B'}},
];
for(const {turns,expected,question} of chats){
  let p={}, unsupported=false;
  for(const turn of turns){const update=updateProfile(p,turn);p=update.next;unsupported=update.unsupported;}
  if(question) assert.match(nextQuestion(p,unsupported),question,turns.join(' / '));
  else {
    assert.equal(nextQuestion(p,unsupported),null);
    const profile=toProfile(p);
    for(const [key,v] of Object.entries(expected)) assert.equal(profile[key],v,turns.join(' / '));
  }
}
assert.deepEqual(cleanModelPatch({device:'cpu',ram:16,context:-1,confidence:2,tps:300}),{device:'cpu',ram:16});
assert.equal(updateProfile({},'RTX 3060 laptop with 8 GB VRAM',{device:'rtx3060',vram:8}).next.device,null);
assert.match(modelFile(models[1],'Q4_K_M'),/^https:\/\/huggingface\.co\//);
assert.ok(memory(models[1],'Q4_K_M',8192,'vram').kv===2*memory(models[1],'Q4_K_M',4096,'vram').kv);

const report={speed:{n:speedFold.length,mae:avg(speedFold.map(r=>r.abs)),mape:avg(speedFold.map(r=>r.pct)),folds:speedFold},
  transfer:{pred:transferPred,actual:transfer.tps,...transferError},
  quality:{n:qualityFold.length,mae:avg(qualityFold.map(r=>r.abs)),maeWithoutQ3:avg(qualityFold.filter(r=>r.quant!=='Q3_K_M').map(r=>r.abs)),folds:qualityFold},
  recommendations:outcomes,chatFixtures:chats.length,
  memory: [2048,4096,8192,16384,32768].map((ctx,i)=>({ctx,published:[5.4,5.6,6.0,7.0,8.9][i],
    estimate: memory(models[1],'Q4_K_M',ctx,'vram').total*2**30/1e9}))};
console.log(JSON.stringify(report,null,2));

import {hardware, models, quants, speed} from './data.mjs';

import {bundledContributions} from './observations.mjs';

const ratio = (m, q) => m.variants.F16.ppl / m.variants[q].ppl * 100;
const weightsGB = (m,q) => m.variants[q].sizeMiB * 2**20 / 1e9;
const mean = xs => xs.reduce((a,b)=>a+b,0)/xs.length;

export function fitSpeed(records) {
  const xs = records.map(r=>Math.log(weightsGB(models.find(m=>m.id===r.model),r.quant)));
  const ys = records.map(r=>Math.log(r.tps));
  const mx = mean(xs), my = mean(ys);
  const slope = xs.reduce((sum,x,i)=>sum+(x-mx)*(ys[i]-my),0) /
    xs.reduce((sum,x)=>sum+(x-mx)**2,0);
  return {slope,intercept:my-slope*mx};
}

export function predictSpeed(m,q,bw,fit) {
  return Math.exp(fit.intercept + fit.slope * Math.log(weightsGB(m,q))) * bw/hardware.gb10.bandwidth;
}

export function fitQuality(trainingModels) {
  return Object.fromEntries(quants.map(q=>{
    const penalties = trainingModels.map(m=>Math.log(m.variants[q].ppl / m.variants.F16.ppl));
    penalties.sort((a,b)=>a-b);
    const mid = Math.floor(penalties.length/2);
    const median = penalties.length % 2 ? penalties[mid] : (penalties[mid-1]+penalties[mid])/2;
    return [q,100 * Math.exp(-median)];
  }));
}

export const fittedSpeed = fitSpeed(speed.filter(r=>r.device==='gb10'));
export function memory(m,q,context,kind) {
  const weights = m.variants[q].sizeMiB/1024;
  const kv = 2 * 2 * m.layers * m.kvHeads * m.headDim * context / 2**30;
  const overhead = kind==='vram' ? 1.5 : 3;
  return {weights,kv,overhead,total:weights+kv+overhead};
}

export function recommend(profile,observations=bundledContributions) {
  const {device,capacity,context=4096,target='auto',priority='balanced'}=profile;
  const h = hardware[device];
  if (!h || !Number.isFinite(capacity) || capacity<=0 || !Number.isInteger(context) || context<1)
    throw new Error('Enter a supported device, memory capacity and context length.');
  const available = models.filter(m=>target==='auto' || m.id===target);
  const local=observations.filter(r=>r.device===device && r.context===context);
  const localFit=local.length>=3 && new Set(local.map(r=>r.model)).size>=2 ? fitSpeed(local) : null;
  const candidates = available.flatMap(m=>quants.map(q=>{
    const footprint=memory(m,q,context,h.kind);
    const observed=local.find(r=>r.model===m.id && r.quant===q);
    const row=speed.find(r=>r.model===m.id && r.quant===q && r.device===device &&
      (device!=='cpu' || profile.cpuMatch));
    const shortContext= context<=4096;
    // The 3060 Ollama run and GB10 tg128 have different protocols.
    const tps=observed?.tps ?? (localFit ? predictSpeed(m,q,273,localFit) :
      row && shortContext ? row.tps : h.bandwidth && shortContext ? predictSpeed(m,q,h.bandwidth,fittedSpeed) : null);
    return {m,q,footprint,tps,
      evidence:tps===null?'unavailable':observed?'LM Studio measurement':localFit?'LM Studio estimate':row?'published measurement':'short-context estimate',
      speedSource:tps===null || observed || localFit?null:(row?.source ?? speed[0].source),
      protocol:tps===null?null:observed?'LM Studio chat benchmark at this context':localFit?'Fit to LM Studio runs for this hardware profile':(row?.protocol ?? (device==='gb10'?'GB10 log-linear fit':'GB10 fit scaled by peak bandwidth · exploratory')),
      quality:ratio(m,q),ppl:m.variants[q].ppl,taskQuality:observed?.quality,taskBaseline:local.find(r=>r.model===m.id && r.quant==='F16')?.quality,
      fits:context<=m.contextLimit && footprint.total<=capacity};
  }));
  const viable=candidates.filter(c=>c.fits);
  const pool=viable.filter(c=>c.quality>=90);
  const ranked=pool.length?pool:viable;
  const size=c=>Number.parseInt(c.m.id,10);
  const fast=(a,b) => (b.tps??0)-(a.tps??0) || a.footprint.total-b.footprint.total;
  ranked.sort((a,b)=>{
    if(priority==='speed') return fast(a,b);
    if(priority==='quality') return size(b)-size(a) || b.quality-a.quality;
    return size(b)-size(a) || Number(b.quality>=97)-Number(a.quality>=97) || fast(a,b) || b.quality-a.quality;
  });
  return {ranked,candidates};
}

export function modelFile(m,q) {
  return m.repo + '/tree/main';
}
export function launchCommand(m,q,context,device) {
  return 'llama-cli -hf ThomasBaruzier/' + m.name + '-GGUF:' + q + ' -c ' + context +
    ' -ngl ' + (hardware[device].kind==='ram'?0:99) + ' -cnv';
}

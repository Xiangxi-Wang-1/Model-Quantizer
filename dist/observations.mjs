import {hardware,models} from './data.mjs';

export const schema = 'model-quantizer/lmstudio-v1';
export {bundledContributions} from './local-data.mjs';
export const reportKey = r => [r.device,r.model,r.quant,r.context,r.offload,r.protocol].join('|');

export function validateReport(r) {
  const m = models.find(m=>m.id===r?.model);
  const h = hardware[r?.device];
  if (r?.schema!==schema || !m || !h || !Object.hasOwn(m.variants,r.quant) ||
      !Number.isInteger(r.context) || r.context<256 || r.context>m.contextLimit ||
      r.protocol!=='lmstudio-chat-v1' || !['cpu','auto'].includes(r.offload) ||
      (h.kind==='ram') !== (r.offload==='cpu') ||
      !Number.isFinite(r.tps) || r.tps<=0 || r.tps>5000 ||
      !Number.isInteger(r.runs) || r.runs<2 || r.runs>10 ||
      !Number.isFinite(r.ramGiB) || r.ramGiB<1 || r.ramGiB>4096 ||
      !Number.isFinite(r.ttft) || r.ttft<0 || r.ttft>3600) {
    throw new Error('The file is not a compatible LM Studio benchmark report.');
  }
  const quality={};
  for (const k of ['coding','reasoning','longContext']) {
    const x=r.quality?.[k];
    if (!x || typeof x!=='object' || !Number.isInteger(x.passed) || !Number.isInteger(x.total) ||
      x.total<1 || x.total>10 || x.passed<0 || x.passed>x.total) {
      throw new Error('The report has invalid task scores.');
    }
    quality[k]={passed:x.passed,total:x.total};
  }
  const {device,model,quant,context,protocol,offload,tps,runs,ramGiB,ttft}=r;
  return {schema,device,model,quant,context,protocol,offload,tps,runs,ramGiB,ttft,quality};
}

export function mergeReports(old, additions) {
  const byProfile = new Map(old.map(r=>[reportKey(r),r]));
  for (const raw of additions) {
    const r=validateReport(raw);
    byProfile.set(reportKey(r),r);
  }
  return [...byProfile.values()];
}

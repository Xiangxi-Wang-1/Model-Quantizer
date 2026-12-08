import {hardware} from './data.mjs';
export const defaults = {context:4096,target:'auto',priority:'balanced',use:'general'};
const devicePatterns = {
  i71255u:/\b(?:i7[ -]?)?1255u\b/i,
  rtx3060:/\b(?:rtx\s*)?3060(?!\s*(?:ti|mobile|laptop))\b/i,
  rtx4090:/\b(?:rtx\s*)?4090(?!\s*(?:mobile|laptop|d))\b/i,
  m1:/\bm1(?!\s*(?:pro|max|ultra))\b/i,
  gb10:/\b(?:gb10|dgx\s+spark|gigabyte\s+atom)\b/i,
  cpu:/\b(?:cpu[ -]?only|no (?:dedicated )?(?:gpu|graphics card)|xeon e5-2665|on (?:the |my )?cpu)\b/i
};
const usableMemory=/\b(\d+(?:\.\d+)?)\s*gi?b\s*(?:of\s+)?(?:currently\s+)?(?:free|available|usable)\b/i;
const memoryPatterns = {
  vram:/\b(\d+(?:\.\d+)?)\s*gi?b\s*(?:of\s+)?(?:dedicated\s+)?(?:vram|video memory)\b/i,
  ram:/\b(\d+(?:\.\d+)?)\s*gi?b\s*(?:of\s+)?(?:system\s+)?(?:ram|memory)\b/i,
  unified:/\b(\d+(?:\.\d+)?)\s*gi?b\s*(?:of\s+)?unified\s+(?:ram|memory)\b/i
};
const enums={
  device:Object.keys(hardware),target:['auto','3B','7B','14B','32B'],
  priority:['balanced','speed','quality'],use:['general','coding','writing']
};

export function parseRules(input,current) {
  const patch={};
  const devices=Object.entries(devicePatterns).filter(([,exp])=>exp.test(input)).map(([id])=>id);
  if (devices.includes("i71255u") && devices.includes("cpu")) devices.splice(devices.indexOf("cpu"),1);
  const unsupported=/\b(?:rtx\s*(?!(?:3060|4090)\b)\d{4}|(?:3060\s*ti|4090\s*d)\b|m[2345]\b|m1\s+(?:pro|max|ultra)|(?:3060|4090).*\b(?:laptop|mobile)\b|(?:laptop|mobile).*\b(?:3060|4090)|(?:radeon|arc)\s+(?:rx\s*)?\w*\d{3,4})/i.test(input);
  if (devices.length===1 && !unsupported) patch.device=devices[0];
  if (unsupported || devices.length>1) patch.device=null;
  const kind=hardware[patch.device ?? current.device]?.kind;
  for(const [key,regex] of Object.entries(memoryPatterns)){
    const match=input.match(regex);
    if (match) patch[key]=Number(match[1]);
  }
  const free=input.match(usableMemory);
  if (kind && free) patch[kind]=Number(free[1]);
  const generic=input.match(/\b(\d+(?:\.\d+)?)\s*gi?b\b/gi);
  if (kind && generic?.length===1 && !Object.keys(memoryPatterns).some(k=>k in patch)) patch[kind]=parseFloat(generic[0]);
  if (kind==='unified' && !('unified' in patch) && patch.ram) patch.unified=patch.ram;
  if (/xeon e5-2665/i.test(input)) patch.cpuMatch=true;
  const context=input.match(/\b(\d[\d,]*(?:\.\d+)?)\s*(k\b)?\s*(?:tokens?\b|context\b)/i) ??
    input.match(/\bcontext\s+(?:of\s+)?(\d[\d,]*(?:\.\d+)?)\s*(k\b)?/i);
  if (context) patch.context=Number(context[1].replaceAll(',',''))*(context[2]?1024:1);
  const target=input.match(/\b(\d+(?:\.\d+)?)\s*b\b/i);
  if (/\b(?:any model|auto(?:matic)?|choose the model)\b/i.test(input)) patch.target='auto';
  else if (target) patch.target=target[1]+'B';
  if (/\b(?:speed|fastest|faster|low latency|responsive)\b/i.test(input)) patch.priority='speed';
  if (/\b(?:quality|accuracy|fidelity)\b/i.test(input)) patch.priority='quality';
  if (/\bbalanced\b/i.test(input)) patch.priority='balanced';
  if (/\b(?:coding|code|programming)\b/i.test(input)) patch.use='coding';
  if (/\b(?:writing|drafting)\b/i.test(input)) patch.use='writing';
  if (/\b(?:general|chatting)\b/i.test(input)) patch.use='general';
  return {patch,unsupported:unsupported || devices.length>1};
}

export const schema={type:'object',additionalProperties:false,properties:{
  ...Object.fromEntries(Object.entries(enums).map(([key,values])=>[key,{type:'string',enum:values}])),
  ...Object.fromEntries(['ram','unified','vram','context'].map(key=>[key,{type:'number'}]))
}};
export const system='Extract only explicitly stated or clearly paraphrased values from the latest user message. Omit missing or uncertain fields. Never infer memory from GPU name. Devices available: cpu (CPU-only), i71255u (Intel Core i7-1255U), m1 (base Apple M1), rtx3060 and rtx4090 (desktop), gb10 (DGX Spark). target is model size requested. context is an integer count of tokens. Memory fields are positive numbers in the units entered. Use vram for dedicated GPU memory, ram for CPU system memory, unified for shared memory. priority is balanced, speed, or quality. Do not provide recommendations or measurements.';

export function cleanModelPatch(raw) {
  if (!raw || typeof raw!=='object' || Array.isArray(raw)) return {};
  return Object.fromEntries(Object.entries(raw).filter(([key,v])=>{
    if (Object.hasOwn(enums,key)) return enums[key].includes(v);
    if (['vram','unified','ram'].includes(key)) return Number.isFinite(v) && v>0 && v<=4096;
    return key==='context' && Number.isInteger(v) && v>0 && v<=1048576;
  }));
}

export async function makeLocalExtractor() {
  const lm=globalThis.LanguageModel;
  if (!lm || await lm.availability()==='unavailable') throw new Error('On-device AI is unavailable in this browser.');
  return lm.create({initialPrompts:[{role:'system',content:system}]});
}
export async function parseWithModel(session,message) {
  const turn=await session.clone();
  try {
    return cleanModelPatch(JSON.parse(await turn.prompt(message,{responseConstraint:schema,signal:AbortSignal.timeout(12000)})));
  } finally { turn.destroy(); }
}

export function updateProfile(old,input,modelPatch={}) {
  const {patch,unsupported}=parseRules(input,old);
  const ordered={...cleanModelPatch(modelPatch),...patch};
  const next={...old,...ordered};
  if (Object.hasOwn(ordered,'device') && ordered.device!==old.device && (old.device || ordered.device===null)) {
    for (const kind of Object.keys(memoryPatterns)) {
      if (!(kind in ordered)) delete next[kind];
    }
    if (!('cpuMatch' in ordered)) delete next.cpuMatch;
  }
  return {next,unsupported};
}
export function nextQuestion(p,unsupported=false) {
  if (!p.device || unsupported) return 'Which hardware should I use? Try Intel i7-1255U, CPU only, base Apple M1, RTX 3060 desktop, RTX 4090 desktop, or NVIDIA GB10.';
  if (p.target && !enums.target.includes(p.target)) return 'Which catalog model should I compare? Choose Qwen2.5 3B, 7B, 14B, 32B, or say “any model”.';
  const kind=hardware[p.device].kind;
  const capacity=p[kind];
  if (!Number.isFinite(capacity) || capacity<=0 || capacity>4096) return 'How much '+
    ({ram:'system RAM',unified:'unified memory',vram:'dedicated VRAM'}[kind])+' do you have? Give the amount in GB.';
  if (p.context!==undefined && (!Number.isInteger(p.context) || p.context<1 || p.context>32768))
    return 'What context length should I budget? The catalog supports up to 32,768 tokens. Try “8k context”.';
  return null;
}
export function toProfile(p) {
  return {...defaults,...p,capacity:p[hardware[p.device].kind]};
}

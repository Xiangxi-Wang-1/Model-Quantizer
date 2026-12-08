import {availableParallelism} from 'node:os';
import {predictSpeed,predictQuality} from './predictor.mjs';

const G=2**30;
const finite=n=>typeof n==='number'&&Number.isFinite(n);
const positive=n=>finite(n)&&n>0;
export const round=(n,d=2)=>Math.round(n*10**d)/10**d;
const fam=(name,arch)=>(name+' '+arch).toLowerCase().match(/smollm|gemma|qwen|llama|mistral|deepseek|phi|glm|nemotron|granite/)?.[0]??arch;
const supportedModes=['cpu','cuda','metal','vulkan','rocm','sycl'];
const inModes=new Set(supportedModes);
export const modes=supportedModes;

export function describeModel(data,filename) {
 const arch=data.get('general.architecture');
 if(typeof arch!=='string'||!arch||!positive(data.get('tensor.parameters')))throw Error('GGUF is missing architecture or tensor metadata.');
 const name=String(data.get('general.name')||filename).slice(0,140);
 const g=key=>data.get(arch+'.'+key);
 const width=g('embedding_length'), heads=g('attention.head_count'), layers=g('block_count');
 const kv=g('attention.head_count_kv')??heads;
 const key=g('attention.key_length'), value=g('attention.value_length');
 const keys=Array.from(data.keys());
 const hybrid=keys.some(k=>k.startsWith(arch+'.ssm.'))||/mamba|rwkv|recurrent|jamba|qwen3next|qwen35|deepseek2|deepseek3|kimi/.test(arch);
 let bytesPerToken=null;
 if(!hybrid&&Number.isInteger(layers)&&layers>0&&layers<4096) {
   const sum=Array.from({length:layers},(_,i)=>{
      const h=Array.isArray(heads)?heads[i]:heads;
      const k=Array.isArray(kv)?kv[i]:kv;
      const d=width/h;
      return positive(h)&&positive(k)&&positive(key??d)&&positive(value??d)?2*k*((key??d)+(value??d)):NaN;
   }).reduce((a,b)=>a+b,0);
   if(positive(sum))bytesPerToken=sum;
 }
 return {arch,name,family:fam(name,arch),params:data.get('tensor.parameters')/1e9,
   maxContext:positive(g('context_length'))?g('context_length'):null,bytesPerToken,layers,
   moe:positive(g('expert_count'))};
}
export function setup(req,model) {
 const mode=String(req.mode??'cpu').toLowerCase();
 const capacity=Number(req.capacity),context=Number(req.context),bandwidth=Number(req.bandwidth)||null;
 const priority=String(req.priority??'balanced');
 const hostThreads=availableParallelism();
 const threads=Number(req.threads??Math.min(hostThreads,4));
 if(!inModes.has(mode)||!positive(capacity)||capacity>4096||
   !Number.isInteger(context)||context<512||context>1048576||
   !Number.isInteger(threads)||threads<1||threads>256||
   (bandwidth!==null&&(!positive(bandwidth)||bandwidth>20000))||
   !['balanced','speed','quality'].includes(priority)) throw Error('Enter a valid runtime, memory budget, context, thread count, and priority.');
 if(model.maxContext&&context>model.maxContext)throw Error('Context exceeds this GGUF’s declared training context of '+model.maxContext+' tokens.');
 return {mode,capacity,context,bandwidth,priority,threads,hostThreads,flash:req.flash===true,
   device:String(req.device||'Local '+mode.toUpperCase()).slice(0,100),use:String(req.use??'general').slice(0,280),
   gpuLayers:mode==='cpu'?0:99,recipe:req.recipe==='imatrix'?'imatrix':'plain'};
}
function memory(model,hw,weightGiB) {
 const reserve=hw.mode==='cpu'||hw.mode==='metal'?2:1;
 const cache=model.bytesPerToken===null?null:model.bytesPerToken*hw.context/G;
 return {weights:weightGiB,cache,reserve,estimated:cache===null?null:weightGiB+cache+reserve,
    fits:cache===null?null:weightGiB+cache+reserve<=hw.capacity};
}
const rankValue=(x,metric)=>x[metric]?.value??null;
export function candidateOrder(candidates,priority) {
 const rows=candidates.filter(x=>x.memory.fits!==false);
 const speeds=rows.flatMap(x=>x.speed?[x.speed.value]:[]),topSpeed=Math.max(...speeds,1);
 const utility=x=> (rankValue(x,'quality')??0)/100*0.62+(rankValue(x,'speed')??0)/topSpeed*0.38;
 return [...rows].sort((a,b)=>{
   if(a.memory.fits!==b.memory.fits)return Number(b.memory.fits===true)-Number(a.memory.fits===true);
   if(priority==='speed'&&speeds.length)return (rankValue(b,'speed')??0)-(rankValue(a,'speed')??0)||b.format.bpw-a.format.bpw;
   if(priority==='quality'||!speeds.length) {
     return (rankValue(b,'quality')??0)-(rankValue(a,'quality')??0)||
       (priority==='speed'?a.format.bpw-b.format.bpw:Math.abs(a.format.bpw-5.05)-Math.abs(b.format.bpw-5.05));
   }
   return utility(b)-utility(a)||a.memory.weights-b.memory.weights;
 });
}
export function makeCandidates(model,hw,formats,bundle) {
 const speedFactor=Math.max(bundle.metrics.heldOutDevice.factor90??1,bundle.metrics.heldOutFamily.factor90??1);
 const qualityError=bundle.metrics.qualityByRecipe?.[hw.recipe]?.error90;
 return formats.map(format=>{
   const weights=model.params*1e9*format.bpw/8/G+0.08;
   const features={...hw,params:model.params,moe:model.moe,family:model.family,quant:format.name,
     depth:hw.context,weightGiB:weights};
   const ts=predictSpeed(bundle.speed,features);
   const q=qualityError==null?null:predictQuality(bundle.quality,features);
   return {format,memory:memory(model,hw,weights),
     speed:ts===null?null:{value:round(ts),low:round(ts/speedFactor),high:round(ts*speedFactor),kind:'estimated'},
     quality:q===null?null:{value:round(q),low:round(Math.max(0,q-qualityError)),high:round(Math.min(100,q+qualityError)),
       kind:'estimated',metric:'perplexity ratio'}};
 });
}
export function measurementNeeded(top,alternate,priority){
 if(!top||!alternate)return false;
 if(top.memory.fits===null||alternate.memory.fits===null)return true;
 if(priority==='quality')return !top.quality||!alternate.quality||top.quality.low<=alternate.quality.high;
 return !top.speed||!alternate.speed||top.speed.low<=alternate.speed.high||
   (priority==='balanced'&&(!top.quality||!alternate.quality));
}
export function eligiblePair(ranked,hw){
 const top=ranked[0];
 if(!top)return [];
 const alternatives=ranked.slice(1);
 const q4=alternatives.find(c=>c.format.name==='Q4_K_M');
 const challenger=(hw.priority==='speed'&&!top.speed?q4:null)??(hw.priority==='quality'&&!top.quality?alternatives.find(c=>c.format.bpw-top.format.bpw>=0.55):null)??
   alternatives.find(c=>Math.abs(c.format.bpw-top.format.bpw)>=0.55)??alternatives[0];
 return [top,...(challenger&&measurementNeeded(top,challenger,hw.priority)?[challenger]:[])];
}
export function pickMeasured(trials,priority){
 const good=trials.filter(x=>x.speed);
 if(!good.length)return null;
 if(priority==='speed')return [...good].sort((a,b)=>b.speed.value-a.speed.value)[0];
 if(good.length!==trials.length||!good.every(r=>r.quality))return null;
 if(priority==='quality')return [...good].sort((a,b)=>b.quality.value-a.quality.value||b.speed.value-a.speed.value)[0];
 const maxSpeed=Math.max(...good.map(r=>r.speed.value));
 const score=x=>0.62*x.quality.value/100+0.38*x.speed.value/maxSpeed;
 return [...good].sort((a,b)=>score(b)-score(a))[0];
}

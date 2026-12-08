import {parseArgs} from 'node:util';
import {execFile} from 'node:child_process';
import {promisify} from 'node:util';
import {totalmem} from 'node:os';
import {writeFile} from 'node:fs/promises';
import {resolve} from 'node:path';
import {fileURLToPath} from 'node:url';
import {hardware,models} from './dist/data.mjs';
import {schema,validateReport} from './dist/observations.mjs';

const run=promisify(execFile);
const fixedTests={
  coding:[
    ['vals = [1, 2, 3, 4]\nprint(sum(x*x for x in vals if x % 2 == 0))','20'],
    ['a = [4, 1, 4, 2]\nprint(sorted(set(a))[1])','2'],
    ['def f(x):\n    return x[::-1][1:]\nprint(f("abcd"))','cba'],
  ],
  reasoning:[
    ['A drawer has eight blue and five red socks. What is the fewest socks you must draw blindly to guarantee a matching pair?','3'],
    ['A robot moves four units north then three east. What is its Euclidean distance from the origin?','5'],
    ['A production line makes 18 parts per hour for 3 hours and rejects one third of them. How many good parts remain?','36'],
  ],
};
const throughputPrompt='Write a detailed, continuous technical explanation of how a PID controller responds to a step in the reference signal. Discuss the proportional, integral, and derivative terms, stability, saturation, discretization, and practical tuning. Continue for at least 300 words.';

function retrievalTest(context) {
  const count=Math.max(2,Math.floor((context-128)*0.69/18));
  const records=Array.from({length:count},(_,i)=>'Warehouse record '+(i+1)+' lists crate '+(34000+i*7)+' as packed, weighed and ready.');
  records[Math.floor(count/2)]='Calibration record OMEGA has access code 571392.';
  return [records.join('\n')+'\nWhat is the access code for calibration record OMEGA?','571392'];
}

async function request(route,body,port,token,fetcher) {
  const response=await fetcher('http://127.0.0.1:'+port+'/api/v1/'+route,{
    redirect:'error',signal:AbortSignal.timeout(300000),
    ...(body===undefined?{}:{method:'POST',body:JSON.stringify(body)}),
    headers:{'Content-Type':'application/json',...(token?{Authorization:'Bearer '+token}:{})}
  });
  if (!response.ok) throw new Error('LM Studio '+route+' returned HTTP '+response.status+'. Check the server and exact model key.');
  return response.json();
}

export async function benchmark(settings,{fetcher=fetch,cli=run,progress=()=>{}}={}) {
  const {key,model,quant,device,context,runs,port,token,ramGiB,lms='lms'}=settings;
  const h=hardware[device], m=models.find(m=>m.id===model);
  if (!h || !m || !Object.hasOwn(m.variants,quant) || !Number.isInteger(context) || context<256 ||
      context>32768 || !Number.isInteger(runs) || runs<2 || runs>10 || !Number.isInteger(port) ||
      port<1 || port>65535 || !Number.isFinite(ramGiB) || ramGiB<1 || ramGiB>4096 || !key || !/^[\w./@-]+$/.test(key) || key.startsWith('-')) {
    throw new Error('Use a catalog model and quant, a valid model key, context, run count, port, and RAM size.');
  }
  const call=(route,b)=>request(route,b,port,token,fetcher);
  const inventory=(await call('models')).models;
  const selected=inventory.find(x=>[x.key,x.selected_variant].includes(key) || x.variants?.includes(key));
  const ident=[selected?.key,selected?.display_name].join(' ');
  const namedQuant=key.includes('@')?key.split('@').at(-1):selected?.quantization?.name;
  const canonicalQuant=q=>q?.toUpperCase().replace(/^FP16$/,'F16');
  if (!selected || selected.format!=='gguf' || !ident.toLowerCase().includes('qwen2.5-'+model.toLowerCase()) ||
      /coder|vl|math/i.test(ident) || canonicalQuant(namedQuant)!==quant) {
    throw new Error('The installed model must match the selected Qwen2.5 Instruct GGUF size and quant. Use --list for exact keys.');
  }
  const cpu=h.kind==='ram';
  let instance=null;
  let owner=false;
  try {
    if (cpu) {
      // REST does not expose the GPU-offload switch. The CLI configures it explicitly.
      instance='mq-cpu-'+Date.now();
      await cli(lms,['load',key,'--gpu','off','--context-length',String(context),'--identifier',instance],
        {timeout:240000,windowsHide:true});
      owner=true;
    } else {
      const loaded=await call('models/load',{model:key,context_length:context,echo_load_config:true});
      instance=loaded.instance_id;
      owner=!!instance && !inventory.some(item=>item.loaded_instances?.some(row=>row.id===instance));
      if (!instance || loaded.load_config?.context_length!==context) throw new Error('LM Studio did not confirm the requested context length.');
    }
    const infer=(input,max)=>call('chat',{model:instance,input,context_length:context,temperature:0,max_output_tokens:max,store:false});
    await infer('Reply with the number 1.',8);
    const timings=[];
    for (let i=0;i<runs;i++) {
      progress('Timing run '+(i+1)+' of '+runs);
      const response=await infer(throughputPrompt,128);
      const {tokens_per_second:tps,time_to_first_token_seconds:ttft,total_output_tokens:tokens}=response.stats??{};
      if (!Number.isFinite(tps)||!Number.isFinite(ttft)||ttft<0||tokens<32||!Number.isFinite(tokens)) {
        throw new Error('LM Studio did not return usable timing stats. At least 32 generated tokens are required.');
      }
      timings.push({tps,ttft,tokens});
    }
    const quality={};
    for (const [suite,tests] of Object.entries({...fixedTests,longContext:[retrievalTest(context)]})) {
      progress('Checking '+suite);
      let passed=0;
      for (const [question,expected] of tests) {
        const response=await infer(question+'\nReply with only the final value.',40);
        const answer=response.output?.filter(item=>item.type==='message').map(item=>item.content).join('').trim();
        if (answer?.toLowerCase()===expected) passed++;
      }
      quality[suite]={passed,total:tests.length};
    }
    const average=k=>timings.reduce((s,x)=>s+x[k],0)/timings.length;
    const report=validateReport({schema,model,quant,device,context,runs,ramGiB,protocol:'lmstudio-chat-v1',
      offload:cpu?'cpu':'auto',tps:average('tps'),ttft:average('ttft'),quality});
    return {report,timings};
  } finally {
    if (owner) {
      try { await call('models/unload',{instance_id:instance}); }
      catch { progress('LM Studio did not unload the benchmark instance. Unload '+instance+' in Developer mode.'); }
    }
  }
}

async function main() {
  const options={
    key:{type:'string'},model:{type:'string',default:'3B'},quant:{type:'string',default:'Q4_K_M'},
    device:{type:'string',default:'i71255u'},context:{type:'string',default:'4096'},runs:{type:'string',default:'3'},
    port:{type:'string',default:'1234'},out:{type:'string'},lms:{type:'string'},list:{type:'boolean'},help:{type:'boolean'}
  };
  const {values:v}=parseArgs({options});
  if(v.help) {
    console.log('node benchmark.mjs --list [--port 1234]\nnode benchmark.mjs --key EXACT_MODEL_KEY --model 3B --quant Q4_K_M --device i71255u --context 4096 --out measurement.json\nOptions: --runs 3 --port 1234 --lms PATH. Without --out, nothing is saved.');
    return;
  }
  const token=process.env.LM_API_TOKEN;
  const port=Number(v.port);
  if(v.list) {
    if (!Number.isInteger(port)||port<1||port>65535) throw new Error('Invalid server port.');
    const result=await request('models',undefined,port,token,fetch);
    for (const x of result.models) if(x.format==='gguf') console.log(x.key,x.quantization?.name,x.variants?.join(' ')??'');
    return;
  }
  const result=await benchmark({...v,port,token,ramGiB:Math.round(totalmem()/2**30*10)/10,
    context:Number(v.context),runs:Number(v.runs)},{progress:console.error});
  console.log(JSON.stringify(result.report,null,2));
  if(v.out) await writeFile(v.out,JSON.stringify(result.report,null,2)+'\n',{flag:'wx'});
}
if(process.argv[1] && resolve(process.argv[1])===fileURLToPath(import.meta.url)) {
  main().catch(e=>{
    const suffix=e.message==='fetch failed'?' Start LM Studio’s local server at 127.0.0.1 first.':'';
    console.error(e.message+suffix);
    process.exitCode=1;
  });
}

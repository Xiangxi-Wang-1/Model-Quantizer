import assert from 'node:assert/strict';
import {benchmark} from './benchmark.mjs';
import {mergeReports} from './dist/observations.mjs';
import {recommend} from './dist/engine.mjs';
import {nextQuestion,toProfile,updateProfile} from './dist/chat.mjs';

const config={key:'community/qwen2.5-3b-instruct@q4_k_m',model:'3B',quant:'Q4_K_M',
  device:'i71255u',context:4096,runs:2,port:1234,ramGiB:31.6};
const calls=[];
const answer=body=>{
  const inputs=[
    ['even','20'],['x*x','20'],['sorted','2'],['x[::-1]','cba'],['socks','3'],
    ['robot','5'],['production','36'],['OMEGA','571392'],
  ];
  return inputs.find(([term])=>body.input.includes(term))?.[1]??'1';
};
const fetcher=async(url,init)=>{
  const path=new URL(url).pathname.split('/').slice(3).join('/');
  const body=init.body?JSON.parse(init.body):null;
  calls.push({path,body});
  const data=path==='models'?{models:[{format:'gguf',key:'community/qwen2.5-3b-instruct',
    display_name:'Qwen2.5-3B-Instruct',variants:[config.key],loaded_instances:[]}]}:
    path==='chat'?{output:[{type:'message',content:answer(body)}],
      stats:{tokens_per_second:12.5,time_to_first_token_seconds:0.21,total_output_tokens:120}}:{};
  return new Response(JSON.stringify(data),{status:200});
};
const cli=async (exe,args)=>{assert.equal(exe,'lms');assert.deepEqual(args.slice(0,6),
  ['load',config.key,'--gpu','off','--context-length','4096']);};
const {report}=await benchmark(config,{fetcher,cli});
assert.equal(report.tps,12.5);
assert.equal(report.quality.coding.passed,3);
assert.equal(report.quality.reasoning.passed,3);
assert.equal(report.quality.longContext.passed,1);
assert.equal(calls.at(-1).path,'models/unload');
assert.ok(calls.filter(x=>x.path==='chat').every(x=>x.body.store===false));
const imported=mergeReports([],[{...report,chat:'Discard this field',prompt:'Discard this field'}]);
assert.equal(imported[0].chat,undefined);
assert.equal(imported[0].prompt,undefined);
const laptop=updateProfile({},'Intel i7-1255U CPU only, 32 GB RAM, 10 GB currently available, 3B at 4k context.').next;
assert.equal(nextQuestion(laptop),null);
assert.equal(toProfile(laptop).capacity,10);
const rec=recommend(toProfile(laptop),imported).candidates.find(c=>c.q==='Q4_K_M');
assert.equal(rec.tps,12.5);
assert.equal(rec.evidence,'LM Studio measurement');
assert.equal(recommend({...toProfile(laptop),context:8192},imported).candidates.find(c=>c.q==='Q4_K_M').tps,null);

const add=(model,quant,tps)=>({...report,model,quant,tps});
const learned=mergeReports(imported,[add('3B','Q5_K_M',11),add('7B','Q4_K_M',6)]);
assert.equal(recommend(toProfile(laptop),learned).candidates.find(c=>c.q==='Q6_K').evidence,'LM Studio estimate');
assert.throws(()=>mergeReports([],[{...report,tps:-1}]),/compatible/);
await assert.rejects(benchmark({...config,quant:'Q8_0'},{fetcher,cli}),/must match/);
const interrupted=async(url,init)=>url.endsWith('/chat')?new Response('',{status:503}):fetcher(url,init);
await assert.rejects(benchmark(config,{fetcher:interrupted,cli}),/503/);
assert.equal(calls.at(-1).path,'models/unload');
console.log('Harness contract, cleanup, privacy, import, context-matching and calibration checks passed with a test double.');

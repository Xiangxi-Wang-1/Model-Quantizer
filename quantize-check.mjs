import assert from 'node:assert/strict';
import {mkdir,mkdtemp,readFile,rm,writeFile} from 'node:fs/promises';
import {join} from 'node:path';
import {tmpdir} from 'node:os';
import {createWorkbench,loadPredictors,parseGeneration,parsePerplexity} from './quantize.mjs';
import {readGgufHeader} from './gguf.mjs';
import {predictSpeed} from './predictor.mjs';

function u32(v){const b=Buffer.alloc(4);b.writeUInt32LE(v);return b;}
function u64(v){const b=Buffer.alloc(8);b.writeBigUInt64LE(BigInt(v));return b;}
function text(s){const b=Buffer.from(s);return Buffer.concat([u64(b.length),b]);}
function gguf(type,padding) {
  const fields=[['general.architecture',8,text('unseen-transformer')],['general.file_type',4,u32(type)],
    ['unseen-transformer.block_count',4,u32(36)],['unseen-transformer.embedding_length',4,u32(2048)],
    ['unseen-transformer.attention.head_count',4,u32(16)],['unseen-transformer.attention.head_count_kv',4,u32(4)]];
  return Buffer.concat([Buffer.from('GGUF'),u32(3),u64(1),u64(fields.length),
    ...fields.flatMap(([k,t,v])=>[text(k),u32(t),v]),text('weight'),u32(2),u64(4000),u64(3000),u32(type),u64(0),Buffer.alloc(padding)]);
}
async function settled(workbench,id) {
  for(let attempt=0;attempt<100;attempt++) {
    const job=workbench.job(id);
    if(job.status!=='running') return job;
    await new Promise(resolve=>setTimeout(resolve,10));
  }
  throw Error('Job timed out in test');
}
const root=await mkdtemp(join(tmpdir(),'mq-quantize-'));
try {
  const modelDir=join(root,'input'),outputDir=join(root,'output');
  await mkdir(modelDir);
  const file='An Unlisted Model.gguf', model=join(modelDir,file),source=gguf(1,512);
  await writeFile(model,source);
  await writeFile(join(modelDir,'already-low.gguf'),gguf(15,256));
  assert.equal(readGgufHeader(source,{includeTensors:true}).get('tensor.parameters'),12000000);
  assert.throws(()=>readGgufHeader(source.subarray(0,22)),/malformed/);
  const request={file,mode:'cpu',device:'Unlisted device without lookup',context:4096,capacity:10,priority:'balanced',threads:1};
  let args,outputType=15,release;
  const execute=async(exe,next,{onLog})=>{
    assert.equal(exe,'local-quantizer');
    if(next[0]==='--help')return {out:'  15  or  Q4_K_M  : example\n  17  or  Q5_K_M  : example',err:''};
    args=next;
    onLog('conversion starting');
    return new Promise(resolve=>{release=async()=>{await writeFile(next[1],gguf(outputType,256));resolve();};});
  };
  const bundle=await loadPredictors();
  const sourceExample=JSON.parse(await readFile(new URL('./benchmarks/speed.json',import.meta.url),'utf8'))[0];
  assert.ok(predictSpeed(bundle.speed,{...sourceExample,device:'Brand-new label'})>0);
  assert.equal(predictSpeed(bundle.speed,{...sourceExample,mode:'cpu'}),null);
  const mq=createWorkbench({modelDir,outputDir,quantizer:'local-quantizer',free:()=>16*2**30,execute,bundle});
  const plan=await mq.plan(request),second=await mq.plan(request);
  assert.equal(plan.model.arch,'unseen-transformer');
  assert.equal(plan.hardware.device,request.device);
  assert.equal(plan.recommendation.speed,null);
  assert.equal(plan.recommendation.quality,null);
  assert.equal(plan.recommendation.format.name,'Q4_K_M');
  assert.deepEqual(plan.trialFormats,['Q4_K_M','Q5_K_M']);
  await assert.rejects(mq.plan({...request,file:'../'+file}),/configured model folder/);
  await assert.rejects(mq.plan({...request,file:'already-low.gguf'}),/FP16/);
  const item=await mq.start(plan.id);
  await assert.rejects(mq.start(second.id),/current job/);
  assert.deepEqual(args.slice(2),['Q4_K_M','1']);
  await release();
  const finished=await settled(mq,item.id);
  assert.equal(finished.status,'complete',finished.error);
  assert.match(finished.trials[0].command,/llama-cli -m .* -c 4096 -ngl 0 -t 1 -fa off -cnv$/);
  assert.equal(readGgufHeader(await readFile(finished.trials[0].output)).get('general.file_type'),15);
  assert.deepEqual(await readFile(model),source);
  outputType=7;
  const failed=await mq.start(second.id);
  await release();
  const bad=await settled(mq,failed.id);
  assert.equal(bad.status,'failed');
  assert.match(bad.trials[0].error,/did not match/);
  const sample={out:JSON.stringify([{n_gen:64,n_prompt:0,n_depth:512,samples_ts:[10,13,11]}])};
  assert.equal(parseGeneration(sample,{mode:'cpu',context:512}).value,11);
  assert.throws(()=>parseGeneration(sample,{mode:'cuda',context:512}),/did not confirm/);
  assert.equal(parsePerplexity({err:'Final estimate: PPL = 5.12 +/- 0.8',out:''}),5.12);
  console.log('New hardware and architecture, learned inference, evidence abstention, path checks, job lifecycle, output verification, and measurement parsing passed.');
} finally {await rm(root,{recursive:true,force:true});}

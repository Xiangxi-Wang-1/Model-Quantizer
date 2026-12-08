import {randomUUID,createHash} from 'node:crypto';
import {spawn} from 'node:child_process';
import {freemem} from 'node:os';
import {lstat,mkdir,mkdtemp,realpath,rename,rm,statfs,readFile} from 'node:fs/promises';
import {basename,dirname,extname,join,resolve} from 'node:path';
import {modelMetadata} from './gguf.mjs';
import {listedFormats} from './formats.mjs';
import {candidateOrder,describeModel,eligiblePair,makeCandidates,pickMeasured,round,setup} from './planning.mjs';

const gib=n=>n/2**30;
const ttl=30*60*1000;
const fullPrecision=[0,1,32];
const quote=process.platform==='win32'?s=>"'"+s.replaceAll("'","''")+"'":s=>"'"+s.replaceAll("'","'\\''")+"'";

function run(exe,args,{onLog=()=>{},allowFailure=false,timeout=600000}={}){
 return new Promise((ok,fail)=>{
   const child=spawn(exe,args,{shell:false,windowsHide:true,stdio:['ignore','pipe','pipe'],signal:AbortSignal.timeout(timeout)});
   let out='',err='';
   child.stdout.on('data',chunk=>{out=(out+chunk).slice(-250000);onLog(chunk);});
   child.stderr.on('data',chunk=>{err=(err+chunk).slice(-250000);onLog(chunk);});
   child.once('error',error=>fail(new Error(error.code==='ENOENT'?exe+' was not found. Check the llama.cpp binary path.':
     error.name==='AbortError'?exe+' timed out.':error.message)));
   child.once('close',(code,signal)=>code===0||allowFailure?ok({out,err,code}):
     fail(new Error(exe+' stopped ('+(signal??'exit '+code)+'). '+err.trim().split('\n').slice(-2).join(' ').slice(-650))));
 });
}

export function parseGeneration(result,hw) {
 const entries=JSON.parse(result.out);
 const row=entries.find(x=>x.n_gen===64&&x.n_prompt===0&&x.n_depth===hw.context);
 const samples=row?.samples_ts;
 if(!row||!Array.isArray(samples)||samples.length<3||!samples.every(x=>Number.isFinite(x)&&x>0))
   throw Error('llama-bench did not return three valid generations at the requested context depth.');
 const expected={cuda:/cuda/i,metal:/metal/i,vulkan:/vulkan/i,rocm:/rocm|hip/i,sycl:/sycl/i};
 const backend=String(row.backends??'');
 if(expected[hw.mode]&&!(expected[hw.mode].test(backend)&&row.n_gpu_layers>0&&row.gpu_info))
   throw Error('llama-bench did not confirm the requested GPU backend. Check that the correct build and device are installed.');
 const median=[...samples].sort((a,b)=>a-b)[Math.floor(samples.length/2)];
 return {kind:'measured',value:round(median),low:round(Math.min(...samples)),high:round(Math.max(...samples)),
   hardware:hw.mode==='cpu'?row.cpu_info:row.gpu_info,build:row.build_commit,backend,
   context:row.n_depth,generated:row.n_gen,repetitions:samples.length,params:row.model_n_params,weightBytes:row.model_size};
}

export function parsePerplexity(result){
 const value=Number((result.err+'\n'+result.out).match(/Final estimate:\s*PPL\s*=\s*([0-9.]+)/)?.[1]);
 if(!(value>0&&Number.isFinite(value)))throw Error('llama-perplexity did not return a valid perplexity.');
 return value;
}

export async function inspectSource(root,name) {
 if(typeof name!=='string'||name!==basename(name)||extname(name).toLowerCase()!=='.gguf')throw Error('Select a GGUF in the configured model folder.');
 const local=join(root,name);
 const info=await lstat(local);
 const file=await realpath(local);
 if(!info.isFile()||info.isSymbolicLink()||dirname(file)!==root)throw Error('Select a regular GGUF file in the model folder.');
 const desc=await modelMetadata(file,{includeTensors:true});
 if((desc.data.get('split.count')??1)>1||!fullPrecision.includes(desc.data.get('general.file_type')))
   throw Error('Select a single-file FP16, BF16, or F32 source GGUF.');
 return {file,info:desc.info,model:describeModel(desc.data,name)};
}

export async function loadPredictors(){
 return JSON.parse(await readFile(new URL('./benchmarks/predictors.json',import.meta.url),'utf8'));
}

export function createWorkbench({modelDir,outputDir,quantizer,bench='llama-bench',perplexity='llama-perplexity',
 evaluationText,importanceMatrix,bundle,execute=run,free=freemem}) {
 const plans=new Map(),jobs=new Map();
 let active=false,probe;
 function trim(items){
   const expired=Date.now()-ttl;
   for(const [id,item] of items)if(item.created<expired&&item.status!=='running')items.delete(id);
   if(items.size>=64)items.delete(items.keys().next().value);
 }
 function availableFormats(){
   probe??=execute(quantizer,['--help'],{allowFailure:true,timeout:15000})
     .then(({out,err})=>listedFormats(out+'\n'+err,Boolean(importanceMatrix)))
     .catch(err=>{probe=null;throw err;});
   return probe;
 }
 async function plan(request, location={folder:modelDir,file:request.file}){
   const source=await inspectSource(await realpath(location.folder),location.file);
   const hw=setup({...request,recipe:importanceMatrix?'imatrix':'plain'},source.model);
   const supported=await availableFormats();
   if(!supported.length)throw Error('No known quantizer formats were detected in the installed llama.cpp build.');
   const candidates=makeCandidates(source.model,hw,supported,bundle);
   const ranked=candidateOrder(candidates,hw.priority);
   if(!ranked.length)throw Error('Estimated memory exceeds this budget for all enabled formats. Try a shorter context or a smaller GGUF.');
   const pair=eligiblePair(ranked,hw);
   const id=randomUUID();
   trim(plans);
   const top=ranked[0];
   const needsMeasurement=pair.length>1||top.memory.fits===null||
     (hw.priority==='speed'&&!top.speed)||(hw.priority==='quality'&&!top.quality)||
     (hw.priority==='balanced'&&(!top.speed||!top.quality));
   const result={id,model:source.model,hardware:hw,recommendation:top,needsMeasurement,
      candidates:ranked,trialFormats:pair.map(c=>c.format.name),formatCount:supported.length,eligibleCount:ranked.length,
      qualityTestAvailable:Boolean(evaluationText),evidence:bundle.evidence,
      explanations:{speed:top.speed?'Regression estimate from comparable CUDA benchmarks. Range uses held-out errors.':
          'No comparable speed prediction. Run the local comparison to measure generation.',
        quality:top.quality?'Estimated FP16-to-quantized perplexity ratio for this recipe.':
          'No validated quality estimate for this model and quantization recipe.',
        fit:top.memory.fits===null?'GGUF metadata cannot establish memory fit. Confirm by running a local trial.':
          'Fit uses estimated weights, FP16 context cache, and a runtime reserve.'}};
   plans.set(id,{created:Date.now(),source,location,hw,top,pair,result});
   return result;
 }
 async function start(id,{compare=false}={}){
   trim(plans);
   const row=plans.get(id);
   if(!row)throw Error('Generate a fresh plan before starting.');
   if(active)throw Error('Wait for the current job to finish.');
   if(!compare&&row.top.memory.fits===null)throw Error('Use the local trial to confirm this model fits.');
   active=true;
   try{
     const source=await inspectSource(await realpath(row.location.folder),row.location.file);
     if(source.file!==row.source.file||source.info.size!==row.source.info.size||source.info.mtimeMs!==row.source.info.mtimeMs)
       throw Error('Source GGUF changed. Generate a new plan.');
     const available=free();
     if(available<source.info.size+2**30)throw Error('Free system RAM is low for conversion ('+round(gib(available))+' GiB available).');
     const choices=compare?row.pair:[row.top];
     const need=choices.reduce((sum,x)=>sum+x.memory.weights,0)*1.25+1;
     await mkdir(outputDir,{recursive:true});
     const fs=await statfs(outputDir,{bigint:true});
     if(fs.bavail*fs.bsize<BigInt(Math.ceil(need*2**30)))throw Error('Free space is below the conversion budget.');
     const outDir=await mkdtemp(join(outputDir,'job-'));
     plans.delete(id);trim(jobs);
     const job={id,status:'running',created:Date.now(),phase:'Starting conversion',log:'',trials:[]};
     jobs.set(id,job);
     const onLog=chunk=>{job.log=(job.log+String(chunk)).slice(-6500);};
     const {hw}=row;
     const actualThreads=Math.min(hw.threads,hw.hostThreads);
     const contextQuality=Math.min(hw.context,1024);
     const sampleChunks=4;
     const ppl=(modelPath,ngl)=>execute(perplexity,['-m',modelPath,'-f',evaluationText,'-c',String(contextQuality),
       '--chunks',String(sampleChunks),'-ngl',String(ngl),'-t',String(actualThreads)],{onLog}).then(parsePerplexity);
     void(async()=>{
       try {
         let baseline=null;
         if(compare&&evaluationText){
           job.phase='Measuring reference perplexity';
           try{
             const bytes=await readFile(evaluationText,{signal:AbortSignal.timeout(10000)});
             const corpus=createHash('sha256').update(bytes).digest('hex');
             baseline=await ppl(source.file,0);
             job.qualityProtocol={corpus,context:contextQuality,chunks:sampleChunks};
           }catch(error){job.qualityWarning='Could not measure reference perplexity. '+error.message;}
         }
         for(const c of choices){
           const name=c.format.name;
           const staging=join(outDir,name+'.partial.gguf');
           const output=join(outDir,name+'.gguf');
           let trial={format:name,status:'conversion failed'};
           try {
             job.phase='Converting '+name;
             const args=[...(importanceMatrix?['--imatrix',importanceMatrix]:[]),source.file,staging,name,String(actualThreads)];
             await execute(quantizer,args,{onLog});
             const converted=await modelMetadata(staging);
             if(converted.data.get('general.file_type')!==c.format.type||converted.data.get('general.architecture')!==source.model.arch||
               converted.info.size<=0||converted.info.size>=source.info.size)throw Error('Output GGUF did not match the selected format and architecture.');
             await rename(staging,output);
             trial={format:name,status:'converted',output,sizeGiB:round(gib(converted.info.size),3),
               command:'llama-cli -m '+quote(output)+' -c '+hw.context+' -ngl '+hw.gpuLayers+' -t '+actualThreads+' -fa '+(hw.flash?'on':'off')+' -cnv'};
             if(compare){
               job.phase='Benchmarking '+name+' at '+hw.context+' tokens';
               try{
                 const result=await execute(bench,['-m',output,'-p','0','-n','64','-d',String(hw.context),'-b','512',
                   '-ngl',String(hw.gpuLayers),'-t',String(actualThreads),'-fa',hw.flash?'on':'off','-r','3','-o','json'],{onLog});
                 trial.speed=parseGeneration(result,hw);
                 trial.status='measured';
               }catch(error){trial.benchmarkError=error.message;}
               if(baseline!==null){
                 job.phase='Measuring perplexity for '+name;
                 try{
                   const value=await ppl(output,0);
                   trial.quality={kind:'measured',metric:'perplexity ratio',value:round(100*baseline/value),
                     baseline:round(baseline,4),ppl:round(value,4)};
                 }catch(error){trial.qualityError=error.message;}
               }
             }
           } catch(error) {
             trial.error=error.message;
             await rm(staging,{force:true}).catch(()=>{});
           }
           job.trials.push(trial);
         }
         const winner=compare?pickMeasured(job.trials,hw.priority):job.trials.find(x=>x.output);
         job.recommendation=winner?.format??null;
         job.protocol={context:hw.context,threads:actualThreads,mode:hw.mode,priority:hw.priority};
         job.status=job.trials.some(x=>x.output)?'complete':'failed';
         if(!winner&&job.status==='complete')job.note='Conversion outputs are available. The requested ranking needs more comparable measurements.';
       }catch(error){job.error=error.message;job.status='failed';}
       finally{active=false;}
     })();
     return {id,status:job.status};
   }catch(error){active=false;throw error;}
 }
 return {plan,start,availableFormats,job:id=>jobs.get(id)};
}

export function defaultOutputDir(){return resolve('quantized');}

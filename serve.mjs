import {createServer} from 'node:http';
import {readFile,readdir} from 'node:fs/promises';
import {availableParallelism,freemem} from 'node:os';
import {join,resolve} from 'node:path';
import {schema,system,cleanModelPatch} from './dist/chat.mjs';
import {createWorkbench,defaultOutputDir,loadPredictors} from './quantize.mjs';
import {uploadModel,uploadedModel} from './model-upload.mjs';

const files=new Set(['index.html','style.css','app.mjs','data.mjs','chat.mjs','engine.mjs','observations.mjs',
  'research.mjs','local-data.mjs','workbench.html','workbench.mjs']);
const types={html:'text/html',css:'text/css',mjs:'text/javascript'};
const serverPort=Number(process.env.MQ_PORT??4173);
const lmPort=Number(process.env.LM_PORT??1234);
if (![serverPort,lmPort].every(p=>Number.isInteger(p)&&p>=1&&p<=65535)) throw new Error('Invalid port.');
const host='127.0.0.1:'+serverPort, origin='http://'+host;
const modelDir=resolve(process.env.MQ_MODEL_DIR??'models');
const planner=process.env.MQ_CHAT_MODEL;

function json(res,code,payload) {
  res.writeHead(code,{'Content-Type':'application/json; charset=utf-8','Cache-Control':'no-store'});
  res.end(JSON.stringify(payload));
}
async function readJson(req) {
  if(!req.headers['content-type']?.startsWith('application/json')) throw new Error('Send a JSON request.');
  const parts=[];
  let size=0;
  for await(const chunk of req) {
    size+=chunk.length;
    if(size>8192) throw new Error('Request exceeds the size limit.');
    parts.push(chunk);
  }
  const body=JSON.parse(Buffer.concat(parts).toString('utf8'));
  if (!body||typeof body!=='object'||Array.isArray(body)) throw new Error('Invalid request.');
  return body;
}
async function ask(schemaName,responseSchema,instruction,message) {
  if(!planner) throw new Error('Set MQ_CHAT_MODEL to an installed LM Studio chat model key and restart the advisor.');
  let response;
  try {
    response=await fetch('http://127.0.0.1:'+lmPort+'/v1/chat/completions',{
      method:'POST',redirect:'error',signal:AbortSignal.timeout(90000),
      headers:{'Content-Type':'application/json',...(process.env.LM_API_TOKEN?{Authorization:'Bearer '+process.env.LM_API_TOKEN}:{})},
      body:JSON.stringify({model:planner,messages:[{role:'system',content:instruction},{role:'user',content:message}],
        temperature:0,max_tokens:280,response_format:{type:'json_schema',json_schema:{name:schemaName,schema:responseSchema,strict:true}}})
    });
  } catch {throw new Error('Could not reach the LM Studio local server. Start it and verify the configured port.');}
  if(!response.ok) throw new Error('LM Studio returned HTTP '+response.status+'. Check model availability and API token.');
  const body=await response.json();
  try {return JSON.parse(body.choices[0].message.content);}
  catch {throw new Error('LM Studio did not return structured JSON. Try another compatible planning model.');}
}

const evalText=process.env.MQ_EVAL_TEXT;
const outputDir=resolve(process.env.MQ_OUTPUT_DIR??defaultOutputDir());
const uploadsDir=join(outputDir,'imported-models');
const workbench=createWorkbench({modelDir,outputDir,
  quantizer:process.env.MQ_QUANTIZER??'llama-quantize',
  bench:process.env.MQ_BENCH,perplexity:process.env.MQ_PERPLEXITY,
  evaluationText:evalText,importanceMatrix:process.env.MQ_IMATRIX,bundle:await loadPredictors()});
const nullable=type=>({type:[type,'null']});
const setupFields={device:nullable('string'),mode:{enum:['cpu','cuda','metal','vulkan','rocm','sycl',null]},
  capacity:nullable('number'),context:nullable('integer'),bandwidth:nullable('number'),
  priority:{enum:['speed','balanced','quality',null]},threads:nullable('integer'),
  use:nullable('string'),question:nullable('string')};
const workbenchSchema={type:'object',properties:setupFields,required:Object.keys(setupFields),additionalProperties:false};

async function api(req,res,path) {
  if (req.method==='POST'&&req.headers.origin!==origin) return json(res,403,{error:'Use the local advisor in your browser.'});
  if(req.method==='GET'&&path==='/__models') {
    const list=await readdir(modelDir,{withFileTypes:true}).catch(error=>{if(error.code==='ENOENT') return [];throw error;});
    return json(res,200,{folder:modelDir,files:list.filter(x=>x.isFile()&&/\.gguf$/i.test(x.name)).map(x=>x.name).sort(),
      planner:!!planner,qualityTest:!!evalText,hostThreads:availableParallelism(),availableGiB:Math.floor(freemem()/2**30*10)/10});
  }
  if (req.method==='POST'&&path==='/__upload_model') return json(res,201,await uploadModel(req,uploadsDir));
  if (req.method==='POST'&&path==='/__plan') {
    const body=await readJson(req);
    const uploaded=body.uploadId===undefined?undefined:uploadedModel(uploadsDir,body.uploadId);
    return json(res,200,await workbench.plan(body,uploaded));
  }
  if (req.method==='POST'&&path==='/__quantize') {
    const {id,compare}=await readJson(req);
    return json(res,202,await workbench.start(id,{compare:compare===true}));
  }
  if (req.method==='POST'&&path==='/__workbench_setup') {
    const {message}=await readJson(req);
    if(typeof message!=='string'||!message.trim()||message.length>1000) throw Error('Enter a message under 1,000 characters.');
    return json(res,200,await ask('workbench_setup',workbenchSchema,
      'Extract only explicitly provided hardware and goals for local model deployment. Use null for unknown fields. Capacity is usable memory in GiB, not installed memory. Bandwidth is in decimal GB/s. Use only the listed backend and priority enums. Ask one short follow-up about the most important missing or ambiguous detail. Do not infer specs from hardware names or give performance numbers.',message));
  }
  if (req.method==='GET'&&path.startsWith('/__jobs/')) {
    const job=workbench.job(path.slice('/__jobs/'.length));
    return job?json(res,200,job):json(res,404,{error:'The job is unavailable.'});
  }
  if (req.method==='POST'&&path==='/__extract') {
    const {message}=await readJson(req);
    if(typeof message!=='string'||message.length>1000) throw new Error('Enter a message under 1,000 characters.');
    return json(res,200,cleanModelPatch(await ask('hardware_setup',schema,system,message)));
  }
  return json(res,404,{error:'Unknown endpoint.'});
}

createServer({requestTimeout:30*60*1000},async(req,res)=>{
  if(req.headers.host!==host) {res.writeHead(403).end();return;}
  try {
    const path=new URL(req.url,origin).pathname;
    if(path.startsWith('/__')) {await api(req,res,path);return;}
    const name=path==='/'||path==='/quantize'?'workbench.html':path==='/advisor'?'index.html':path.slice(1);
    if(req.method!=='GET'||!files.has(name)) {res.writeHead(404).end();return;}
    let data=await readFile(new URL('./dist/'+name,import.meta.url),'utf8');
    if(name==='index.html') {
      if(planner) data=data.replace('<head>','<head><meta name="mq-lmstudio" content="on">');
      data=data.replace('<a href="#method">Method &amp; data</a>','<a href="/quantize">Quantize a model</a>');
      data=data.replace('<a href="#method">Method & data</a>','<a href="/quantize">Quantize a model</a>');
    }
    res.writeHead(200,{'Content-Type':types[name.split('.').at(-1)]+'; charset=utf-8','Cache-Control':'no-store'}).end(data);
  } catch(error) {
    if(!res.headersSent) json(res,400,{error:error.message});
  }
}).listen(serverPort,'127.0.0.1',()=>console.log('Model Quantizer is running at '+origin+' (open this address to convert a model)'));

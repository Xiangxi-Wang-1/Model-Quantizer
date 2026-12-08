const el=id=>document.getElementById(id);
const status=el('inventory'),form=el('plan-form'),planButton=el('plan-button');
const preview=el('plan-preview'),start=el('start-job'),compare=el('compare-job'),
 details=el('job-details'),command=el('result-command'),tbody=el('candidates'),table=el('candidate-table');
let selected=null,active=false,canChat=false,measuredReport=null;
const sourceFile=el('source-file'),sourceStatus=el('source-status');
const picker=el('model-file');
let pickedFile=null;

async function api(path,data){
 const response=await fetch(path,data===undefined?undefined:{method:'POST',
   headers:{'Content-Type':'application/json'},body:JSON.stringify(data)});
 const json=await response.json();
 if(!response.ok)throw Error(json.error??('Request failed: '+response.status));
 return json;
}
function resetPlan(){
 selected=null; measuredReport=null; start.hidden=true; compare.hidden=true; preview.textContent='';
 details.textContent=''; command.hidden=true; table.hidden=true; tbody.replaceChildren();el('save-measurements').hidden=true;
}
function lock(value){
 active=value;
 for(const input of form.elements)input.disabled=value;
 start.disabled=value;compare.disabled=value;
 planButton.disabled=value||!sourceFile.value;
 el('parse-setup').disabled=value||!canChat;
}
const fitText=c=>c.memory.estimated===null?'Fit unknown':c.memory.estimated.toFixed(2)+' GiB';
const metric=(v,unit)=>v?((v.kind==='measured'?'Measured ':'Estimated ')+v.value+unit+
 (v.low!==undefined?' ('+v.low+'–'+v.high+unit+')':'')):'Unknown';
function show(plan){
 const c=plan.recommendation;
 preview.textContent=[(plan.needsMeasurement?'Provisional candidate':'Recommended')+': '+c.format.name,
   plan.model.name+' · '+plan.model.arch+' · '+plan.model.params.toPrecision(4)+'B weights',
   fitText(c)+' · '+plan.hardware.context+' tokens · '+plan.hardware.mode.toUpperCase()+' · '+plan.hardware.recipe,
   plan.eligibleCount+' eligible of '+plan.formatCount+' detected conversion formats.',
   plan.explanations.speed,plan.explanations.quality,plan.explanations.fit].join('\n');
 for(const item of plan.candidates){
   const tr=document.createElement('tr');
   for(const text of [item.format.name,fitText(item),metric(item.speed,' tok/s'),metric(item.quality,'%')]){
      const td=document.createElement('td');td.textContent=text;tr.append(td);
   }
   tbody.append(tr);
 }
 table.hidden=false;
 start.textContent=plan.needsMeasurement?'Convert provisional candidate':'Convert recommended format';
 start.hidden=c.memory.fits!==true;
 compare.hidden=false;
 compare.textContent=plan.trialFormats.length>1?'Convert and compare two formats':'Convert and measure locally';
}
form.addEventListener('input',resetPlan);
el('choose-file').addEventListener('click',()=>{
 picker.value='';
 picker.click();
});
picker.addEventListener('change',()=>{
 const [file]=picker.files;
 if(!file)return;
 if(!/\.gguf$/i.test(file.name)){
   preview.textContent='Select a file with the .gguf extension.';
   return;
 }
 resetPlan();
 sourceFile.querySelector('[data-picked]')?.remove();
 const option=new Option(file.name,'picked');
 option.dataset.picked='';
 pickedFile={file,id:null};
 sourceFile.add(option);
 sourceFile.value='picked';
 sourceStatus.textContent=file.name;
 lock(false);
});

function localUpload(file,onProgress){
 return new Promise((resolve,reject)=>{
   const xhr=new XMLHttpRequest();
   xhr.open('POST','/__upload_model');
   xhr.responseType='json';
   xhr.setRequestHeader('Content-Type','application/octet-stream');
   xhr.upload.onprogress=event=>{
     if(event.lengthComputable)onProgress(Math.round(100*event.loaded/event.total));
   };
   xhr.onload=()=>{
     if(xhr.status===201&&xhr.response?.id){resolve(xhr.response.id);return;}
     reject(Error(xhr.response?.error??'Could not import this GGUF (HTTP '+xhr.status+').'));
   };
   xhr.onerror=()=>reject(Error('The local import was interrupted. Try again.'));
   xhr.send(file);
 });
}

el('parse-setup').addEventListener('click',async()=>{
 const message=el('description').value.trim();if(!message||active)return;
 resetPlan();lock(true);
 try{
   const result=await api('/__workbench_setup',{message});
   for(const key of ['device','mode','capacity','context','bandwidth','priority','threads','use']){
     if(result[key]!==null&&result[key]!==undefined)el(key).value=result[key];
   }
   el('chat-result').textContent=result.question||'Review the extracted settings and generate a plan.';
 }catch(error){el('chat-result').textContent=error.message;}
 finally{lock(false);}
});
form.addEventListener('submit',async e=>{
 e.preventDefault();resetPlan();lock(true);
 preview.textContent='Reading model metadata and scoring fitting formats.';
 try{
   const file=sourceFile.value;
   const picked=file==='picked'?pickedFile:null;
   if(picked&&!picked.id){
     preview.textContent='Importing '+picked.file.name+' on this computer.';
     picked.id=await localUpload(picked.file,percent=>{
       preview.textContent='Importing '+picked.file.name+' on this computer ('+percent+'%).';
     });
     preview.textContent='Reading model metadata and scoring fitting formats.';
   }
   const model=picked?{uploadId:picked.id}:{file};
   selected=await api('/__plan',{...model,device:el('device').value,mode:el('mode').value,
     capacity:Number(el('capacity').value),context:Number(el('context').value),bandwidth:Number(el('bandwidth').value)||null,
     priority:el('priority').value,threads:Number(el('threads').value),use:el('use').value,flash:el('flash').checked});
   show(selected);
 }catch(error){preview.textContent=error.message;}
 finally{lock(false);}
});
async function runJob(runComparison){
 if(!selected||active)return;
 lock(true);details.textContent='Starting local job.';
 try{
   const {id}=await api('/__quantize',{id:selected.id,compare:runComparison});
   start.hidden=true;compare.hidden=true;
   const poll=async()=>{
     try{
       const job=await api('/__jobs/'+encodeURIComponent(id));
       if(job.status==='running'){details.textContent=job.phase;setTimeout(poll,1500);return;}
       const winner=job.trials.find(t=>t.format===job.recommendation);
       const lines=job.trials.map(t=>[t.format+': '+t.status,t.output,t.speed&&metric(t.speed,' tok/s'),
          t.quality&&metric(t.quality,'% perplexity ratio'),t.error,t.benchmarkError,t.qualityError].filter(Boolean).join(' · '));
       details.textContent=[winner?(runComparison?'Selected from local trials: ':'Converted: ')+winner.format:'',
         ...lines,job.note,job.error,job.qualityWarning].filter(Boolean).join('\n');
       if(winner?.command){command.textContent=winner.command;command.hidden=false;}
       else if(job.trials.some(t=>t.command)){
         command.textContent=job.trials.flatMap(t=>t.command?[t.command]:[]).join('\n');
         command.hidden=false;
       }
       if(job.trials.some(t=>t.speed||t.quality)){
         measuredReport={schema:'mq-local-trials-v1',model:selected.model,hardware:selected.hardware,
           protocol:job.protocol,qualityProtocol:job.qualityProtocol,
           trials:job.trials.map(({format,sizeGiB,speed,quality})=>({format,sizeGiB,speed,quality}))};
         el('save-measurements').hidden=false;
       }
     }catch(error){details.textContent=error.message;}
     lock(false);
   };
   await poll();
 }catch(error){details.textContent=error.message;lock(false);}
}
start.addEventListener('click',()=>void runJob(false));
compare.addEventListener('click',()=>void runJob(true));
el('save-measurements').addEventListener('click',()=>{
 if(!measuredReport)return;
 const url=URL.createObjectURL(new Blob([JSON.stringify(measuredReport,null,2)],{type:'application/json'}));
 const a=document.createElement('a');
 a.href=url;a.download='quantizer-measurements.json';a.click();
 setTimeout(()=>URL.revokeObjectURL(url),3000);
});

try {
 const info=await api('/__models');
 for(const name of info.files)sourceFile.add(new Option(name,name));
 status.textContent=info.availableGiB+' GiB currently free on this computer.';
 canChat=info.planner;
 el('chat-help').textContent=canChat?'Describe a setup or enter the fields below.':
   'The form works directly. Configure MQ_CHAT_MODEL to enable the chat input.';
 el('quality-help').textContent=info.qualityTest?
   'Local comparisons can measure perplexity on the configured evaluation text.':
   'Set MQ_EVAL_TEXT to enable paired perplexity checks. Throughput checks work independently.';
 if(info.availableGiB>=1)el('capacity').value=info.availableGiB;
 el('threads').value=Math.min(4,info.hostThreads);
 lock(false);
}catch(error){status.textContent=error.message;lock(false);}

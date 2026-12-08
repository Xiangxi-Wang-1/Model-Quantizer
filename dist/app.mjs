import {hardware,models,sources} from './data.mjs';
import {recommend,modelFile,launchCommand} from './engine.mjs';
import {makeLocalExtractor,parseWithModel,updateProfile,nextQuestion,toProfile} from './chat.mjs';

import {bundledContributions,mergeReports} from './observations.mjs';
import {retrieveNotes} from './research.mjs';
let observations=bundledContributions;
const localAi=Boolean(document.querySelector('meta[name="mq-lmstudio"]'));
const el=id=>document.getElementById(id);
const box=el('messages'), results=el('results'), input=el('message'), form=el('composer');
const initialMessages=box.firstElementChild.cloneNode(true);
const initialResults=results.firstElementChild.cloneNode(true);
const examples=[...document.querySelectorAll('[data-example]')];
let state={}, session=null, busy=false;
const fmt=(n,d=1)=>n.toLocaleString('en-US',{minimumFractionDigits:d,maximumFractionDigits:d});

function node(tag,text,cls) {
  const item=document.createElement(tag);
  if(text!==undefined) item.textContent=text;
  if(cls) item.className=cls;
  return item;
}
function link(label,href) {
  const a=node('a',label);
  a.href=href;
  a.target='_blank';
  a.rel='noopener noreferrer';
  return a;
}
function say(text,user=false) {
  box.append(node('p',text,user?'message user':'message'));
  box.scrollTop=box.scrollHeight;
}
function fact(value,caption) {
  const div=node('div');
  div.append(node('strong',value),node('span',caption));
  return div;
}

function card(c,p,index){
  const article=node('article',undefined,index===0?'pick first':'pick');
  article.append(node('p',index===0?'Top pick':'Alternative','tag'),node('h3',c.m.name+' · '+c.q));
  const facts=node('div',undefined,'facts');
  facts.append(fact(fmt(c.footprint.total)+' GiB','Memory estimate'),
    fact(c.tps===null?'—':fmt(c.tps)+' tok/s',c.evidence),
    fact(fmt(c.quality,2)+'%','FP16 perplexity ratio · measured'));
  article.append(facts);
  const used=node('div',undefined,'meter');
  used.setAttribute('aria-hidden','true');
  for(const quantity of [c.footprint.weights,c.footprint.kv,c.footprint.overhead]){
    const part=node('span');
    part.style.width=quantity/p.capacity*100+'%';
    used.append(part);
  }
  article.append(used,node('p',fmt(c.footprint.weights)+' GiB weights + '+fmt(c.footprint.kv,2)+' GiB KV cache + '+
    fmt(c.footprint.overhead)+' GiB reserve','meta'));
  if(c.protocol) article.append(node('p',c.protocol,'meta'));
  if(c.taskQuality) {
    const scores=q=>Object.entries(q).map(([k,v])=>(k==='longContext'?'context':k)+' '+v.passed+'/'+v.total).join(', ');
    article.append(node('p','LM Studio task checks · '+scores(c.taskQuality),'meta'));
    if(c.taskBaseline) article.append(node('p','F16 baseline · '+scores(c.taskBaseline),'meta'));
  }
  const links=node('div',undefined,'links');
  links.append(link('GGUF downloads',modelFile(c.m,c.q)),link('Perplexity source',c.m.repo));
  if(c.speedSource) links.append(link('Speed source',c.speedSource));
  article.append(links);
  if(index===0) {
    const test=node('a','Test this setup in LM Studio'); test.href='#benchmark'; links.append(test);
    const details=node('details',undefined,'command');
    details.append(node('summary','llama.cpp launch command'),node('pre',launchCommand(c.m,c.q,p.context,p.device)));
    article.append(details);
  }
  return article;
}

function display(p) {
  const {ranked,candidates}=recommend(p,observations);
  el('profile').textContent=[hardware[p.device].label,fmt(p.capacity,Number.isInteger(p.capacity)?0:1)+' GiB',
    fmt(p.context,0)+' context',p.priority+' priority'].join(' · ');
  results.replaceChildren();
  if(!ranked.length) {
    const minimum=Math.min(...candidates.map(c=>c.footprint.total));
    const msg='The lightest catalog option needs about '+fmt(minimum)+' GiB at this context.';
    const empty=node('div',undefined,'empty');
    empty.append(node('h3','No estimated fit'),node('p',msg+' Try a smaller model or shorter context.'));
    results.append(empty);
    say(msg+' You can try a smaller model or shorter context in this chat.');
    return;
  }
  const top=ranked[0];
  const nudge=top.quality<90?' This option has a large measured perplexity penalty.':'';
  const why=p.priority==='quality'?'preserves the most FP16 perplexity at the largest fitting model size':
    p.priority==='speed'?'prioritizes generation speed where estimates exist, then footprint':
    'balances model size, quantization loss, and generation speed';
  say(top.m.name+' '+top.q+' is my top pick for this setup. It '+why+'.'+nudge);
  if(p.use==='coding') results.append(node('p','Coding request · The catalog contains general Instruct models. The perplexity proxy does not measure coding accuracy.','prompt-note'));
  if(!ranked.some(c=>c.tps!==null)) results.append(node('p','Generation speed is unavailable for this hardware or context.','prompt-note'));
  for(const [i,c] of ranked.slice(0,3).entries()) results.append(card(c,p,i));
  for(const note of retrieveNotes(p)) {
    const line=node('p',note.text+' ','research-note meta'); line.append(link(note.label,note.url)); results.append(line);
  }
}

function setBusy(value) {
  busy=value;
  for(const button of [el('send'),el('reset'),el('enable'),...examples]) button.disabled=value;
  form.setAttribute('aria-busy',String(value));
}

async function handle(raw,asExample=false) {
  const message=raw.trim();
  if(!message||busy) return;
  if(asExample) resetConversation();
  input.value='';
  say(message,true);
  setBusy(true);
  try {
    let extracted={};
    const mode=el('mode');
    if(session) {
      try {
        extracted=session.local ? await extractLocally(message) : await parseWithModel(session,message);
        mode.textContent=session.local?'LM Studio AI + hardware parser':'On-device AI + hardware parser';
      } catch {
        mode.textContent='Hardware parser active · AI unavailable for this turn';
      }
    }
    const {next,unsupported}=updateProfile(state,message,extracted);
    state=next;
    const question=nextQuestion(state,unsupported);
    if(question) {
      el('profile').textContent='Awaiting setup details';
      results.replaceChildren(initialResults.cloneNode(true));
      say(question);
    } else display(toProfile(state));
  } finally {
    setBusy(false);
    input.focus();
  }
}
function resetConversation() {
  state={};
  box.replaceChildren(initialMessages.cloneNode(true));
  results.replaceChildren(initialResults.cloneNode(true));
  el('profile').textContent='No setup entered';
}
form.addEventListener('submit',e=>{e.preventDefault();void handle(input.value);});
for(const button of examples) button.addEventListener('click',()=>void handle(button.dataset.example,true));
el('reset').addEventListener('click',resetConversation);
el('enable').addEventListener('click',async()=>{
  const status=el('ai-status');
  if(session) {
    session.destroy();
    session=null;
    el('enable').textContent=localAi?'Enable LM Studio AI':'Enable browser AI';
    el('mode').textContent='Hardware parser active';
    status.textContent='Messages stay on this device.';
    return;
  }
  setBusy(true);
  status.textContent='Preparing the on-device model…';
  try {
    session=localAi?{local:true,destroy(){}}:await makeLocalExtractor();
    el('enable').textContent=localAi?'Disable LM Studio AI':'Disable browser AI';
    el('mode').textContent=localAi?'LM Studio AI + hardware parser':'On-device AI + hardware parser';
    status.textContent='On-device AI is ready.';
  } catch {
    status.textContent='Browser AI is unavailable here. The hardware parser is ready.';
  } finally {
    setBusy(false);
  }
});

const links=el('sources');
links.append(link('GB10 throughput data',sources.gb10),link('RTX 3060 and CPU observations',sources.ollama),
  ...models.map(m=>link(m.id+' perplexity',m.repo)));


async function extractLocally(message) {
  const response=await fetch('/__extract',{method:'POST',headers:{'Content-Type':'application/json'},
    body:JSON.stringify({message}),signal:AbortSignal.timeout(48000)});
  if(!response.ok) throw new Error('Local extraction unavailable');
  return response.json();
}
if(localAi) el('enable').textContent='Enable LM Studio AI';
el('import-report').addEventListener('change',async e=>{
  const file=e.target.files[0];
  if(!file) return;
  try {
    if(file.size>64000) throw new Error('Use a benchmark JSON under 64 KB.');
    const report=JSON.parse(await file.text());
    observations=mergeReports(observations,Array.isArray(report)?report:[report]);
    el('import-status').textContent=observations.length+' benchmark record(s) available for matching hardware and context.';
    if(!busy&&!nextQuestion(state)) display(toProfile(state));
  } catch (error) {
    el('import-status').textContent=error instanceof SyntaxError?'Choose a valid benchmark JSON file.':error.message;
  } finally { e.target.value=''; }
});

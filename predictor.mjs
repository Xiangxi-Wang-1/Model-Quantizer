import {formats} from './formats.mjs';

const mean=a=>a.reduce((s,n)=>s+n,0)/a.length;
const log=x=>Math.log(Math.max(x,1e-12));
const switches=['Q4_K_M','Q5_K_M','Q6_K','Q8_0','Q4_0','Q3_K_M','Q2_K'];
const ftype=q=>formats[q]?.bpw;
const percentile=(seq,p)=>[...seq].sort((a,b)=>a-b)[Math.max(0,Math.ceil(seq.length*p)-1)];
function speedFeatures(r){
 return [log(r.bandwidth),log(r.params),log(r.weightGiB),Math.log1p(r.depth/512),
   Number(r.moe),log(r.threads),Number(r.flash),ftype(r.quant),...switches.map(q=>Number(q===r.quant))];
}
function qualityFeatures(r){
 return [log(r.params),ftype(r.quant),Math.max(0,5-ftype(r.quant))**2,
   Number(r.recipe==='imatrix'),Number(r.recipe==='imatrix')*ftype(r.quant),
   ...switches.map(q=>Number(q===r.quant)),Number(r.quant.startsWith('IQ'))];
}
function solve(system,rhs){
 const a=system.map((r,i)=>[...r,rhs[i]]);
 for(let i=0;i<a.length;i++){
   const divisor=a[i][i];
   for(let j=i;j<=a.length;j++)a[i][j]/=divisor;
   for(let k=0;k<a.length;k++){
     if(k===i)continue;
     const f=a[k][i];
     for(let j=i;j<=a.length;j++)a[k][j]-=f*a[i][j];
   }
 }
 return a.map(r=>r.at(-1));
}
function ridge(rows,features,target,lambda){
 const data=rows.map(features);
 const center=data[0].map((_,j)=>mean(data.map(r=>r[j])));
 const scale=center.map((m,j)=>Math.sqrt(mean(data.map(r=>(r[j]-m)**2)))||1);
 const normalized=data.map(row=>[1,...row.map((v,j)=>(v-center[j])/scale[j])]);
 const n=normalized[0].length;
 const lhs=Array.from({length:n},(_,i)=>Array.from({length:n},(_,j)=>i===j&&i>0?lambda:0));
 const rhs=Array(n).fill(0);
 for(let k=0;k<normalized.length;k++){
   const row=normalized[k], y=target(rows[k]);
   for(let i=0;i<n;i++){
     rhs[i]+=row[i]*y;
     for(let j=0;j<n;j++)lhs[i][j]+=row[i]*row[j];
   }
 }
 return {center,scale,weights:solve(lhs,rhs)};
}
function score(model,features){
 return model.weights[0]+features.reduce((s,x,i)=>s+(x-model.center[i])/model.scale[i]*model.weights[i+1],0);
}
export function trainSpeed(rows){
 const modes=Object.groupBy(rows,r=>r.mode);
 return Object.fromEntries(Object.entries(modes).filter(([,r])=>r.length>=12&&new Set(r.map(x=>x.device)).size>=2)
   .map(([mode,r])=>[mode,{fit:ridge(r,speedFeatures,x=>log(x.tokensPerSec),8),support:{
     bandwidth:[Math.min(...r.map(x=>x.bandwidth)),Math.max(...r.map(x=>x.bandwidth))],
     params:[Math.min(...r.map(x=>x.params)),Math.max(...r.map(x=>x.params))],
     depth:Math.max(...r.map(x=>x.depth)),quants:[...new Set(r.map(x=>x.quant))],
     modes:[...new Set(r.map(x=>Boolean(x.moe)))]}}]));
}
export function trainQuality(rows){
 const support=Object.fromEntries(Object.entries(Object.groupBy(rows,r=>r.recipe)).map(([recipe,r])=>[recipe,{
   params:[Math.min(...r.map(x=>x.params)),Math.max(...r.map(x=>x.params))],
   families:[...new Set(r.map(x=>x.family))],
   quantModels:Object.fromEntries(Object.entries(Object.groupBy(r,x=>x.quant))
     .map(([q,o])=>[q,new Set(o.map(x=>x.model)).size]))
 }]));
 return {fit:ridge(rows,qualityFeatures,r=>Math.log1p(Math.max(0,log(r.ppl/r.baseline))*100),10),support};
}
function supportedRange(x,[a,b]){return x>=a*0.8&&x<=b*1.25;}
export function predictSpeed(models,r,{strict=true}={}){
 const m=models?.[r.mode];
 if(!m||!(r.bandwidth>0)||!m.support.quants.includes(r.quant)||!m.support.modes.includes(Boolean(r.moe)))return null;
 if(strict&&(!supportedRange(r.bandwidth,m.support.bandwidth)||!supportedRange(r.params,m.support.params)||r.depth>m.support.depth))return null;
 const result=Math.exp(score(m.fit,speedFeatures(r)));
 return Number.isFinite(result)?result:null;
}
export function predictQuality(model,r,{strict=true}={}){
 const s=model?.support[r.recipe];
 if(!s||!formats[r.quant]||!(r.params>0)||(s.quantModels[r.quant]??0)<2)return null;
 if(strict&&(!supportedRange(r.params,s.params)||(!s.families.includes(r.family)&&s.families.length<2)))return null;
 const loss=Math.max(0,Math.expm1(score(model.fit,qualityFeatures(r))))/100;
 return Number.isFinite(loss)?100*Math.exp(-loss):null;
}

export function groupedValidation(rows,group,train,predict,actual){
 const groups=Object.groupBy(rows,r=>r[group]);
 const out=[];
 for(const [key,test] of Object.entries(groups)){
   const training=rows.filter(r=>String(r[group])!==key);
   if(!training.length)continue;
   const model=train(training);
   for(const row of test){
     const estimated=predict(model,row);
     if(estimated!==null)out.push({row,estimated,actual:actual(row)});
   }
 }
 return out;
}
export function speedMetrics(rows,total){
 return rows.length?{estimated:rows.length,total,
   mape:mean(rows.map(r=>Math.abs(r.estimated/r.actual-1)))*100,
   factor90:Math.exp(percentile(rows.map(r=>Math.abs(log(r.estimated/r.actual))),0.9))}:
   {estimated:0,total,mape:null,factor90:null};
}
export function qualityMetrics(rows,total){
 return rows.length?{estimated:rows.length,total,mae:mean(rows.map(r=>Math.abs(r.estimated-r.actual))),
   error90:percentile(rows.map(r=>Math.abs(r.estimated-r.actual)),0.9)}:{estimated:0,total,mae:null,error90:null};
}
export function speedChoiceTest(out){
 const key=x=>JSON.stringify([x.device,x.model,x.depth]);
 const test=Object.values(Object.groupBy(out,x=>key(x.row))).map(rows=>{
   const q4=rows.find(x=>x.row.quant==='Q4_K_M');
   if(!q4||new Set(rows.map(x=>x.row.quant)).size<2)return null;
   const choice=[...rows].sort((a,b)=>b.estimated-a.estimated)[0];
   const best=Math.max(...rows.map(x=>x.actual));
   return {diff:choice.actual/q4.actual-1,regret:1-choice.actual/best};
 }).filter(Boolean);
 if(!test.length)return {groups:0};
 return {groups:test.length,better:test.filter(x=>x.diff>0.02).length,similar:test.filter(x=>Math.abs(x.diff)<=0.02).length,
  worse:test.filter(x=>x.diff< -0.02).length,meanGainPct:mean(test.map(x=>x.diff))*100,meanRegretPct:mean(test.map(x=>x.regret))*100};
}

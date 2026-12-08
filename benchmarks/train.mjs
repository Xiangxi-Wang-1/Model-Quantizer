import {readFileSync,writeFileSync,existsSync} from 'node:fs';
import {trainSpeed,trainQuality,predictSpeed,predictQuality,groupedValidation,speedMetrics,qualityMetrics,speedChoiceTest} from '../predictor.mjs';
const file=name=>new URL(name,import.meta.url);
const read=name=>JSON.parse(readFileSync(file(name),'utf8').replace(/^\uFEFF/,''));
const speed=read('speed.json');
const quality=[...read('quality.json'),...(existsSync(file('local-quality.json'))?read('local-quality.json'):[])];
for(const [name,rows,keys] of [['speed',speed,['tokensPerSec','bandwidth','params','weightGiB']],['quality',quality,['ppl','baseline','params']]]){
 if(!rows.every(r=>keys.every(k=>Number.isFinite(r[k])&&r[k]>0)))throw Error('Invalid '+name+' benchmark data');
}
const hardware=groupedValidation(speed,'device',trainSpeed,predictSpeed,r=>r.tokensPerSec);
const model=groupedValidation(speed,'family',trainSpeed,predictSpeed,r=>r.tokensPerSec);
const perplexity=groupedValidation(quality,'family',trainQuality,predictQuality,r=>100*Math.min(1,r.baseline/r.ppl));
const evidence={speedRows:speed.length,devices:new Set(speed.map(x=>x.device)).size,
 speedModels:new Set(speed.map(x=>x.model)).size,qualityRows:quality.length,qualityModels:new Set(quality.map(x=>x.model)).size,
 qualityFamilies:new Set(quality.map(x=>x.family)).size};
const metrics={heldOutDevice:speedMetrics(hardware,speed.length),heldOutFamily:speedMetrics(model,speed.length),
 heldOutQualityFamily:qualityMetrics(perplexity,quality.length),deviceChoice:speedChoiceTest(hardware),
 familyChoice:speedChoiceTest(model),
 qualityByRecipe:Object.fromEntries([...new Set(quality.map(r=>r.recipe))].map(recipe=>[
  recipe,qualityMetrics(perplexity.filter(x=>x.row.recipe===recipe),quality.filter(x=>x.recipe===recipe).length)]))};
const bundle={schema:1,evidence,speed:trainSpeed(speed),quality:trainQuality(quality),metrics};
writeFileSync(file('predictors.json'),JSON.stringify(bundle,null,2)+'\n');
console.log(JSON.stringify({evidence,metrics},null,2));

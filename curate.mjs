import {readFile,writeFile} from 'node:fs/promises';
import {bundledContributions,mergeReports} from './dist/observations.mjs';

const inputs=process.argv.slice(2);
if (!inputs.length) throw new Error('Pass one or more reviewed benchmark JSON files.');
const reports=[];
for(const path of inputs) {
  const raw=JSON.parse(await readFile(path,'utf8'));
  reports.push(...(Array.isArray(raw)?raw:[raw]));
}
const next=mergeReports(bundledContributions,reports);
const target=new URL('./dist/local-data.mjs',import.meta.url);
await writeFile(target,'export const bundledContributions = '+JSON.stringify(next,null,2)+';\n');
console.log('Catalog now contains '+next.length+' reviewed LM Studio observations.');

import {readFile,writeFile} from 'node:fs/promises';
const dist=new URL('./dist/',import.meta.url);
const input=async name=>readFile(new URL(name,dist),'utf8');
const order=['data','local-data','observations','chat','engine','research','app'];
const pieces=[];
for(const name of order) {
  const exports=[];
  const code=(await input(name+'.mjs')).trimStart()
    .replace(/^import +\{([^}]+)\} from '\.\/([\w-]+)\.mjs';\s*$/gm,(_,names,dep)=>'const {'+names+'} = modules['+JSON.stringify(dep)+'];')
    .replace(/^export +\{([^}]+)\} from '\.\/([\w-]+)\.mjs';\s*$/gm,(_,names,dep)=>{
      exports.push(...names.split(',').map(s=>s.trim()));
      return 'const {'+names+'} = modules['+JSON.stringify(dep)+'];';
    })
    .replace(/^export ((?:async )?function|const|let) (\w+)/gm,(_,kind,key)=>{
      exports.push(key);
      return kind+' '+key;
    });
  if (/^(?:import|export)\b/m.test(code)) throw new Error('Unsupported module statement in '+name);
  pieces.push('modules['+JSON.stringify(name)+'] = (()=>{\n'+code+'\nreturn {'+exports.join(',')+'};\n})();');
}
const js='const modules = {};\n'+pieces.join('\n');
const style=await input('style.css');
const html=(await input('index.html'))
  .replace('<link rel="stylesheet" href="./style.css">',()=>'<style>'+style+'</style>')
  .replace('<script type="module" src="./app.mjs"></script>',()=>'<script type="module">'+js.replaceAll('</script','<\\/script')+'</script>');
await writeFile(process.argv[2]??'Model-Quantizer.html',html);

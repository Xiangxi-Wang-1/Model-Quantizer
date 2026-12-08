import {createWriteStream} from 'node:fs';
import {mkdir,mkdtemp,realpath,rm,rmdir,statfs} from 'node:fs/promises';
import {basename,join} from 'node:path';
import {pipeline} from 'node:stream/promises';
import {inspectSource} from './quantize.mjs';

const prefix='model-';
const storedName='source.gguf';

export function uploadedModel(root,id) {
  if(typeof id!=='string'||!/^model-[a-zA-Z0-9]{6}$/.test(id))throw Error('Choose a GGUF from your folder again.');
  return {folder:join(root,id),file:storedName};
}

export async function uploadModel(req,root) {
  const bytes=Number(req.headers['content-length']);
  if(req.headers['content-type']!=='application/octet-stream'||!Number.isSafeInteger(bytes)||bytes<24)
    throw Error('Select a GGUF file with a known size.');
  await mkdir(root,{recursive:true});
  const disk=await statfs(root,{bigint:true});
  if(BigInt(bytes)+2n**30n>disk.bavail*disk.bsize)throw Error('Free up disk space before importing this GGUF.');
  const folder=await mkdtemp(join(root,prefix));
  const staging=join(folder,storedName);
  try {
    await pipeline(req,createWriteStream(staging,{flags:'wx'}));
    await inspectSource(await realpath(folder),storedName);
    return {id:basename(folder)};
  } catch(error) {
    await rm(staging,{force:true}).catch(()=>{});
    await rmdir(folder).catch(()=>{});
    throw error;
  }
}

import {open} from 'node:fs/promises';

const primitiveSizes=new Map([[0,1],[1,1],[2,2],[3,2],[4,4],[5,4],[6,4],[7,1],[10,8],[11,8],[12,8]]);
const retained=key=>/^(general\.(architecture|file_type|name|basename)|split\.count)$/.test(key)||
  /\.(block_count|embedding_length|context_length|expert_count|attention\.(head_count|head_count_kv|key_length|value_length)|ssm\.[\w.]+)$/.test(key);

export function readGgufHeader(buf,{includeTensors=false}={}) {
  let offset=0;
  function take(n) {
    if (!Number.isSafeInteger(n)||n<0||offset+n>buf.length) throw new Error('GGUF metadata is malformed or exceeds the 32 MiB read limit.');
    const start=offset;
    offset+=n;
    return start;
  }
  const u32=()=>buf.readUInt32LE(take(4));
  const u64=()=>Number(buf.readBigUInt64LE(take(8)));
  const str=()=>{const n=u64();const at=take(n);return buf.toString('utf8',at,at+n);};
  function value(type,keep) {
    if (type===8) {
      if (keep) return str();
      take(u64());
    } else if (type===9) {
      const itemType=u32(),count=u64(),size=primitiveSizes.get(itemType);
      if (count>buf.length || itemType===9) throw new Error('Unsupported GGUF metadata array.');
      if(keep&&count<=2048&&[2,4,10].includes(itemType)) return Array.from({length:count},()=>value(itemType,true));
      if(size) take(count*size);
      else if(itemType===8) for(let i=0;i<count;i++) take(u64());
      else throw new Error('Unsupported GGUF metadata type.');
    } else {
      if (!primitiveSizes.has(type)) throw new Error('Unsupported GGUF metadata type.');
      const at=take(primitiveSizes.get(type));
      if (keep && type===4) return buf.readUInt32LE(at);
      if (keep && type===2) return buf.readUInt16LE(at);
      if (keep && type===10) return Number(buf.readBigUInt64LE(at));
    }
  }
  if (buf.toString('ascii',take(4),4)!=='GGUF' || ![2,3].includes(u32())) throw new Error('Use a GGUF version 2 or 3 model in little-endian format.');
  const tensors=u64(), fields=u64();
  if (!Number.isSafeInteger(tensors)||tensors<1||tensors>1000000||fields<1||fields>100000) throw new Error('Invalid GGUF metadata counts.');
  const data=new Map();
  for(let i=0;i<fields;i++) {
    const key=str();
    const result=value(u32(),retained(key));
    if(retained(key))data.set(key,result);
  }
  if(includeTensors){
    let parameters=0;
    for(let i=0;i<tensors;i++){
      take(u64());
      const dims=u32();
      if(dims<1||dims>4)throw Error('Invalid GGUF tensor dimensions.');
      let count=1;
      for(let j=0;j<dims;j++)count*=u64();
      if(!Number.isSafeInteger(count)||count<1)throw Error('Invalid GGUF tensor shape.');
      parameters+=count;
      take(12); // tensor type and byte offset
    }
    if(!Number.isSafeInteger(parameters))throw Error('Invalid total parameter count.');
    data.set('tensor.parameters',parameters);
  }
  return data;
}

export async function modelMetadata(path,{includeTensors=false}={}) {
  const f=await open(path,'r');
  try {
    const info=await f.stat();
    const bytes=Buffer.alloc(Math.min(info.size,32*2**20));
    const {bytesRead}=await f.read(bytes,0,bytes.length,0);
    return {info,data:readGgufHeader(bytes.subarray(0,bytesRead),{includeTensors})};
  } finally {await f.close();}
}

export const quants = ['Q3_K_M', 'Q4_K_M', 'Q5_K_M', 'Q6_K', 'Q8_0'];
export const models = Object.entries({
  '3B': [36, 2, [[1517,14.0989],[1841,9.2305],[2122,9.1339],[2421,9.069],[3134,9.0114],[5893,8.9888]]],
  '7B': [28, 4, [[3632,8.2232],[4467,7.997],[5193,7.9279],[5965,7.9066],[7724,7.8996],[14532,7.8961]]],
  '14B': [48, 8, [[7000,6.5281],[8572,6.1311],[10023,6.0389],[11564,6.0004],[14975,5.9821],[28179,5.9737]]],
  '32B': [64, 8, [[15197,5.8008],[18932,5.6224],[22185,5.567],[25641,5.5305],[33208,5.5221],[62500,5.5191]]]
}).map(([id,[layers,kvHeads,rows]]) => {
  const name = 'Qwen2.5-' + id + '-Instruct';
  return {id,name,layers,kvHeads,headDim:128,contextLimit:32768,
    config:'https://huggingface.co/Qwen/' + name + '/blob/main/config.json',
    repo:'https://huggingface.co/ThomasBaruzier/' + name,
    variants:Object.fromEntries([...quants,'F16'].map((q,i)=>[q,{sizeMiB:rows[i][0],ppl:rows[i][1]}]))};
});
for (const m of models) m.repo += '-GGUF';

export const sources = {
  gb10:'https://github.com/pendakwahteknologi/aitopatom-benchmarks/blob/main/03-inference-llama-cpp/README.md',
  ollama:'https://github.com/Arynwood-Technology/local-ai-benchmarks#september-22-2026-cpu-only-vs-rtx-3060',
  bandwidth:'https://www.nvidia.com/en-us/products/workstations/dgx-spark/',
  rtx3060:'https://www.pny.com/pny-geforce-rtx-3060-12gb',
  rtx4090:'https://images.nvidia.com/aem-dam/Solutions/Data-Center/l4/nvidia-ada-gpu-architecture-whitepaper-V2.02.pdf',
  prompt:'https://developer.chrome.com/docs/modern-web-guidance/guides/built-in-ai/language-model',
};

export const hardware = {
  i71255u:{label:'Intel Core i7-1255U',kind:'ram',bandwidth:null,runtime:'LM Studio CPU'},
  cpu:{label:'CPU only',kind:'ram',bandwidth:null,runtime:'llama.cpp CPU'},
  m1:{label:'Apple M1',kind:'unified',bandwidth:68.25,runtime:'llama.cpp Metal'},
  rtx3060:{label:'RTX 3060 desktop',kind:'vram',bandwidth:360,runtime:'llama.cpp CUDA'},
  rtx4090:{label:'RTX 4090 desktop',kind:'vram',bandwidth:1008,runtime:'llama.cpp CUDA'},
  gb10:{label:'NVIDIA GB10',kind:'unified',bandwidth:273,runtime:'llama.cpp CUDA'},
};

export const speed = [
  ...[[97.5,83.9,66.0],[46.2,38.8,29.9],[23.7,19.4,14.7],[10.4,8.1,6.5]]
    .flatMap((row,i)=>row.map((tps,j)=>({model:models[i].id,quant:['Q4_K_M','Q5_K_M','Q8_0'][j],
      device:'gb10',tps,protocol:'llama.cpp CUDA · tg128 · 3 runs · all layers on GPU',source:sources.gb10}))),
  {model:'7B',quant:'Q4_K_M',device:'rtx3060',tps:48.9,protocol:'Ollama generation · all layers on GPU',source:sources.ollama},
  {model:'7B',quant:'Q4_K_M',device:'cpu',tps:6.4,protocol:'Ollama generation · Xeon E5-2665 CPU only',source:sources.ollama},
];

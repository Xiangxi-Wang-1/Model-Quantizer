const notes=[
  {tags:['coding','quality'],label:'AWQ paper',url:'https://arxiv.org/abs/2306.00978',
    text:'Quantization methods can preserve quality differently at the same bit width. Benchmark the exact build and task you plan to use.'},
  {tags:['context','general','quality'],label:'llama.cpp perplexity guide',url:'https://github.com/ggml-org/llama.cpp/blob/master/tools/perplexity/README.md',
    text:'Perplexity tracks next-token prediction. Use the LM Studio task checks to evaluate behavior on a specific workload.'},
  {tags:['speed','writing'],label:'llama.cpp benchmark guide',url:'https://github.com/ggml-org/llama.cpp/blob/master/tools/llama-bench/README.md',
    text:'Prompt processing and token generation are separate measurements. The speed shown here is generation throughput.'},
];

export function retrieveNotes(profile) {
  const tags=[profile.use,profile.priority,...(profile.context>4096?['context']:[])];
  return notes.filter(n=>n.tags.some(tag=>tags.includes(tag))).slice(0,2);
}

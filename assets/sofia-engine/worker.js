// Self-hosted wllama 4.0.0, installed only at build time.
import { Wllama } from './wllama.js';
const MAX=384*1024*1024;
let started=false;
self.onmessage=async({data})=>{
 if(started)return;started=true;
 let engine,answer,failed=false;
 try{
  const {file,sha256,gpu,messages}=data;
  if(!(file instanceof Blob)||file.size<24||file.size>MAX||!/^[a-f0-9]{64}$/.test(sha256)||!Array.isArray(messages)||messages.length>10||!messages.every(m=>['system','user','assistant'].includes(m.role)&&typeof m.content==='string'))throw Error();
  if(messages.reduce((n,m)=>n+new TextEncoder().encode(m.content).length+24,0)>1600)throw Error();
  const head=new Uint8Array(await file.slice(0,8).arrayBuffer());
  if(String.fromCharCode(...head.slice(0,4))!=='GGUF'||![2,3].includes(new DataView(head.buffer).getUint32(4,true)))throw Error();
  const hash=Array.from(new Uint8Array(await crypto.subtle.digest('SHA-256',await file.arrayBuffer())),b=>b.toString(16).padStart(2,'0')).join('');
  if(hash!==sha256)throw Error();
  if(gpu===true&&(!navigator.gpu||!await navigator.gpu.requestAdapter()))throw Error();
  const local=name=>new URL(name,import.meta.url).href;
  engine=new Wllama({default:local('./wllama.wasm')},{logger:{debug(){},log(){},warn(){},error(){}}});
  engine.setCompat({wasm:local('./compat.wasm')});
  await engine.loadModel([file],{n_ctx:2048,n_threads:1,n_batch:64,n_ubatch:64,n_parallel:1,n_gpu_layers:gpu===true?999:0,ctx_shift:false,warmup:false});
  if(!engine.getChatTemplate())throw Error();
  const result=await engine.createChatCompletion({messages,max_tokens:128,temperature:0.3,stream:false,cache_prompt:false});
  answer=result?.choices?.[0]?.message?.content;
  if(typeof answer!=='string'||!answer.trim()||answer.length>16000)throw Error();
 }catch{failed=true}
 finally{if(engine)try{await engine.exit()}catch{failed=true}}
 self.postMessage(failed?{kind:'ERROR'}:{kind:'DONE',text:answer});
};

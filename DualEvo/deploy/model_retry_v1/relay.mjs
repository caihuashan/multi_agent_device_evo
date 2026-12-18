import http from 'node:http';
import { forward } from "./relay_http.mjs";
const server=http.createServer(async (req,res)=>{
  try {
    const m=req.url.match(/^\/(800[0-7]|29000|31000)\/v1\/chat\/completions$/);
    if (!m || req.method!=='POST') {res.writeHead(404).end();return;}
    const fleet=['29000','31000'].includes(m[1]);
    if (fleet && !process.env.SAB_CCC_SOCKET) {res.writeHead(404).end();return;}
    const chunks=[]; for await(const c of req) chunks.push(c);
    const body=JSON.parse(Buffer.concat(chunks));
    if(body.model!=='Qwen/Qwen3.5-9B') throw Error('unexpected model');
    for (const message of body.messages) {
      if (message.role === 'developer') message.role = 'system';
    }
    delete body.max_completion_tokens;
    Object.assign(body,{reasoning_effort:'high',temperature:1.0,top_p:1.0,top_k:-1,max_tokens:16384,chat_template_kwargs:{enable_thinking:true}});
    const address=fleet ? {socketPath:process.env.SAB_CCC_SOCKET.replace('fleet',m[1])} : {hostname:'127.0.0.1',port:Number(m[1])};
    await forward(req,res,{...address,path:'/v1/chat/completions',
      headers:{authorization:req.headers.authorization}}, JSON.stringify(body), {
        port:+m[1],reasoning_effort:body.reasoning_effort,temperature:body.temperature,
        top_p:body.top_p,top_k:body.top_k,max_tokens:body.max_tokens,thinking:true,
        tools:body.tools?.map(t=>t.function?.name)
      });
  } catch {if(!res.headersSent)res.writeHead(400);res.end();}
});
server.listen(0,'127.0.0.1',()=>console.log(server.address().port));

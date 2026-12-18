import { forward } from "./relay_http.mjs";
import http from 'node:http';
import { createHash } from 'node:crypto';
import { readFileSync } from 'node:fs';

const config = JSON.parse(readFileSync(new URL('../gpt-executor.json', import.meta.url)));
const target = { socketPath: config.socket_path, path: '/v1/responses' };
function classify(err) {
  const msg=String(err?.message ?? '');
  const category=['policy','content_filter','unsupported','rate limit','overloaded','context','timeout','invalid','unavailable','authentication'].find(x=>msg.toLowerCase().includes(x));
  return {code:String(err?.code ?? err?.type ?? '').replace(/[^\w.-]/g,'').slice(0,70),category:category??'other'};
}
const server = http.createServer(async (req, res) => {
  // Both slots on one port can be active. Pin each execution independently.
  const route = /^\/800[0-7]\/([0-9a-f]{32})\/v1\/responses$/.exec(req.url);
  if (req.method !== 'POST' || !route ||
      req.headers.authorization !== 'Bearer '+process.env.SAB_GPT_SESSION_KEY) {
    res.writeHead(403).end();
    return;
  }
  try {
    const chunks = [];
    for await (const chunk of req) chunks.push(chunk);
    const body = JSON.parse(Buffer.concat(chunks));
    if (body.model !== 'gpt-6.2-sol' || body.stream !== true) throw Error('Unexpected executor request');
    delete body.temperature;
    delete body.top_p;
    body.store = false;
    body.max_output_tokens = 8192;
    body.reasoning = {...body.reasoning, effort:'high'};
    const payload=JSON.stringify(body);
    const sid = route[1];
    const upstream = {...target, headers:{'x-session-id':sid}};
    await forward(req, res, upstream, payload, {
      affinity:createHash('sha256').update(sid).digest('hex').slice(0,16),
      model:body.model,effort:body.reasoning.effort,max_tokens:body.max_output_tokens,
      sampling:'default',tools:body.tools?.map(t=>t.name)
    }, (reply,log) => {
      if (!reply.headers['content-type']?.includes('text/event-stream')) return;
      let buffer='';
      reply.on('data', chunk => {
        buffer+=chunk.toString();
        let end;
        while((end=buffer.indexOf('\n'))>=0) {
          const line=buffer.slice(0,end);buffer=buffer.slice(end+1);
          if(!line.startsWith('data:') || !/response\.failed|response\.incomplete|"type"\s*:\s*"error"/.test(line))continue;
          try {
            const data=JSON.parse(line.slice(5));
            if(['error','response.failed','response.incomplete'].includes(data.type)) {
              log({event:data.type,request_bytes:Buffer.byteLength(payload),
                   ...classify(data.error ?? data.response?.error ?? data)});
            }
          } catch {}
        }
        if(buffer.length>4*1024*1024)buffer='';
      });
    });
  } catch {
    if(!res.headersSent)res.writeHead(400);
    res.end();
  }
});
server.listen(0,'127.0.0.1',()=>console.log(server.address().port));


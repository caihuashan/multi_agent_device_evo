import assert from "node:assert/strict";
import test from "node:test";
import { spawn } from "node:child_process";
import http from "node:http";
import { createHash, randomBytes } from "node:crypto";
import { once } from "node:events";
import { createInterface } from "node:readline";
import { copyFileSync, mkdirSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import { fileURLToPath } from "node:url";

const overlay = fileURLToPath(new URL("../deploy/model_retry_v1/",import.meta.url));
const dsh = process.env.DSH_COMPLEX_REPO || fileURLToPath(new URL("../../dsh_complex/",import.meta.url));
for (const gpt of [true,false]) test(gpt ? "GPT Responses relay" : "Qwen chat relay",
  {concurrency:true, timeout:50000},async t=>{
  const dir=mkdtempSync("/tmp/dualevo-v1-");
  const adapter=join(dir,"adapter");
  mkdirSync(adapter);
  const socket=join(dir,"29000.sock"), log=join(dir,"wire.jsonl");
  const script=gpt?"gpt_relay.mjs":"relay.mjs";
  for (const name of [script,"relay_http.mjs"]) copyFileSync(join(overlay,name),join(adapter,name));
  copyFileSync(join(dsh,"modules/model_retry.mjs"),join(adapter,"model_retry.mjs"));
  writeFileSync(join(dir,"gpt-executor.json"),JSON.stringify({socket_path:socket}));
  const events=new Map();
  const firstWave=[];
  const backend=http.createServer(async(req,res)=>{
    let data="";
    for await(const part of req) data+=part;
    const msg=JSON.parse(data);
    const cases=events.get(msg.tag)??[];
    cases.push({head:req.headers, data});
    events.set(msg.tag,cases);
    if(msg.tag.startsWith("task-")) {
      if (msg.turn === 0) {
        firstWave.push(res);
        // Do not release any task until both slots on every port are in use.
        if (firstWave.length===16) for (const reply of firstWave) reply.end("ready");
      } else res.end("next");
    } else if(msg.tag==="partial") {
      res.writeHead(200,{"content-type":"text/event-stream"});
      res.write("data: partial\n\n");
      setTimeout(()=>res.destroy(),30);
    } else if(msg.tag==="auth") res.writeHead(401).end();
    else if(msg.tag==="forever" || cases.length===1) res.writeHead(408).end();
    else res.writeHead(200,{"content-type":"text/event-stream"}).end("data: done\n\n");
  });
  backend.listen(socket);
  await once(backend,"listening");
  const child=spawn(process.execPath,[join(adapter,script)],{env:{...process.env,
    SAB_GPT_SESSION_KEY:"mock-session-secret", SAB_WIRE_LOG:log, DUALEVO_MODEL_RETRIES:"3",
    SAB_CCC_SOCKET:join(dir,"fleet.sock")},stdio:["ignore","pipe","inherit"]});
  t.after(async()=>{
    if (child.exitCode===null && child.signalCode===null) {child.kill();await once(child,"exit");}
    backend.closeAllConnections();backend.close();rmSync(dir,{recursive:true,force:true});
  });
  const [port]=await once(createInterface({input:child.stdout}),"line");
  const sid=randomBytes(16).toString("hex");
  function send(tag,deadline) {
    return fetch("http://127.0.0.1:"+port+(gpt?"/8000/"+sid+"/v1/responses":"/29000/v1/chat/completions"),{
      method:"POST",headers:{authorization:"Bearer mock-session-secret",...(deadline?{"x-dualevo-deadline-ms":String(deadline)}:{})},
      body:JSON.stringify({tag,stream:true,model:gpt?"gpt-6.2-sol":"Qwen/Qwen3.5-9B",messages:[]})});
  }
  if (gpt) {
    const sessions=Array.from({length:16},()=>randomBytes(16).toString("hex"));
    const post=(path,body)=>fetch("http://127.0.0.1:"+port+path,{
      method:"POST",headers:{authorization:"Bearer mock-session-secret"},
      body:JSON.stringify({stream:true,model:"gpt-6.2-sol",...body})});
    for (const path of ["/8000/v1/responses","/8000/invalid/v1/responses","/8008/"+sid+"/v1/responses"]) {
      assert.equal((await post(path,{tag:"invalid"})).status,403);
    }
    assert.ok(!events.has("invalid"));
    await Promise.all(sessions.map(async (id,i)=>{
      const tag="task-"+i, path="/"+(8000+i%8)+"/"+id+"/v1/responses";
      const input=[{type:"function_call",id:"fc_"+i,call_id:"call_"+i,name:"mock",arguments:"{}"},
                   {type:"function_call_output",call_id:"call_"+i,output:"ok"}];
      for (let turn=0;turn<3;turn++) {
        const response=await post(path,{tag,turn,input});
        assert.equal(await response.text(),turn===0?"ready":"next");
      }
      const batch=events.get(tag);
      assert.equal(batch.length,3);
      for (const item of batch) {
        assert.equal(item.head["x-session-id"],id);
        assert.deepEqual(JSON.parse(item.data).input,input);
      }
    }));
    const logData=readFileSync(log,"utf8");
    for (const id of sessions) {
      assert.ok(!logData.includes(id));
      assert.ok(logData.includes(createHash("sha256").update(id).digest("hex").slice(0,16)));
    }
  }
  const [ok,exhausted,permanent,late,partial]=await Promise.all([
    send("ok").then(r=>r.text()),send("forever"),send("auth"),send("deadline",Date.now()+1000),
    send("partial").then(r=>r.text()).then(()=>"ok",()=>"closed"),
  ]);
  assert.equal(ok,"data: done\n\n");
  assert.equal(exhausted.status,408);
  assert.equal(permanent.status,401);
  assert.equal(late.status,408);
  assert.equal(partial,"closed");
  for (const [k,n] of Object.entries({ok:2,forever:4,auth:1,deadline:1,partial:1})){
    const batch=events.get(k);
    assert.equal(batch.length,n);
    assert.equal(new Set(batch.map(e=>e.head["x-request-id"])).size,1);
    assert.equal(new Set(batch.map(e=>e.head["x-attempt-id"])).size,n);
    assert.equal(new Set(batch.map(e=>e.data)).size,1);
    for (const e of batch) assert.equal(e.head["x-session-id"],gpt?sid:undefined);
  }
  const wire=readFileSync(log,"utf8");
  assert.ok(!wire.includes("mock-session-secret"));
  assert.ok(!wire.includes(sid));
  assert.ok(wire.includes("model_exhausted"));
});

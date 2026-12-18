import test from "node:test";
import assert from "node:assert/strict";
import { modelRequest, ModelCallError, retryAfterMs, transient } from "../modules/model_retry.mjs";
import { requestSummary } from "../modules/induction.mjs";

const fake = () => {
  const log = [], waits = [];
  return { log, waits, opts: { role:"unit", log: row=>log.push(row), random:()=>0.5, wait:async ms=>waits.push(ms) } };
};

test("three retries share the same request id and preserve the final HTTP status", async () => {
  for (const status of transient) {
    const {log,waits,opts} = fake(), traces = [];
    const result = await modelRequest(async ({trace})=>{
      traces.push(trace);
      return new Response("", {status});
    },opts);
    assert.equal(result.status,status);
    assert.equal(log.at(-1).event,"model_exhausted");
    assert.deepEqual(waits,[3000,6000,12000]);
    assert.equal(new Set(traces.map(t=>t["X-Request-ID"])).size,1);
    assert.equal(new Set(traces.map(t=>t["X-Attempt-ID"])).size,4);
  }
});

test("retry-after, network reset, success",async ()=>{
  const {waits,opts}=fake();
  const result=await modelRequest(async ({attempt})=>{
    if(attempt===0) return new Response("",{status:429,headers:{"retry-after":"9"}});
    if(attempt===1) throw Object.assign(new Error("reset"), {code:"ECONNRESET"});
    return new Response("ok");
  },opts);
  assert.equal(await result.text(),"ok");
  assert.deepEqual(waits,[9000,6000]);
  assert.equal(retryAfterMs("invalid"),0);
  assert.equal(retryAfterMs("1"),1000);
});

test("no replay after response headers, cancellation, deadline or permanent error",async ()=>{
  for(const status of [200,400,401,403,422,408]){
    const {waits,opts}=fake();
    const result=await modelRequest(async()=>new Response("",{status}),{...opts,deadline:Date.now()+1000});
    assert.equal(result.status,status);
    assert.deepEqual(waits,[]);
  }
  const controller=new AbortController();
  let calls=0;
  await assert.rejects(modelRequest(async()=>{
    calls++; return new Response("",{status:408});
  },{...fake().opts,signal:controller.signal,wait:async()=>controller.abort()}), {name:"AbortError"});
  assert.equal(calls,1);
});

test("summary does not feed transport errors into content repair",async t=>{
  const old=process.env.DUALEVO_MODEL_RETRIES;
  process.env.DUALEVO_MODEL_RETRIES="0";
  t.after(()=>{if(old===undefined) delete process.env.DUALEVO_MODEL_RETRIES;else process.env.DUALEVO_MODEL_RETRIES=old;});
  const request=t.mock.method(globalThis,"fetch",async()=>new Response("",{status:408}));
  await assert.rejects(requestSummary({url:"http://example.invalid",model:"mock"},"",{}),ModelCallError);
  assert.equal(request.mock.callCount(),1);
});

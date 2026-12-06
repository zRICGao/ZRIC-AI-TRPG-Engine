const fs=require('node:fs'),vm=require('node:vm'),assert=require('node:assert/strict');
(async()=>{
  let fragments=['data: {"type":"te','xt","content":"hello"}\n\n','data: {"type":"done","full_text":"hello"}\n\n'];
  const context={window:{},location:{origin:'http://localhost',protocol:'http:'},TextDecoder,
    fetch:async()=>new Response(new ReadableStream({start(c){for(const s of fragments)c.enqueue(new TextEncoder().encode(s));c.close();}}))};
  vm.runInNewContext(fs.readFileSync('frontend_api.js','utf8'),context);
  assert.equal(await context.window.WorldAPI.stream('/test',{},()=>{}),'hello');
  fragments=['data: {"type":"text","content":"partial"}\n\n'];
  await assert.rejects(context.window.WorldAPI.stream('/test',{}),/interrupted/);
  fragments=['data: {"type":"error","content":"failed"}\n\n'];
  await assert.rejects(context.window.WorldAPI.stream('/test',{}),/failed/);
  context.fetch=async()=>{throw new TypeError('Failed to fetch');};
  await assert.rejects(context.window.WorldAPI.json('/test',{}),/本地游戏引擎/);
  await assert.rejects(context.window.WorldAPI.stream('/test',{}),/本地游戏引擎/);
  context.fetch=async()=>new Response(JSON.stringify({status:'error',message:'模型服务请求超时'}),{headers:{'Content-Type':'application/json'}});
  await assert.rejects(context.window.WorldAPI.decide({player_action:'继续'}),/模型服务请求超时/);
  console.log('PASS: fragmented SSE, missing done, server error, backend connection failure, provider error.');
})().catch(e=>{console.error(e);process.exitCode=1;});

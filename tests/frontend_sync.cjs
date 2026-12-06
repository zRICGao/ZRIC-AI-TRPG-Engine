const fs=require('node:fs');
const vm=require('node:vm');
const assert=require('node:assert/strict');
const path=require('node:path');
const {webcrypto}=require('node:crypto');
const root=path.join(__dirname,'..');
let revision='world:1',paused=false,fail=false,accept=true,tick,applies=0,status;
const listeners=new Map();
const pageListeners=new Map();
const context=vm.createContext({window:{addEventListener:(name,fn)=>pageListeners.set(name,fn),removeEventListener:name=>pageListeners.delete(name)},
  location:{protocol:'http:',origin:'http://192.168.1.2:8000'},
  crypto:{getRandomValues:value=>webcrypto.getRandomValues(value)},Uint8Array,
  document:{hidden:false,addEventListener:(name,fn)=>listeners.set(name,fn),removeEventListener:name=>listeners.delete(name)},
  setInterval:fn=>{tick=fn;return 1;},clearInterval:()=>{tick=null;},
  fetch:async()=>{if(fail)throw new Error('offline');return {ok:true,json:async()=>({revision,enabled:true})};}
});
vm.runInContext(fs.readFileSync(path.join(root,'frontend_api.js'),'utf8'),context);
context.WorldAPI=context.window.WorldAPI;
vm.runInContext(fs.readFileSync(path.join(root,'frontend_sync.js'),'utf8'),context);
const flush=()=>new Promise(resolve=>setImmediate(resolve));
(async()=>{
  const key=context.WorldAPI.operationKey();
  assert.match(key,/^[0-9a-f]{8}-[0-9a-f]{4}-4[0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}$/);
  const sync=context.window.WorldSync.start({canApply:()=>!paused,
    onChange:async()=>{applies++;return accept;},onStatus:value=>{status=value;}});
  await flush();assert.equal(applies,1);
  await tick();assert.equal(applies,1);
  paused=true;revision='world:2';await tick();assert.equal(applies,1);assert(status.paused);
  paused=false;await tick();assert.equal(applies,2);
  revision='world:3';accept=false;await tick();assert.equal(applies,3);
  accept=true;await tick();assert.equal(applies,4);await tick();assert.equal(applies,4);
  fail=true;await tick();assert.equal(status.connected,false);
  fail=false;revision='world:4';context.document.hidden=true;await tick();assert.equal(applies,4);
  context.document.hidden=false;listeners.get('visibilitychange')();await flush();assert.equal(applies,5);
  pageListeners.get('pagehide')({persisted:true});assert(tick);
  revision='world:5';pageListeners.get('pageshow')({persisted:true});await flush();assert.equal(applies,6);
  sync.stop();assert.equal(tick,null);assert.equal(listeners.size,0);
  assert.equal(pageListeners.size,0);
  console.log('PASS: LAN-safe operation IDs; shared updates; deferred edits; failed apply retry; reconnect; visibility; BFCache; cleanup.');
})().catch(error=>{console.error(error);process.exitCode=1;});

const fs=require('node:fs');
const vm=require('node:vm');
const path=require('node:path');
const assert=require('node:assert/strict');
const root=path.join(__dirname,'..');
let instance,entities=[{uid:'ent_guard',id:1,name:'守卫',entity_type:'npc',status:'active',
  state_desc:JSON.stringify({emotion:{trust:1}})}];
const context=vm.createContext({console,URLSearchParams,setTimeout,clearTimeout,
  location:{search:''},matchMedia:()=>({matches:false}),
  WorldAPI:{base:'',json:async()=>({logs:[]})},
  fetch:async url=>({ok:true,json:async()=>url.includes('world-entities')?{entities}:{characters:[]}})
});
vm.runInContext(fs.readFileSync(path.join(root,'frontend_vendor/vue.global.prod.js'),'utf8'),context);
context.document={getElementById:()=>null};
context.Vue.onMounted=()=>{};
context.Vue.createApp=options=>({mount(){instance=options.setup();}});
const html=fs.readFileSync(path.join(root,'phone.html'),'utf8');
const source=[...html.matchAll(/<script(?:\s[^>]*)?>([\s\S]*?)<\/script>/g)].map(m=>m[1]).find(s=>s.includes('const { createApp'));
vm.runInContext(source,context);
(async()=>{
  await instance.refreshContacts();await instance.openChat(instance.contacts.value[0]);
  const original=instance.active.value;
  instance.input.value='正在输入，请保留';
  entities[0]={...entities[0],name:'改名后的守卫',status:'moved',state_desc:JSON.stringify({emotion:{trust:22,fear:3}})};
  await instance.refreshContacts();
  assert.equal(instance.active.value,original);assert.equal(original.name,'改名后的守卫');
  assert.equal(original.trust,22);assert.equal(original.fear,3);assert.equal(original.status,'moved');
  assert.equal(instance.input.value,'正在输入，请保留');assert.equal(instance.page.value,'chat');
  entities=[];await instance.refreshContacts();
  assert.equal(instance.activeUnavailable.value,true);assert.equal(instance.input.value,'正在输入，请保留');
  await instance.send();assert.equal(instance.input.value,'正在输入，请保留');
  console.log('PASS: current NPC metadata refreshes in place; message input survives; removed NPC cannot receive a stale send.');
})().catch(error=>{console.error(error);process.exitCode=1;});

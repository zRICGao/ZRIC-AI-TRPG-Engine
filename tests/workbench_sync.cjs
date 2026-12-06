const fs=require('node:fs'),vm=require('node:vm'),path=require('node:path'),assert=require('node:assert/strict');
const root=path.join(__dirname,'..');
let instance,mounted,sync,nodes=[],current=1,hold=null;
const context=vm.createContext({console,setTimeout,clearTimeout,setInterval,clearInterval,URLSearchParams,
  location:{search:'?resume=1'},WorldUI:{dialog:{}},WorldNPCReview:{active:false},WorldSync:{start:options=>{sync=options;}},
  alert:message=>{throw new Error(message);},confirm:()=>true,
  WorldAPI:{base:'',async json(url){
    if(url==='/api/game/state') {if(hold)await hold;return {nodes:JSON.parse(JSON.stringify(nodes)),characters:[],current_node_id:current};}
    return {config:{},keys:{}};
  },async checkedRequest(url){return {json:async()=>url.includes('world-entities')?{entities:[]}:{}};}}
});
vm.runInContext(fs.readFileSync(path.join(root,'frontend_vendor/vue.global.prod.js'),'utf8'),context);
context.window=context;
vm.runInContext(fs.readFileSync(path.join(root,'frontend_encyclopedia.js'),'utf8'),context);
context.document={activeElement:{matches:()=>false},querySelector:()=>null};
context.Vue.onMounted=callback=>{mounted=callback;};
context.Vue.createApp=options=>({config:{},directive(){},mount(){instance=options.setup();}});
const source=[...fs.readFileSync(path.join(root,'index.html'),'utf8').matchAll(/<script(?:\s[^>]*)?>([\s\S]*?)<\/script>/g)].map(m=>m[1]).find(s=>s.includes('const app = createApp'));
vm.runInContext(source,context);
(async()=>{
  await mounted();assert.equal(instance.appState.value,'menu');
  nodes=[{id:1,name:'开场',summary:'',content:'正文',options:[]},{id:2,name:'车站',summary:'',content:'站台',options:[]}];
  assert(sync.canApply());await sync.onChange({current_scene_id:1});
  context.WorldNPCReview.active=true;assert.equal(sync.canApply(),false,'NPC review pauses incoming world changes');
  context.WorldNPCReview.active=false;assert.equal(sync.canApply(),true);
  assert.equal(instance.appState.value,'game');assert.equal(instance.currentNode.value.id,1);
  current=2;await sync.onChange({current_scene_id:2});assert.equal(instance.currentNode.value.id,2);
  let release;hold=new Promise(resolve=>{release=resolve;});
  const incoming=instance.fetchGameState(true,sync.canApply);
  await instance.toggleEditMode();await context.Vue.nextTick();instance.editData.value.content='正在编辑';
  nodes[1].content='另一台已保存';release();assert.equal(await incoming,false);hold=null;
  assert.equal(instance.editData.value.content,'正在编辑');assert.equal(sync.canApply(),false);
  console.log('PASS: phone waiting before campaign load joins later; shared navigation follows; late sync response preserves edits.');
})().catch(error=>{console.error(error);process.exitCode=1;});

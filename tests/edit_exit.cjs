/* Exercise the real Vue setup with an in-memory API; no browser or real database. */
const fs = require('node:fs');
const vm = require('node:vm');
const assert = require('node:assert/strict');
const path = require('node:path');
const root = path.join(__dirname, '..');
const nodes = [
  {id:1,name:'开场',summary:'原摘要',content:'原正文',options:[],all_options:[]},
  {id:2,name:'车站',summary:'下一幕',content:'车站正文',options:[],all_options:[]}
];
let instance, rejectSave = false, writes = 0, holdSave = null;
const clone = value => JSON.parse(JSON.stringify(value));
const context = vm.createContext({console, setTimeout, clearTimeout, setInterval, clearInterval,
  alert: message => {throw new Error(message);}, confirm: () => true,
  WorldUI:{dialog:{}}, WorldAPI:{base:'',
    async checkedRequest(url, options) {
      if (options?.method==='PUT' && url.startsWith('/api/game/node/')) {
        if (rejectSave) throw new Error('测试连接失败');
        if (holdSave) await holdSave;
        Object.assign(nodes.find(n=>n.id===Number(url.split('/').pop())), JSON.parse(options.body));
        writes++;
      }
      return {json:async()=>url.includes('world-entities')?{entities:[]}:url.includes('stat-labels')?{hp_label:'HP',san_label:'SAN'}:{}};
    },
    async json(url) {
      if (url==='/api/game/state') return {nodes:clone(nodes),characters:[],current_node_id:1};
      return {};
    }
  }
});
vm.runInContext(fs.readFileSync(path.join(root,'frontend_vendor/vue.global.prod.js'),'utf8'),context);
context.window=context;
vm.runInContext(fs.readFileSync(path.join(root,'frontend_encyclopedia.js'),'utf8'),context);
context.Vue.onMounted = () => {};
context.Vue.createApp = options => ({config:{},directive(){},mount(){instance=options.setup(); return instance;}});
const html = fs.readFileSync(path.join(root,'index.html'),'utf8');
const script = [...html.matchAll(/<script(?:\s[^>]*)?>([\s\S]*?)<\/script>/g)].map(m=>m[1]).find(s=>s.includes('const app = createApp'));
vm.runInContext(script,context);
(async()=>{
  await instance.fetchGameState(true);
  await instance.toggleEditMode(); await context.Vue.nextTick();
  instance.editData.value.name='修改后的标题';
  let pending=instance.toggleEditMode();
  assert.equal(instance.showEditExit.value,true);
  instance.cancelEditExit(); await pending;
  assert.equal(instance.isEditMode.value,true);
  assert.equal(instance.editData.value.name,'修改后的标题');

  pending=instance.toggleEditMode(); await instance.finishEditExit(false); await pending;
  assert.equal(instance.isEditMode.value,false);
  assert.equal(nodes[0].name,'开场'); assert.equal(writes,0);

  await instance.toggleEditMode(); await context.Vue.nextTick();
  instance.editData.value.content='必须保留的正文'; rejectSave=true;
  pending=instance.toggleEditMode(); await instance.finishEditExit(true);
  assert.equal(instance.showEditExit.value,true);
  assert.equal(instance.isEditMode.value,true);
  assert.equal(instance.editData.value.content,'必须保留的正文');
  assert(instance.editExitError.value.includes('保存失败'));
  rejectSave=false; await instance.finishEditExit(true); await pending;
  assert.equal(instance.isEditMode.value,false);
  assert.equal(nodes[0].content,'必须保留的正文'); assert.equal(writes,1);

  await instance.toggleEditMode(); await context.Vue.nextTick();
  instance.editData.value.summary='即将放弃';
  pending=instance.jumpToNode(2);
  assert.equal(instance.currentNode.value.id,1);
  assert.equal(instance.showEditExit.value,true);
  await instance.finishEditExit(false); await pending;
  assert.equal(instance.currentNode.value.id,2); assert.equal(nodes[0].summary,'原摘要');

  instance.editData.value.name='保留直到决定';
  pending=instance.leaveWorkbench();
  assert.equal(instance.showEditExit.value,true);
  instance.cancelEditExit(); await pending;
  assert.equal(instance.isEditMode.value,true);
  let releaseSave;
  holdSave=new Promise(resolve=>{releaseSave=resolve;});
  const saving=instance.saveNodeChanges();
  instance.editData.value.name='保存期间继续输入';
  releaseSave(); await saving; holdSave=null;
  assert.equal(nodes[1].name,'保留直到决定');
  assert.equal(instance.editData.value.name,'保存期间继续输入');
  pending=instance.toggleEditMode();
  assert.equal(instance.showEditExit.value,true);
  instance.cancelEditExit(); await pending;
  console.log('PASS: dismiss keeps editing; discard never writes; failed save retains input; successful retry exits; scene/home protect edits; edits during a pending save remain protected.');
})().catch(e=>{console.error(e);process.exitCode=1;});

const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');
const root = path.join(__dirname, '..');

function workbench() {
    let app;
    const state = {nodes:[{id:1,name:'车站',summary:'摘要',content:'正文',is_draft:false}],characters:[],current_node_id:1,current_save_folder:'测试存档'};
    const context = vm.createContext({console, setTimeout, clearTimeout});
    vm.runInContext(fs.readFileSync(path.join(root,'frontend_vendor/vue.global.prod.js'),'utf8'),context);
    context.window=context;
    context.matchMedia=()=>({matches:true});
    context.createEncyclopedia=()=>({});
    context.alert=message=>{throw new Error(message);};
    context.WorldAPI={base:'',json:async url=>url==='/api/game/state'?state:{},
        optionsFor:(node,id)=>(node?.options || []).filter(o=>!o.timeline_id || o.timeline_id===id),
        checkedRequest:async()=>({json:async()=>({})})};
    context.Vue.onMounted=()=>{};
    context.Vue.onUnmounted=()=>{};
    context.Vue.createApp=definition=>({config:{},directive(){},mount(){app=definition.setup();return app;}});
    vm.runInContext(fs.readFileSync(path.join(root,'frontend_ui.js'),'utf8'),context);
    const html=fs.readFileSync(path.join(root,'index.html'),'utf8');
    const source=[...html.matchAll(/<script\b[^>]*>([\s\S]*?)<\/script>/gi)].map(m=>m[1]).find(s=>s.includes('const app = createApp'));
    vm.runInContext(source,context);
    return {app,state,context,api:context.WorldAPI,ui:context.WorldUI,tick:context.Vue.nextTick};
}

test('resume details use server scene and recorded save time, with honest legacy fallback',async()=>{
    const {app,state}=workbench();
    state.saved_at='2026-11-09T10:11:12+00:00';
    await app.checkCurrentSession();
    assert.equal(app.sessionInfo.value.saveName,'测试存档');
    assert.equal(app.sessionInfo.value.sceneName,'车站');
    assert.match(app.sessionInfo.value.savedAt,/2026/);
    state.saved_at='';state.current_save_folder='';state.current_node_id=999;
    await app.checkCurrentSession();
    assert.equal(app.sessionInfo.value.sceneName,'车站');
    assert.match(app.sessionInfo.value.savedAt,/未记录/);
    assert.match(app.sessionInfo.value.saveName,/尚未另存/);
});

test('directory searches names summaries and IDs and limits team and recent results',async()=>{
    const {app}=workbench();
    app.storyNodes.value=[{id:1,name:'车站',summary:'出发',options:[{next_node_id:2}]},{id:2,name:'桥头',summary:'渡河'},{id:3,name:'酒馆'},{id:4,name:'草稿',is_draft:true}];
    app.timelines.value=[{id:9,status:'active',current_node_id:1}];
    app.directoryQuery.value='渡河';assert.equal(app.directoryNodes.value[0].id,2);
    app.directoryQuery.value='#3';assert.equal(app.directoryNodes.value[0].name,'酒馆');
    app.directoryQuery.value='';app.directoryScope.value='team:9';
    assert.equal(JSON.stringify(app.directoryNodes.value.map(n=>n.id)),'[1,2]');
    await app.jumpToNode(2);await app.jumpToNode(1);
    app.directoryScope.value='recent';assert.equal(JSON.stringify(app.directoryNodes.value.map(n=>n.id)),'[1,2]');
    app.directoryQuery.value='不存在';assert.equal(app.directoryNodes.value.length,0);
});

test('party scope selects actual team membership and room occupants; NPC details start collapsed',()=>{
    const {app}=workbench();
    app.currentNode.value={id:1};app.mapRooms.value=[{id:7,node_id:1}];
    app.characters.value=[{id:1,role:'PC',entity_uid:'p1'},{id:2,role:'PC',entity_uid:'p2'},{id:3,role:'NPC',entity_uid:'n1'},{id:4,role:'NPC',entity_uid:'n2'}];
    app.timelines.value=[{id:9,status:'active',current_node_id:1,current_room_id:7,characters:[{id:1}]}];
    app.worldEntities.value=[{uid:'n1',room_id:7,present:true,status:'active'},{uid:'n2',room_id:8,present:true}];
    assert.equal(JSON.stringify(app.partyCharacters.value.map(c=>c.id)),'[1,2,3]');
    app.partyScope.value='team:9';assert.equal(JSON.stringify(app.partyCharacters.value.map(c=>c.id)),'[1,3]');
    assert.equal(app.charIsCollapsed(app.characters.value[2]),true);
    app.toggleCharCollapse(3);assert.equal(app.charIsCollapsed(app.characters.value[2]),false);
    app.partyScope.value='all';assert.equal(app.partyCharacters.value.length,4);
});

test('failed character autosave retains input across refresh and can be retried',async()=>{
    const {app,state,api}=workbench();
    state.world_epoch='world-a';state.characters=[{id:1,name:'角色',role:'PC',hp:100,san:80}];
    await app.fetchGameState();app.characters.value[0].hp=75;
    api.checkedRequest=async(url)=>{if(url.includes('/character/'))throw Error('测试连接失败');return {json:async()=>({})};};
    assert.equal(await app.saveCharacterState(app.characters.value[0]),false);
    assert.equal(app.characterSaveStates.value[1].status,'error');
    // Mimic fresh JSON from the server, not a shared in-memory object.
    state.characters=[{id:1,name:'角色',role:'PC',hp:100,san:80}];
    await app.fetchGameState();assert.equal(app.characters.value[0].hp,75);
    api.checkedRequest=async()=>({json:async()=>({})});
    assert.equal(await app.saveCharacterState(app.characters.value[0]),true);
    assert.equal(app.characterSaveStates.value[1].status,'saved');
});

test('rapid attribute edits are sent in order and earlier responses cannot mark later edits saved',async()=>{
    const {app,api}=workbench();let release;const values=[];
    api.checkedRequest=async(url,options)=>{values.push(JSON.parse(options.body).hp);if(values.length===1)await new Promise(r=>release=r);return {json:async()=>({})};};
    const char={id:1,name:'玩家',hp:70,san:80};const first=app.saveCharacterState(char);
    await Promise.resolve();char.hp=60;const second=app.saveCharacterState(char);
    assert.deepEqual(values,[70]);assert.equal(app.characterSaveStates.value[1].status,'saving');
    release();await Promise.all([first,second]);assert.deepEqual(values,[70,60]);
    assert.equal(app.characterSaveStates.value[1].status,'saved');
});

test('loading another world clears recent scenes and failed local edits',async()=>{
    const {app,state}=workbench();state.world_epoch='first';await app.fetchGameState();
    app.characterSaveStates.value[1]={status:'error',message:'failed'};app.recentSceneIds.value=[99,1];
    state.world_epoch='second';state.nodes=[{id:4,name:'新世界'}];state.current_node_id=4;
    await app.fetchGameState(true);
    assert.equal(JSON.stringify(app.recentSceneIds.value),'[4]');assert.equal(Object.keys(app.characterSaveStates.value).length,0);
});

test('a scene save error is scoped to the scene that failed',async()=>{
    const {app,state}=workbench();await app.fetchGameState();
    app.sceneSaveError.value='保存失败：旧场景';
    state.nodes.push({id:2,name:'下一场景'});app.storyNodes.value=state.nodes;
    await app.jumpToNode(2);assert.equal(app.sceneSaveError.value,'');
});

test('encyclopedia distinguishes same-name visibility and team sources',()=>{
    const {context}=workbench();vm.runInContext(fs.readFileSync(path.join(root,'frontend_encyclopedia.js'),'utf8'),context);
    const enc=context.createEncyclopedia({entityName:()=> '米拉',teamName:()=> '北岸队'});
    assert.equal(enc.scopeLabel('entity:abc'),'仅角色本人 · 米拉');
    assert.equal(enc.sourceLabel({page_key:'entity/abc/gm/team:8',kind:'entities',timeline_id:8}),'人物与实体档案 · 北岸队');
    assert.equal(enc.sourceLabel({page_key:'document/2',kind:'lore'}),'导入文档');
});

test('two active squads can edit and return without changing their activity',async()=>{
    const {app,tick}=workbench();
    app.currentNode.value={id:1,name:'车站',summary:'摘要',content:'正文'};
    app.timelines.value=[{id:1,status:'active'},{id:2,status:'active'}];
    assert.equal(app.showSplitView.value,true);
    await app.toggleEditMode();await tick();
    assert.equal(app.showSplitView.value,false);
    assert.equal(app.editData.value.content,'正文');
    await app.returnToSplitView();
    assert.equal(app.isEditMode.value,false);
    assert.equal(app.showSplitView.value,true);
    assert.equal(app.activeTimelines.value.length,2);
});

test('jump to main opens even the already selected scene and supports returning',async()=>{
    const {app}=workbench();
    app.storyNodes.value=[{id:1,name:'车站'},{id:2,name:'桥头'}];
    app.currentNode.value=app.storyNodes.value[0];
    app.timelines.value=[{status:'active'},{status:'active'}];
    await app.jumpToNode(1);
    assert.equal(app.showSplitView.value,false);
    await app.returnToSplitView();
    assert.equal(app.showSplitView.value,true);
    await app.jumpToNode(2);
    assert.equal(app.currentNode.value.id,2);
    assert.equal(app.showSplitView.value,false);
});

test('returning to squads preserves the existing unsaved scene guard',async()=>{
    const {app,tick}=workbench();
    app.currentNode.value={id:1,name:'车站',summary:'摘要',content:'正文'};
    app.timelines.value=[{status:'active'},{status:'active'}];
    await app.toggleEditMode();await tick();
    app.editData.value.content='尚未保存';
    const pending=app.returnToSplitView();await tick();
    assert.equal(app.showEditExit.value,true);
    app.cancelEditExit();await pending;
    assert.equal(app.isEditMode.value,true);
    assert.equal(app.showSplitView.value,false);
    assert.equal(app.editData.value.content,'尚未保存');
});

test('refresh uses the server save destination and clears it for an unsaved session',async()=>{
    const {app,state}=workbench();
    await app.fetchGameState(true);
    assert.equal(app.currentSaveFolder.value,'测试存档');
    state.current_save_folder='另一个存档';await app.fetchGameState(true);
    assert.equal(app.currentSaveFolder.value,'另一个存档');
    state.current_save_folder='';await app.fetchGameState(true);
    assert.equal(app.currentSaveFolder.value,'');
});

test('large and offset maps fit inside small canvases without a fixed zoom floor',()=>{
    const {ui}=workbench();
    const rooms=[{x:-300,y:-800,w:160,h:80},{x:1100,y:4200,w:240,h:120}];
    for(const [width,height] of [[365,194],[280,115],[700,210]]) {
        const view=ui.fitMapRooms(rooms,width,height);
        assert.ok(view.scale>0 && view.scale<0.3);
        for(const r of rooms) {
            assert.ok((r.x-view.x)*view.scale>=11.99);
            assert.ok((r.y-view.y)*view.scale>=11.99);
            assert.ok((r.x+r.w-view.x)*view.scale<=width-11.99);
            assert.ok((r.y+r.h-view.y)*view.scale<=height-11.99);
        }
    }
    assert.equal(ui.fitMapRooms([],365,194),null);
});

test('switching mobile floors refits only that floor, including an empty floor',async()=>{
    const {app,tick}=workbench();
    app.mapSvgW.value=365;app.mapSvgH.value=194;
    app.mapRooms.value=[{id:1,floor:1,x:0,y:0,w:100,h:80},{id:2,floor:2,x:2500,y:4000,w:200,h:120}];
    app.showMapModal.value=true;
    app.mapActiveFloor.value=2;await tick();await tick();
    assert.ok(app.mapViewX.value<2500 && app.mapViewX.value+365/app.mapScale.value>2700);
    assert.ok(app.mapViewY.value<4000 && app.mapViewY.value+194/app.mapScale.value>4120);
    app.mapActiveFloor.value=3;await tick();await tick();
    assert.equal(app.mapScale.value,1);
    assert.equal(app.mapViewX.value,0);
});

test('entity summaries render descriptions while preserving legacy plain text',()=>{
    const {ui}=workbench();
    assert.equal(ui.entitySummary('{"desc":"车站的向导","emotion":{"trust":50},"memory":[]}'),'车站的向导');
    assert.equal(ui.entitySummary({desc:'渡河者'}),'渡河者');
    assert.equal(ui.entitySummary('普通描述'),'普通描述');
    assert.equal(ui.entitySummary('{未闭合的旧描述'),'{未闭合的旧描述');
    assert.equal(ui.entitySummary('{"emotion":{"fear":2}}'),'暂无状态描述');
    assert.equal(ui.entitySummary(null),'暂无状态描述');
});

test('a room can be located at readable scale and the whole floor restored',()=>{
    const {app}=workbench();
    app.mapSvgW.value=365;app.mapSvgH.value=194;
    app.mapRooms.value=[{id:1,floor:1,x:0,y:0,w:160,h:80},{id:2,floor:1,x:0,y:4000,w:200,h:100}];
    app.mapFitFloor();
    const overviewScale=app.mapScale.value;
    assert.ok(overviewScale<0.3);
    app.mapFocusRoom(2);
    assert.equal(app.mapScale.value,1);
    assert.ok(app.mapViewY.value<4000 && app.mapViewY.value+194>4100);
    app.mapFitFloor();
    assert.equal(app.mapScale.value,overviewScale);
});

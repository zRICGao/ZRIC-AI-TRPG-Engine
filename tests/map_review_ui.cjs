/* Full UI → real review endpoint → expansion → real commit. Local fixture only. */
const {chromium}=require('playwright');
const assert=require('node:assert/strict');
(async()=>{
    const browser=await chromium.launch({headless:true,channel:process.env.PLAYWRIGHT_CHANNEL||'msedge'});
    try {
        const context=await browser.newContext({viewport:{width:1365,height:950},reducedMotion:'reduce'});
        await context.route(/https:\/\//,route=>route.abort());
        const base='http://127.0.0.1:8767';
        async function post(path,data){const r=await context.request.post(base+path,{data});assert(r.ok(),await r.text());return r.json();}
        async function state(){return (await context.request.get(base+'/api/map/rooms')).json();}
        const node=await post('/api/game/node',{name:'三楼大厅',summary:'入口',content:'队伍在三楼大厅寻找仓库。'});
        const pc=await post('/api/game/character',{name:'旅人',role:'PC'});
        const origin=await post('/api/map/rooms',{label:'大厅',floor:3,node_id:node.id});
        const existing=await post('/api/map/rooms',{label:'酒馆仓库',floor:3,aliases:['旧仓'],description:'存放青铜水车的旧仓库',x:240});
        const edge=await post('/api/map/edges',{from_id:origin.id,to_id:existing.id,discovered:false});
        await post('/api/map/move?room_id='+origin.id,{});
        const page=await context.newPage(),errors=[];
        page.on('pageerror',e=>errors.push(e.message));page.on('dialog',d=>d.dismiss());
        await page.goto(base);
        await page.getByRole('button',{name:'恢复当前会话'}).click();
        await page.waitForSelector('.workbench');
        await page.evaluate(()=>{window.vm=document.querySelector('#app').__vue_app__._container._vnode.component.proxy;
            vm.playerAction='辨认旧仓并进入';vm.actionType='action';vm.generateDynamicOptions();});
        const dialog=page.getByRole('dialog',{name:'核对地图变化'});await dialog.waitFor();
        const identity=dialog.getByRole('combobox',{name:'旧仓的处理方式'});
        const arrival=dialog.getByRole('combobox',{name:'旧仓是否进入'});
        assert.equal(await identity.inputValue(),'');assert.equal(await arrival.inputValue(),'');
        for(const width of [1365,390]){
            await page.setViewportSize({width,height:844});
            const box=await dialog.boundingBox();assert(box.x>=0&&box.x+box.width<=width+1);
            assert(await dialog.evaluate(el=>el.scrollWidth<=el.clientWidth+1));
            if(!process.env.SKIP_SCREENSHOTS)await page.screenshot({path:`tests/map-review-${width}.png`,fullPage:true});
        }
        await identity.selectOption('reveal:'+existing.id);await arrival.selectOption('enter');
        let retried=false;
        await page.route('**/api/ai/npc-reviews/*/resolve',route=>{
            if(!retried){retried=true;return route.fulfill({status:503,json:{message:'测试：暂时连接失败'}});}return route.continue();
        });
        await dialog.getByRole('button',{name:'应用选择并继续'}).click();
        await dialog.getByRole('alert').filter({hasText:'暂时连接失败'}).waitFor();
        assert.equal(await identity.inputValue(),'reveal:'+existing.id);assert.equal(await arrival.inputValue(),'enter');
        await dialog.getByRole('button',{name:'应用选择并继续'}).click();await dialog.waitFor({state:'hidden'});
        await page.waitForFunction(()=>!vm.isGeneratingOptions&&vm.currentNode.options.length>0);
        let map=await state();assert.equal(map.rooms.length,2);assert.equal(map.edges.find(e=>e.id===edge.id).discovered,0,'draft cannot reveal facts');
        const option=await page.evaluate(()=>vm.currentNode.options[0]);
        await page.evaluate(async option=>{await vm.jumpToNode(option.next_node_id,option.text);},option);
        map=await state();assert.equal(map.rooms.length,2);assert.equal(map.edges.find(e=>e.id===edge.id).discovered,1);
        assert.equal(map.rooms.find(r=>r.id===existing.id).state,'explored');
        const entities=(await (await context.request.get(base+'/api/world-entities')).json()).entities;
        assert.equal(entities.find(e=>e.uid===pc.entity_uid).room_id,existing.id);
        const replay=await post('/api/game/commit-scene',{node_id:option.next_node_id,operation_key:'replay'});
        assert.equal(replay.status,'already_applied');
        // The existing map editor exposes aliases and hidden passages without losing saved changes.
        await page.evaluate(()=>vm.openMapModal());
        await page.waitForFunction(()=>vm.mapRooms.length===2);
        await page.evaluate(id=>{vm.mapSelectedRoom={...vm.mapRooms.find(r=>r.id===id)};vm.mapSelectedEdge=null;},existing.id);
        assert.equal(await page.locator('#map-room-aliases').inputValue(),'旧仓');
        await page.locator('#map-room-aliases').fill('旧仓，水车仓库');await page.locator('#map-room-aliases').blur();
        await page.waitForFunction(()=>vm.mapRooms.some(r=>r.aliases.includes('水车仓库')));
        assert.deepEqual(errors,[]);
        console.log('PASS: desktop/mobile map review, explicit identity/arrival, network retry, real draft isolation, hidden passage reveal, commit/idempotency, party location and alias editor.');
    }finally{await browser.close();}
})().catch(e=>{console.error(e);process.exitCode=1;});

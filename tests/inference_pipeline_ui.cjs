/* Real UI handlers + isolated fixture server; gate expansion to inspect fact timing. */
const {chromium}=require('playwright');
const assert=require('node:assert/strict');
(async()=>{
    const base=process.env.TEST_BASE_URL || 'http://127.0.0.1:8766';
    const browser=await chromium.launch({headless:true,channel:process.env.PLAYWRIGHT_CHANNEL || 'msedge'});
    try {
        for(const width of [1365,390]) {
            const context=await browser.newContext({viewport:{width,height:900}});
            await context.route(/https:\/\//,r=>r.abort());
            const seed=await context.request.post(base+'/api/game/node',{data:{name:'庭院'+width,summary:'入口',content:'队伍在庭院观察。'}});
            assert(seed.ok(),await seed.text());
            const parent=(await seed.json()).id;
            const pc=await context.request.post(base+'/api/game/character',{data:{name:'旅客'+width,role:'PC'}});
            assert(pc.ok(),await pc.text());
            await context.request.post(base+'/api/player/state',{data:{current_scene_id:parent}});
            const page=await context.newPage(), errors=[], calls=[];
            page.on('pageerror',e=>errors.push(e.message));
            page.on('dialog',d=>d.dismiss());
            page.on('request',r=>{if(r.method()==='POST' && /\/(prepare-branch|expand-branch\/stream|commit-scene)$/.test(r.url())) calls.push(r.url().split('/api/')[1]);});
            await page.goto(base);
            await page.getByRole('button',{name:'恢复当前会话'}).click();
            await page.waitForSelector('.workbench');
            await page.evaluate(()=>{window.vm=document.querySelector('#app').__vue_app__._container._vnode.component.proxy;});
            await page.evaluate(async()=>{vm.playerAction='观察环境';vm.actionType='mixed';await vm.generateDynamicOptions();});
            const state=await (await context.request.get(base+'/api/game/state')).json();
            const draft=state.nodes.find(n=>n.is_draft && n.name==='钟楼线索');
            assert(draft,'summary draft exists');
            assert.equal(draft.expanded_content,'');
            assert.equal(calls.length,0,'summary must not prepare or pre-expand candidates');
            let release;
            const gate=new Promise(resolve=>{release=resolve;});
            await page.route('**/api/ai/expand-branch/stream',async r=>{await gate;await r.continue();});
            await page.evaluate(id=>{window.enterPromise=vm.jumpToNode(id,'继续观察');},draft.id);
            await page.waitForFunction(()=>vm.isExpandingBranch);
            assert.deepEqual(calls,['ai/prepare-branch','ai/expand-branch/stream']);
            const pending=await (await context.request.get(base+'/api/game/state')).json();
            assert(pending.nodes.find(n=>n.id===draft.id).is_draft,'stream wait has not committed');
            release();
            await page.evaluate(()=>window.enterPromise);
            assert.deepEqual(calls,['ai/prepare-branch','ai/expand-branch/stream','game/commit-scene']);
            const final=await (await context.request.get(base+'/api/game/state')).json();
            const chosen=final.nodes.find(n=>n.id===draft.id);
            assert(!chosen.is_draft,'complete stream automatically commits');
            assert.equal(chosen.expanded_content,'The guard notices your sword.');
            const alternatives=final.nodes.filter(n=>n.is_draft && n.id!==draft.id);
            assert(alternatives.every(n=>!n.expanded_content),'unselected branches have no prose');
            assert.deepEqual(errors,[]);
            console.log(`Inference selection/stream/commit passed at ${width}px`);
            await context.close();
        }
    } finally {await browser.close();}
})().catch(e=>{console.error(e);process.exit(1);});

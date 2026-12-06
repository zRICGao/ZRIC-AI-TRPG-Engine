/* Run against tests/serve_ui_fixture.py, which owns an isolated database. */
const {chromium} = require('playwright');
const assert = require('node:assert/strict');
const fs = require('node:fs');
(async () => {
    const browser = await chromium.launch({headless:true, channel:process.env.PLAYWRIGHT_CHANNEL || 'msedge'});
    try {
        const context = await browser.newContext({viewport:{width:1920,height:1080}, reducedMotion:'reduce'});
        const base='http://127.0.0.1:8766';
        const state=await (await context.request.get(base+'/api/game/state')).json();
        if (!state.nodes.length) {
            await context.request.post(base+'/api/game/node',{data:{name:'钟楼前厅',summary:'石墙与晨光之间的旅程。',
                content:'清晨的光从钟楼高窗斜落，照亮石阶上细密的灰尘。守卫收起怀表，向你点头。\n\n你停在一扇半掩的木门前，听见门内传来翻动书页的声响。'}});
            await context.request.post(base+'/api/game/character',{data:{name:'林舟',role:'PC'}});
        }
        const page=await context.newPage(), errors=[], bounds=[];
        page.on('pageerror',e=>errors.push(e.message));
        page.on('dialog',d=>d.dismiss());
        await page.route(/https:\/\//,r=>r.abort());
        await page.goto(base);
        await page.getByRole('button',{name:'恢复当前会话'}).click();
        await page.waitForFunction(()=>!document.querySelector('.launch-screen'));
        await page.evaluate(()=>{window.vm=document.querySelector('#app').__vue_app__._container._vnode.component.proxy;});
        for (const width of [1920,1365,900,390]) {
            await page.setViewportSize({width,height:1080});
            const layout=await page.locator('.workspace').evaluate(e=>{
                const rect=n=>{const r=n.getBoundingClientRect();return{x:r.x,y:r.y,width:r.width,height:r.height}};
                return {columns:[...e.children].map(rect), tools:rect(e.querySelector('.scene-tools')),
                    heading:rect(e.querySelector('.scene-heading h2')),prose:rect(e.querySelector('.scene-content')),
                    overflow:document.documentElement.scrollWidth>innerWidth};
            });
            bounds.push({width,...layout});
            assert(!layout.overflow,`overflow at ${width}`);
            if (width>800) {
                assert(layout.columns[1].width<=721);
                assert(layout.tools.y>=layout.heading.y+layout.heading.height);
                assert(layout.tools.y+layout.tools.height<=layout.prose.y);
                if (width===1920) assert(layout.columns[0].width>500 && layout.columns[2].width>500);
            } else {
                assert.equal(layout.columns[1].width,width);
            }
            if (width!==900) await page.screenshot({path:`.audit_tmp/workbench-after-${width}.png`});
        }
        await page.setViewportSize({width:1365,height:1080});
        await page.route('**/api/ai/dynamic-options',r=>r.fulfill({json:{status:'success',spawned_npc:{},new_options:[]}}));
        await page.evaluate(async()=>{vm.playerAction='向守卫问路';await vm.generateDynamicOptions();});
        assert.equal(await page.evaluate(()=>vm.npcToast),null,'draft responses cannot announce an NPC');
        let npc={};
        await page.route('**/api/ai/generate-npc',r=>r.fulfill({json:{status:'success',outcome:'created',npc}}));
        await page.evaluate(async()=>{await vm.generateNPC();});
        assert.equal(await page.evaluate(()=>vm.npcToast),null,'empty profiles cannot open a toast');
        npc={id:123,entity_uid:'test_visitor',name:'林浅',description:'戴着铜戒指的访客',hp:50,san:60};
        await page.evaluate(async()=>{await vm.generateNPC();});
        assert.equal(await page.evaluate(()=>vm.npcToast.name),'林浅');
        assert.equal(await page.evaluate(()=>vm.npcToast.backstory),'戴着铜戒指的访客');
        await page.evaluate(()=>{vm.npcToast=null;});
        await page.route('**/api/ai/expand-text',r=>r.fulfill({status:503,json:{status:'error',message:'测试服务暂不可用'}}));
        await page.getByRole('button',{name:'深入调查',exact:true}).click();
        await page.waitForFunction(()=>!vm.isGeneratingText && vm.requestError.includes('测试服务暂不可用'));
        await page.unroute('**/api/ai/expand-text');
        let investigation, sync;
        await page.route('**/api/ai/expand-text',r=>{investigation=r.request().postDataJSON();return r.fulfill({json:{status:'success',generated_text:'木门内，书页翻动的声音忽然停了。'}})});
        await page.route('**/api/player/state',r=>{sync=r.request().postDataJSON();return r.fulfill({json:{status:'success'}})});
        await page.getByRole('button',{name:'深入调查',exact:true}).click();
        await page.waitForFunction(()=>!vm.isGeneratingText && Object.keys(vm.aiGeneratedText).length>0);
        assert.equal(investigation.model,'apertus-70b');
        assert.equal(investigation.node_id,await page.evaluate(()=>vm.currentNode.id));
        assert.equal(sync.scene_ai_text,'木门内，书页翻动的声音忽然停了。');
        await page.evaluate(async()=>{await vm.fetchApiKeyStatus();vm.showApiKeyPanel=true;});
        assert(await page.getByRole('checkbox',{name:'启用向量化',exact:true}).isChecked());
        await page.getByRole('textbox',{name:'Reranker URL',exact:true}).waitFor();
        assert.equal(await page.getByRole('checkbox',{name:'启用检索重排',exact:true}).isChecked(),false,'fixture explicitly disables cloud calls');
        assert.deepEqual(errors,[]);
        fs.writeFileSync('.audit_tmp/workbench-ui-results.json',JSON.stringify({bounds,errors,
            checks:['desktop measure','mobile pane','empty NPC guard','committed profile','investigation success/error and sync','retrieval settings']},null,2));
        console.log('PASS: desktop/mobile bounds, empty NPC notifications, investigation errors/model/sync, retrieval controls.');
    } finally {await browser.close();}
})().catch(e=>{console.error(e);process.exitCode=1;});

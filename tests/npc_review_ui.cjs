/* Run against a fresh tests/serve_ui_fixture.py on port 8766. No real model calls. */
const {chromium} = require('playwright');
const assert = require('node:assert/strict');
(async () => {
    const browser = await chromium.launch({headless:true, channel:process.env.PLAYWRIGHT_CHANNEL || 'msedge'});
    try {
        const context = await browser.newContext({viewport:{width:1365,height:950}, reducedMotion:'reduce'});
        await context.route(/https:\/\//, route => route.abort());
        const page = await context.newPage(), errors = [];
        page.on('pageerror', error => errors.push(error.message));
        page.on('dialog', dialog => dialog.dismiss());
        const seed=await context.request.post('http://127.0.0.1:8766/api/game/node',
            {data:{name:'钟楼酒馆',summary:'入口',content:'队伍准备向老板问路。'}});
        assert(seed.ok(),await seed.text());
        await page.goto('http://127.0.0.1:8766');
        await page.getByRole('button',{name:'恢复当前会话'}).click();
        await page.waitForSelector('.workbench');
        await page.evaluate(() => {window.vm=document.querySelector('#app').__vue_app__._container._vnode.component.proxy;});
        const review = {status:'review_required',review_id:'fixture',message:'人物可能已经登记，请核对身份与新增必要性。',
            entries:[{key:'0:visitor',branch:0,ref:'visitor',name:'老王',description:'酒馆里戴铜戒指的老板。',
                reason:'可能是已登记的王老板；目前没有证据说明是另一人。',decision:'unknown',
                candidates:[{entity_uid:'existing',name:'王老板',location:'钟楼酒馆',status:'active',aliases:['老王'],description:'经营酒馆，曾为队伍指路。'}]}]};
        await page.route('**/api/ai/dynamic-options', route => route.fulfill({json:review}));
        const attempts=[];
        await page.route('**/api/ai/npc-reviews/fixture/resolve', route => {
            attempts.push(route.request().postDataJSON());
            return attempts.length === 1 ? route.fulfill({status:503,json:{message:'测试：模型服务暂时不可用'}}) :
                route.fulfill({json:{status:'success',new_options:[],spawned_npc:null,stat_changes:[]}});
        });
        await page.evaluate(() => {vm.playerAction='向酒馆老板问路'; vm.actionType='mixed'; vm.generateDynamicOptions();});
        const dialog = page.getByRole('dialog',{name:'核对登场人物'});
        await dialog.waitFor();
        assert.equal(await dialog.getByRole('combobox').inputValue(),'');
        await dialog.getByRole('button',{name:'应用选择并继续'}).click();
        assert.equal(attempts.length,0,'unknown choice must not be preselected');
        await page.keyboard.press('Tab');
        assert(await dialog.evaluate(el=>el.contains(document.activeElement)),'focus remains inside dialog');
        for (const width of [1365,390]) {
            await page.setViewportSize({width,height:844});
            const bounds=await dialog.boundingBox();
            assert(bounds.x>=0 && bounds.x+bounds.width<=width+1,'dialog stays inside viewport');
            assert(await dialog.evaluate(el=>el.scrollWidth<=el.clientWidth+1),'no horizontal overflow');
            if (!process.env.SKIP_SCREENSHOTS) await page.screenshot({path:`tests/npc-review-${width}.png`,fullPage:true});
        }
        await dialog.getByRole('combobox').selectOption('reuse:existing');
        await dialog.getByRole('button',{name:'应用选择并继续'}).click();
        await dialog.getByRole('alert').filter({hasText:'暂时不可用'}).waitFor();
        assert.equal(await dialog.getByRole('combobox').inputValue(),'reuse:existing');
        await dialog.getByRole('button',{name:'应用选择并继续'}).click();
        await dialog.waitFor({state:'hidden'});
        assert.equal(attempts[0].operation_key,attempts[1].operation_key,'network retry keeps its operation key');
        assert.deepEqual(attempts[1].choices,{'0:visitor':'reuse:existing'});
        // Bulk additions can be declined or confirmed, and Escape never confirms.
        await page.evaluate(() => {window.bulkResult=null; WorldNPCReview.confirmAdditions([
            {name:'林舟',reason:'参与交涉的向导'}, {name:'陈青',reason:'持有线索的商人'}, {name:'何远',reason:'护送队伍的守卫'}
        ]).then(value=>window.bulkResult=value);});
        await page.getByRole('dialog',{name:'确认新增 3 名角色'}).waitFor();
        await page.keyboard.press('Escape');
        assert.equal(await page.evaluate(()=>window.bulkResult),false);
        await page.evaluate(() => {window.bulkResult=null; WorldNPCReview.confirmAdditions([
            {name:'林舟',reason:'向导'}, {name:'陈青',reason:'商人'}, {name:'何远',reason:'守卫'}
        ]).then(value=>window.bulkResult=value);});
        await page.getByRole('button',{name:'确认这些新增人物'}).click();
        assert.equal(await page.evaluate(()=>window.bulkResult),true);
        // The same UI must work while the squad's existing Vue dialog is open.
        await page.evaluate(data => {vm.showTlDynamicModal=true; window.reviewCancelled=null;
            WorldNPCReview.handle(data).then(value=>window.reviewCancelled=value);},review);
        await dialog.waitFor();
        await dialog.getByRole('combobox').selectOption('omit');
        const focused=await page.evaluate(()=>document.activeElement.tagName);
        await page.keyboard.press('Tab');
        assert(await dialog.evaluate(el=>el.contains(document.activeElement)),'nested review keeps focus');
        assert.notEqual(await page.evaluate(()=>document.activeElement.tagName),focused,'Tab advances within native dialog');
        await page.keyboard.press('Escape');
        await dialog.waitFor({state:'hidden'});
        assert.equal(await page.evaluate(()=>vm.showTlDynamicModal),true,'Escape does not close underlying squad dialog');
        assert.equal(await page.evaluate(()=>window.reviewCancelled.status),'cancelled');
        assert.deepEqual(errors,[]);
        console.log('PASS: desktop/mobile review, explicit choices, retry identity, focus, nested squad dialog, bulk confirmation and cancellation.');
    } finally {await browser.close();}
})().catch(error=>{console.error(error);process.exitCode=1;});

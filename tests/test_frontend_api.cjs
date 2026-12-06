const {test} = require('node:test');
const assert = require('node:assert/strict');
const vm = require('node:vm');
const fs = require('node:fs');
const path = require('node:path');

function api(response) {
    const context = {window: {}, location: {protocol: 'http:', origin: 'http://localhost'},
        fetch: async () => response};
    vm.runInNewContext(fs.readFileSync(path.join(__dirname, '../frontend_api.js'), 'utf8'), context);
    return context.window.WorldAPI;
}

test('plain-text Internal Server Error reports HTTP failure, not JSON parsing failure', async () => {
    await assert.rejects(api(new Response('Internal Server Error', {status: 500})).json('/api/game/commit-scene', {}),
        error => /500/.test(error.message) && !/Unexpected token/.test(error.message));
});

test('JSON success and domain error messages are preserved', async () => {
    const result = await api(Response.json({status: 'success', event_id: 7})).json('/api/game/commit-scene', {});
    assert.equal(result.event_id, 7);
    await assert.rejects(api(Response.json({status: 'error', message: '实体引用不存在：主角名'}, {status: 422}))
        .json('/api/game/commit-scene', {}), /实体引用不存在：主角名/);
});

test('legacy requests reject HTTP and domain failures before editors report success', async () => {
    await assert.rejects(api(Response.json({detail:'Save rejected'}, {status:422}))
        .checkedRequest('/api/game/worldview', {method:'PUT'}), /Save rejected/);
    await assert.rejects(api(Response.json({status:'error', message:'Stale world'}))
        .checkedRequest('/api/map/move', {method:'POST'}), /Stale world/);
    const response = await api(Response.json({status:'success', id:42})).checkedRequest('/api/game/node');
    assert.equal((await response.json()).id, 42, 'validation must leave the response readable');
});

test('null JSON yields a readable error instead of a property-access exception', async () => {
    await assert.rejects(api(Response.json(null)).json('/api/game/state'), /JSON/);
});

test('bodyless JSON requests preserve an explicit HTTP method', async () => {
    let received;
    const context = {window:{}, location:{protocol:'http:',origin:'http://localhost'},
        fetch:async (url, options) => { received={url, options}; return Response.json({status:'success'}); }};
    vm.runInNewContext(fs.readFileSync(path.join(__dirname, '../frontend_api.js'), 'utf8'), context);
    await context.window.WorldAPI.json('/api/item/1', undefined, 'DELETE');
    assert.equal(received.options.method, 'DELETE');
    await context.window.WorldAPI.json('/api/item/reset', undefined, 'POST');
    assert.equal(received.options.method, 'POST');
});

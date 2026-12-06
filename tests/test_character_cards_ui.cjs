const test = require('node:test');
const assert = require('node:assert/strict');
const vm = require('node:vm');
const fs = require('node:fs');
const path = require('node:path');

function appWithDelayedSave() {
  let definition, complete;
  const pending = new Promise(resolve => { complete = resolve; });
  vm.runInNewContext(fs.readFileSync(path.join(__dirname,'../character_cards.js'),'utf8'), {
    Vue:{createApp(value){definition=value;return {mount(){}};}},
    WorldAPI:{operationKey:()=> 'request-1',json:()=>pending},
    window:{confirm:()=>true}, console, setTimeout
  });
  const app=definition.data();
  for(const [key,method] of Object.entries(definition.methods))app[key]=method.bind(app);
  for(const [key,get] of Object.entries(definition.computed))Object.defineProperty(app,key,{get:get.bind(app)});
  app.refresh=async()=>{};
  app.editor={id:'a',name:'A',revision:1};app.form.core='submitted';app.dirty=true;
  return {app,complete:()=>complete({card:{id:'a',name:'A',revision:2,profile:{core:'submitted'}}})};
}

test('pending save cannot switch cards, tabs, or create a replacement editor',async()=>{
  const {app,complete}=appWithDelayedSave();
  const save=app.save();assert.equal(app.working,true);
  app.newCard();app.switchTab('world');app.duplicate();
  assert.equal(app.editor.id,'a');assert.equal(app.tab,'library');
  complete();await save;
  assert.equal(app.editor.revision,2);assert.equal(app.dirty,false);
});

test('an edit arriving after the submission snapshot remains unsaved',async()=>{
  const {app,complete}=appWithDelayedSave();
  const save=app.save();
  app.form.core='typed during save';
  complete();await save;
  assert.equal(app.form.core,'typed during save');
  assert.equal(app.editor.revision,2);assert.equal(app.dirty,true);
});

test('a late response never replaces a different editor',async()=>{
  const {app,complete}=appWithDelayedSave();
  const save=app.save();
  app.editor={name:'B'};app.form.core='B content';
  complete();await save;
  assert.equal(app.editor.name,'B');assert.equal(app.form.core,'B content');assert.equal(app.dirty,true);
});

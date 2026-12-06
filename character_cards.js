/* Local card authoring; all durable writes use server revisions and operation keys. */
(() => {
  const fields = [
    {key:'background',label:'人物背景',help:'身份、经历与外貌。提及的人物和地点不会自动登记。',placeholder:'例如：曾在港口担任医生，后来搬到内城。'},
    {key:'core',label:'性格内核',help:'珍视什么、害怕什么，以及不会轻易跨越的底线。',placeholder:'例如：愿意救助陌生人，但不愿为此暴露家人。'},
    {key:'style',label:'行事风格',help:'表达方式、处理冲突的习惯与行动倾向。',placeholder:'例如：先听完对方的话；面对威胁时会寻找退路。'},
    {key:'past_memories',label:'既往记忆',help:'这是角色自述和背景，不代表当前世界已经确认的事实。',placeholder:'例如：他相信旧友曾背叛自己，但从未听过对方的解释。'},
    {key:'relationships',label:'关系背景',help:'写下牵挂、信任和亏欠。跨剧本不会保留旧世界的身份绑定。',placeholder:'例如：一直惦记着失散的妹妹。'},
    {key:'daily_life',label:'日常习惯',help:'这些习惯帮助描写人物，本期不会自动安排移动或后台事件。',placeholder:'例如：傍晚整理药柜，遇到病人时会推迟关门。'},
    {key:'goals',label:'当前目标',help:'角色近期希望完成的事情。',placeholder:'例如：找到能治疗旧伤的药材。'},
    {key:'notes',label:'补充设定',help:'其他希望角色表现出来的内容。',placeholder:'按需要补充。'},
    {key:'gm_notes',label:'DM 私有备注',help:'仅在本机编辑器显示，不发送给 NPC 或剧情生成；分享时注意是否包含此项。',placeholder:'记录主持提示或暂不公开的想法。'}
  ];
  const blank = () => ({...Object.fromEntries(fields.map(f=>[f.key,''])),custom:[]});
  const clone = value => JSON.parse(JSON.stringify(value));
  const keys = new Map();
  async function send(path, body, method='POST') {
    const signature = JSON.stringify([path,body,method]);
    if (!keys.has(signature)) keys.set(signature,WorldAPI.operationKey());
    const result = await WorldAPI.json(path,{...body,operation_key:keys.get(signature)},method);
    keys.delete(signature); return result;
  }
  Vue.createApp({
    data:()=>({fields,tab:'library',search:'',cards:[],libraryExpanded:false,world:{characters:[],teams:[],candidates:[],busy:false},editor:null,form:blank(),dirty:false,working:false,error:'',message:'',dialogError:'',importPreview:false,showEffective:false,admission:{name:'',role:'NPC',team:''},growth:{name:'',fields:[],memory_ids:[],relation_ids:[]},cancelTeam:'main'}),
    computed:{
      editingWorld(){return this.tab==='world'&&!!this.editor?.entity_uid;},
      selectedKey(){return this.editingWorld?this.editor?.entity_uid:this.editor?.id;},
      visibleItems(){return (this.tab==='library'?this.cards:this.world.characters).filter(i=>i.name.toLowerCase().includes(this.search.toLowerCase()));},
      currentCharacter(){return this.world.characters.find(c=>c.entity_uid===this.editor?.entity_uid);},
      instances(){return this.world.characters.filter(c=>c.source_card_id===this.editor?.id);}
    },
    methods:{
      leave(){return !this.dirty||window.confirm('有尚未保存的编辑。放弃这些编辑并继续吗？');},
      async task(action){
        if(this.working)return;
        this.working=true;this.error='';this.dialogError='';this.message='';
        try{await action();}catch(e){this.error=e.message;this.dialogError=e.message;}
        finally{this.working=false;}
      },
      async loadWorld(){this.world=await WorldAPI.json('/api/characters/profiles');},
      async refresh(){
        try{const [library]=await Promise.all([WorldAPI.json('/api/character-cards'),this.loadWorld()]);this.cards=library.cards;}
        catch(e){this.error=e.message;}
      },
      switchTab(tab){if(this.working||!this.leave())return;this.tab=tab;this.editor=null;this.dirty=false;this.search='';this.error='';this.message='';},
      newCard(){if(this.working||!this.leave())return;this.tab='library';this.editor={name:'',revision:null};this.form=blank();this.dirty=false;this.importPreview=false;this.error='';this.message='';this.libraryExpanded=false;},
      async select(item){
        if(this.working||!this.leave())return;
        await this.task(async()=>{
          const value=this.tab==='library'?clone(item):await WorldAPI.json(`/api/characters/${item.entity_uid}/profile`);
          this.editor=value;this.form=clone(value.draft?.profile||value.profile||blank());this.form.custom||=[];
          this.dirty=false;this.importPreview=false;this.showEffective=false;this.libraryExpanded=false;
        });
      },
      async save(){await this.task(async()=>{
        const target=this.editor, submitted=clone(this.form), name=target.name, inWorld=this.editingWorld;
        const signature=JSON.stringify([name,submitted]);
        let saved;
        if(inWorld){
          const result=await WorldAPI.json(`/api/characters/${target.entity_uid}/profile`,{profile:submitted,expected_revision:target.revision,expected_draft_revision:target.draft?.revision||0},'PUT');
          saved={...target,draft:{profile:submitted,revision:result.draft_revision,base_revision:target.revision}};
          this.message='修改已暂存。当前设定不变，完成当前轮后可应用。';
        }else{
          const path=target.id?`/api/character-cards/${target.id}`:'/api/character-cards';
          const result=await send(path,{name:name||'未命名角色',profile:submitted,expected_revision:target.revision},target.id?'PUT':'POST');
          saved=result.card;this.message='角色卡已保存。';
        }
        if(this.editor===target){
          const unchanged=signature===JSON.stringify([this.editor.name,this.form]);
          this.editor={...saved,name:unchanged?saved.name:this.editor.name};
          this.dirty=!unchanged;this.importPreview=false;
          if(!unchanged)this.message='提交的版本已保存；之后的编辑仍未保存。';
        }
        await this.refresh();
      });},
      duplicate(){if(this.working)return;const name=this.editor.name;this.editor={name:name+' · 副本'};this.form=clone(this.form);this.dirty=true;this.message='副本尚未保存。修改后点击“保存角色卡”。';},
      async remove(){if(!window.confirm(`删除模板“${this.editor.name}”？已入场角色和经历会保留。`))return;await this.task(async()=>{
        await send(`/api/character-cards/${this.editor.id}`,{expected_revision:this.editor.revision},'DELETE');this.editor=null;await this.refresh();this.message='模板已删除，局内角色不受影响。';
      });},
      async download(){await this.task(async()=>{
        const data=await WorldAPI.json(`/api/character-cards/${this.editor.id}/export`);
        const url=URL.createObjectURL(new Blob([JSON.stringify(data,null,2)],{type:'application/json;charset=utf-8'}));
        const link=document.createElement('a');link.href=url;link.download=this.editor.name.replace(/[<>:"/\\|?*]/g,'_')+'.character.json';link.click();setTimeout(()=>URL.revokeObjectURL(url),1000);
        this.message='角色卡已导出。文件包含你填写的模块，请留意 DM 备注。';
      });},
      async importFile(event){
        const file=event.target.files[0];event.target.value='';if(!file||!this.leave())return;
        await this.task(async()=>{
          if(file.size>1_000_000)throw new Error('文件超过 1 MB，请选择角色卡 JSON 文件。');
          let document;try{document=JSON.parse(await file.text());}catch{throw new Error('文件不是有效的 JSON，尚未导入任何内容。');}
          const result=await send('/api/character-cards/import',{document,preview:true});
          this.tab='library';this.editor={name:result.preview.name};this.form={...blank(),...result.preview.profile};this.importPreview=true;this.dirty=true;
          this.message='请检查导入内容。确认保存后会创建新卡，不会覆盖同名角色。';
        });
      },
      async openAdmission(){
        if(this.working)return;
        await this.task(async()=>{await this.loadWorld();this.admission={name:this.editor.name,role:'NPC',team:''};});
        if(!this.error){await this.$nextTick();this.$refs.admissionButton.focus();this.$refs.admitDialog.showModal();}
      },
      async admit(){await this.task(async()=>{
        await this.loadWorld();
        const result=await send(`/api/character-cards/${this.editor.id}/instantiate`,{card_revision:this.editor.revision,name:this.admission.name,role:this.admission.role,timeline_id:this.admission.team?Number(this.admission.team):null,expected_token:this.world.world_token});
        this.$refs.admitDialog.close();await this.refresh();this.tab='world';this.editor=await WorldAPI.json(`/api/characters/${result.entity_uid}/profile`);this.form=clone(this.editor.profile);this.dirty=false;this.message='角色已入场。地图未绑定，仍可正常参与文字互动。';
      });},
      async apply(){await this.task(async()=>{
        await this.loadWorld();const uid=this.editor.entity_uid;
        await send(`/api/characters/${uid}/profile/apply`,{expected_revision:this.editor.revision,expected_draft_revision:this.editor.draft.revision,expected_token:this.world.world_token});
        this.editor=await WorldAPI.json(`/api/characters/${uid}/profile`);this.form=clone(this.editor.profile);await this.refresh();this.message='新设定已生效，下次推演和对话会使用这一版本。';
      });},
      async discard(){if(!this.leave()||!window.confirm('丢弃待应用修改？当前生效设定和已经发生的经历会保留。'))return;await this.task(async()=>{
        await WorldAPI.json(`/api/characters/${this.editor.entity_uid}/profile`,{expected_draft_revision:this.editor.draft.revision},'DELETE');
        this.editor=await WorldAPI.json(`/api/characters/${this.editor.entity_uid}/profile`);this.form=clone(this.editor.profile);this.dirty=false;await this.refresh();this.message='待应用修改已丢弃。';
      });},
      async presence(){await this.task(async()=>{
        await this.loadWorld();const status=this.currentCharacter?.status==='benched'?'active':'benched';
        await send(`/api/characters/${this.editor.entity_uid}/presence`,{status,expected_token:this.world.world_token});await this.refresh();this.message=status==='active'?'角色已重新登场，原有经历已保留。':'角色已暂时离场，经历仍随剧本保存。';
      });},
      async openGrowth(){
        if(this.working)return;
        await this.task(async()=>{
          this.editor=await WorldAPI.json(`/api/characters/${this.editor.entity_uid}/profile`);
          this.growth={name:this.editor.name+' · 成长副本',fields:[...fields.filter(f=>f.key!=='gm_notes').map(f=>f.key),'custom'],memory_ids:[],relation_ids:[]};
        });
        if(!this.error){await this.$nextTick();this.$refs.growthButton.focus();this.$refs.growthDialog.showModal();}
      },
      async exportGrowth(){await this.task(async()=>{
        const result=await send(`/api/characters/${this.editor.entity_uid}/export-card`,{...this.growth,expected_revision:this.editor.revision});
        this.$refs.growthDialog.close();this.tab='library';this.editor=result.card;this.form=clone(result.card.profile);this.dirty=false;await this.refresh();this.message='成长副本已保存为新卡，原卡未改变。';
      });},
      async cancelRound(){if(!window.confirm('取消所选队伍本轮尚未确认的候选？生成的文字会保留，结果不会成为事实。'))return;await this.task(async()=>{
        await this.loadWorld();await send('/api/ai/candidates/cancel',{timeline_id:this.cancelTeam==='main'?null:Number(this.cancelTeam),node_ids:[],expected_token:this.world.world_token});await this.refresh();this.message='本轮候选已取消，原文保留。正在进行的 NPC 私聊会自行完成。';
      });}
    },
    mounted(){
      this.refresh();
      this.sync=WorldSync.start({canApply:()=>!this.dirty&&!this.working,onChange:()=>this.refresh()});
      this.unload=e=>{if(this.dirty){e.preventDefault();e.returnValue='';}};window.addEventListener('beforeunload',this.unload);
    },
    beforeUnmount(){this.sync?.stop();window.removeEventListener('beforeunload',this.unload);}
  }).mount('#character-cards');
})();

/* Map selection is an intent. All facts still pass through the existing services. */
const mapInteractionDrafts = Vue.reactive({});
window.MapInteractions = {
    props: ['entity', 'room', 'entities', 'rooms', 'teams', 'onGenerated', 'onRefresh', 'onChoose'],
    emits: ['select-entity', 'select-room', 'review', 'busy'],
    setup(props, {emit}) {
        const {ref, computed, watch} = Vue;
        const team = ref(null), actor = ref(null), ctx = ref(null), loading = ref(false);
        const error = ref(''), sending = ref(false), reply = ref(''), mode = ref('talk');
        const logs = ref([]), cursor = ref(null), keys = new Map();
        let version = 0;
        watch(sending, value => emit('busy', value));
        const channel = computed(() => JSON.stringify([ctx.value?.world_epoch, team.value, actor.value, props.entity?.uid || 'room:' + props.room?.id, mode.value]));
        const text = computed({get: () => mapInteractionDrafts[channel.value] || '', set: value => {mapInteractionDrafts[channel.value] = value;}});
        const query = () => {
            const p = new URLSearchParams();
            if (team.value !== null) p.set('timeline_id', team.value);
            if (actor.value) p.set('actor_uid', actor.value);
            if (props.entity?.uid) p.set('target_uid', props.entity.uid);
            else if (props.room?.id) p.set('target_room_id', props.room.id);
            return p;
        };
        const history = async (more = false, generation = version) => {
            if (!props.entity || props.entity.entity_type !== 'npc') {logs.value = []; return;}
            const p = new URLSearchParams({entity_uid: props.entity.uid});
            if (team.value !== null) p.set('timeline_id', team.value);
            if (actor.value) p.set('speaker_uid', actor.value);
            if (more && cursor.value) p.set('before_id', cursor.value);
            const data = await WorldAPI.json('/api/ai/npc-chat/history?' + p);
            if (generation !== version) return;
            logs.value = more ? [...data.logs, ...logs.value] : data.logs;
            cursor.value = data.next_cursor;
        };
        const refresh = async () => {
            const generation = ++version;
            loading.value = true; error.value = '';
            try {
                const data = await WorldAPI.json('/api/interactions/context?' + query());
                if (generation !== version) return;
                ctx.value = data;
                await history(false, generation);
            } catch (e) {if (generation === version) {ctx.value = null; error.value = e.message;}}
            finally {if (generation === version) loading.value = false;}
        };
        watch(() => [props.entity?.uid, props.room?.id, team.value, actor.value], () => {
            reply.value = ''; logs.value = []; ctx.value = null; refresh();
        }, {immediate: true});
        const changeTeam = () => {actor.value = null;};
        const intent = action => ({action, actor_uid: actor.value, target_uid: props.entity?.uid || null,
            target_room_id: props.entity ? null : props.room?.id, expected_token: ctx.value.world_token});
        const send = async action => {
            if (sending.value || !ctx.value?.operations[action]?.enabled || (action !== 'move' && !text.value.trim())) return;
            const target = ctx.value.target, savedText = text.value, savedChannel = channel.value;
            const payload = intent(action), timeline = team.value, node = ctx.value.current_node_id;
            const actionText = action === 'move' ? `队伍沿已登记通道前往${target.kind === 'entity' ? target.location : target.name}。` : savedText;
            const signature = JSON.stringify([savedChannel, action, actionText, action === 'talk' ? null : ctx.value.world_token]);
            if (!keys.has(signature)) keys.set(signature, WorldAPI.operationKey());
            sending.value = true; error.value = ''; reply.value = '';
            try {
                if (action === 'talk') {
                    await WorldAPI.stream('/api/ai/npc-chat/stream', {entity_uid: target.entity_uid, timeline_id: timeline,
                        speaker_uid: actor.value, player_message: savedText, operation_key: keys.get(signature), interaction: payload}, value => {reply.value = value;});
                    if (mapInteractionDrafts[savedChannel] === savedText) delete mapInteractionDrafts[savedChannel];
                    reply.value = '';
                    await props.onRefresh();
                    await refresh();
                } else {
                    const data = await WorldAPI.decide({current_node_id: node, timeline_id: timeline, player_action: actionText,
                        action_type: 'mixed', interaction: payload, operation_key: keys.get(signature)});
                    if (data.status !== 'success') throw new Error(data.message || '推演尚未完成，输入已保留');
                    await props.onGenerated({timeline_id: timeline, node_id: node, target_name: target.name, data});
                    await refresh();
                }
                keys.delete(signature);
            } catch (e) {error.value = e.message; await history().catch(() => {});}
            finally {sending.value = false;}
        };
        const cancel = async () => {
            if (!ctx.value || sending.value) return;
            sending.value = true; error.value = '';
            try {
                await WorldAPI.json('/api/ai/candidates/cancel', {timeline_id: team.value, expected_token: ctx.value.world_token, operation_key: WorldAPI.operationKey()});
                keys.clear();
                await props.onRefresh(); await refresh();
            } catch (e) {error.value = e.message;}
            finally {sending.value = false;}
        };
        const choose = (name, value) => {if (!sending.value) emit(name, value);};
        const chooseCandidate = async node => {
            if (sending.value) return;
            sending.value = true; error.value = '';
            try {await props.onChoose(team.value, node); await refresh();}
            catch (e) {error.value = e.message;}
            finally {sending.value = false;}
        };
        return {team, actor, ctx, loading, error, sending, reply, mode, text, logs, cursor, refresh, history, changeTeam, send, cancel, choose, chooseCandidate};
    },
    template: `
    <section class="map-interactions" aria-label="地图互动" :aria-busy="sending">
      <div class="interaction-selectors">
      <label>当前队伍<select class="inp" v-model="team" @change="changeTeam" :disabled="sending"><option :value="null">主队</option><option v-for="t in teams.filter(t=>t.status==='active')" :key="t.id" :value="t.id">{{t.label}}</option></select></label>
      <label>发言角色<select class="inp" v-model="actor" :disabled="sending || loading"><option :value="null">队伍发言</option><option v-for="p in ctx?.speakers || []" :key="p.entity_uid" :value="p.entity_uid">{{p.name}}</option></select></label>
      </div>
      <p class="interaction-meta">队伍位置：{{ctx?.origin?.label || '位置未确定'}}</p>
      <p v-if="loading" role="status">正在读取互动对象…</p>
      <div v-if="error" class="interaction-error" role="alert">{{error}}<button class="btn btn-sm btn-ghost" @click="refresh" :disabled="sending">刷新目标与记录</button></div>
      <div v-if="ctx?.candidates.length" class="interaction-candidates" aria-label="本队待确认候选">
        <p>本队待确认候选</p>
        <button v-for="candidate in ctx.candidates" :key="candidate.node_id" class="btn" @click="chooseCandidate(candidate.node_id)" :disabled="sending || loading">{{candidate.name}} · 查看结果</button>
        <button class="btn btn-ghost" @click="cancel" :disabled="sending">取消本队当前轮</button>
      </div>
      <template v-if="ctx?.target">
        <h3>{{ctx.target.name}}</h3>
        <p class="interaction-meta">{{ctx.target.present ? (ctx.target.location || (ctx.target.kind==='room' ? '地点' : '位置未确定')) : '已离场'}}<span v-if="ctx.target.kind==='entity' && ctx.target.present"> · {{ctx.relationship==='same' ? '同一地点' : ctx.relationship==='elsewhere' ? '位于其他地点' : '空间未确认'}}</span></p>
        <p class="interaction-description">{{ctx.target.description || '暂无公开背景资料。'}}</p>
        <div v-if="ctx.target.kind==='room' && entities.some(e=>e.room_id===ctx.target.room_id && e.present && ['pc','npc'].includes(e.entity_type))" class="interaction-people" aria-label="此地点的人物">
          <p>此地点的人物</p>
          <button v-for="person in entities.filter(e=>e.room_id===ctx.target.room_id && e.present && ['pc','npc'].includes(e.entity_type))" :key="person.uid" class="btn" @click="choose('select-entity',person)" :disabled="sending">{{person.name}}<span class="interaction-meta">{{person.entity_type==='pc' ? '玩家角色' : 'NPC'}}</span></button>
        </div>
        <p v-if="ctx.busy" class="interaction-notice" role="status">已有生成任务或待确认候选。可以继续填写，提交或取消当前轮后再发送。</p>
        <div class="interaction-buttons" v-if="ctx.target.entity_type==='npc'">
          <button class="btn btn-sm" :aria-pressed="mode==='talk'" @click="mode='talk'" :disabled="sending">交谈</button>
          <button class="btn btn-sm" :aria-pressed="mode==='action'" @click="mode='action'" :disabled="sending">发起行动</button>
        </div>
        <template v-if="ctx.target.entity_type==='npc' && mode==='talk'">
          <p v-if="ctx.relationship==='unknown'" class="interaction-notice">文字会话：尚未确认双方位置，不代表已经见面。</p>
          <div class="interaction-chat" role="log" aria-label="会话记录" tabindex="0">
            <button v-if="cursor" class="btn btn-sm btn-ghost" @click="history(true)">查看更早记录</button>
            <p v-if="!logs.length">还没有这个发言者的会话记录。</p>
            <article v-for="l in logs" :key="l.id"><b>{{l.sender==='npc' ? ctx.target.name : (l.speaker_name || '队伍发言')}}</b><span v-if="l.status!=='done'" class="interaction-meta"> · {{l.status==='failed' ? '未完成，可重试' : '等待回复'}}</span><p>{{l.message}}</p></article>
            <article v-if="reply"><b>{{ctx.target.name}} · 尚未保存</b><p>{{reply}}</p></article>
          </div>
        </template>
        <label v-if="ctx.target.kind==='entity'">{{mode==='talk' && ctx.target.entity_type==='npc' ? '说些什么' : '行动意图'}}<textarea class="inp" v-model="text" rows="3" :disabled="sending" placeholder="输入会保留，失败后可继续修改。"></textarea></label>
        <template v-if="ctx.target.kind==='entity'">
          <button v-if="ctx.target.entity_type==='npc' && mode==='talk'" class="btn btn-primary" @click="send('talk')" :disabled="sending || loading || !text.trim() || !ctx.operations.talk.enabled">{{sending ? '正在回复…' : '发送交谈'}}</button>
          <button v-else class="btn btn-primary" @click="send('action')" :disabled="sending || loading || !text.trim() || !ctx.operations.action.enabled">{{sending ? '正在推演…' : '推演行动'}}</button>
          <p class="interaction-meta">{{ctx.operations[mode==='talk' && ctx.target.entity_type==='npc' ? 'talk' : 'action'].reason || '普通交谈记录对话；赠送、交易等变化须在行动推演后确认。'}}</p>
        </template>
        <button class="btn" @click="send('move')" :disabled="sending || loading || !ctx.operations.move.enabled">{{sending ? '请等待当前互动…' : ctx.target.kind==='entity' ? '前往其所在地点' : '前往此地点'}}</button>
        <p class="interaction-meta">{{ctx.operations.move.reason || '沿相邻通道推演，确认结果后队伍才会移动。'}}</p>
      </template>
      <p v-else-if="!loading">点选地图上的人物或地点，开始查看、交谈或行动。</p>
      <details class="interaction-list"><summary>人物与地点列表</summary>
        <button v-for="r in rooms" :key="'r'+r.id" class="plain-action" @click="choose('select-room',r)" :disabled="sending">{{r.label}}<span>地点</span></button>
        <button v-for="e in entities.filter(e=>e.room_id && ['pc','npc'].includes(e.entity_type))" :key="e.uid" class="plain-action" @click="choose('select-entity',e)" :disabled="sending">{{e.name}}<span>{{e.location}}</span></button>
      </details>
      <details class="interaction-list"><summary>位置未确定（{{entities.filter(e=>!e.room_id && ['pc','npc'].includes(e.entity_type)).length}}）</summary>
        <button v-for="e in entities.filter(e=>!e.room_id && ['pc','npc'].includes(e.entity_type))" :key="e.uid" class="plain-action" @click="choose('select-entity',e)" :disabled="sending">{{e.name}}<span>{{e.present ? '未定位' : '已离场'}}</span></button>
      </details>
    </section>`
};

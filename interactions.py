"""Location-level interaction intents over the existing chat and candidate engines."""
import json
import hashlib
import time
from typing import Literal

from fastapi import APIRouter, Depends, HTTPException, Request
from pydantic import BaseModel, ConfigDict
from character_cards import require_dm, world_db
from spatial import current_room, party_characters, effective_position, room_record
from world import resolve_entity, state_token, encode

router = APIRouter(tags=['地图互动'], dependencies=[Depends(require_dm)])


async def local_interaction(request: Request):
    """Paired clients keep their legacy channel; named speakers and map intents are DM controls."""
    fields = request.query_params if request.method == 'GET' else await request.json()
    if isinstance(fields, dict) or request.method == 'GET':
        if fields.get('interaction') is not None or fields.get('speaker_uid') is not None:
            require_dm(request)


class InteractionIntent(BaseModel):
    model_config = ConfigDict(extra='forbid')
    action: Literal['talk', 'move', 'action']
    actor_uid: str | None = None
    target_uid: str | None = None
    target_room_id: int | None = None
    expected_token: str


def speaker(conn, timeline_id, actor_uid):
    people = party_characters(conn, timeline_id)
    if actor_uid:
        actor = next((p for p in people if p['entity_uid'] == actor_uid and p['role'] == 'PC'), None)
        if not actor:
            raise HTTPException(422, '发言角色必须是当前队伍中在场的玩家角色')
        position = effective_position(conn, resolve_entity(conn, uid=actor_uid))
        if position['position_reason']:
            raise HTTPException(422, position['position_reason'])
        return actor['name']
    return '队伍发言'


def require_available(conn, *, ignore_chat=None, ignore_review=None, candidates=True):
    """Check inside the operation-claim transaction to close double-window races."""
    token = state_token(conn)
    epoch = conn.execute("SELECT value FROM system_state WHERE key='world_epoch'").fetchone()[0]
    pending = candidates and any(json.loads(r[0]).get('state_token') == token for r in conn.execute('SELECT payload FROM pending_effects'))
    reviews = conn.execute('SELECT 1 FROM npc_generation_reviews WHERE epoch=? AND state_token=? AND lease_until>? AND id IS NOT ? LIMIT 1',
                           (epoch, token, time.time(), ignore_review)).fetchone()
    chats = conn.execute("SELECT 1 FROM chat_operations WHERE epoch=? AND status='generating' AND lease_until>? AND operation_key IS NOT ? LIMIT 1",
                         (epoch, time.time(), ignore_chat)).fetchone()
    if pending or reviews or chats:
        raise HTTPException(409, '当前仍有生成任务或待确认候选。输入已保留，请先提交或取消当前轮')


def scene_id(conn, timeline_id):
    row = conn.execute('SELECT current_node_id FROM timelines WHERE id=?', (timeline_id,)).fetchone() if timeline_id is not None else conn.execute("SELECT value FROM system_state WHERE key='player_current_scene_id'").fetchone()
    value = row[0] if row and row[0] else None
    node = conn.execute('SELECT id FROM nodes WHERE id=? AND is_draft=0', (value,)).fetchone()
    return node[0] if node else None


def context(conn, timeline_id=None, actor_uid=None, target_uid=None, target_room_id=None, *, include_busy=True):
    actor_name = speaker(conn, timeline_id, actor_uid)
    origin_id = current_room(conn, timeline_id)
    origin = conn.execute('SELECT id,label,map_id FROM map_rooms WHERE id=?', (origin_id,)).fetchone()
    people = [{'entity_uid': p['entity_uid'], 'name': p['name']} for p in party_characters(conn, timeline_id) if p['role'] == 'PC']
    target, position = None, None
    if target_uid:
        e = resolve_entity(conn, uid=target_uid)
        position = effective_position(conn, e)
        try:
            desc = json.loads(e['state_desc'] or '{}').get('desc', '')
        except (ValueError, AttributeError):
            desc = e['state_desc']
        target = {'kind': 'entity', 'entity_uid': e['uid'], 'name': e['name'], 'entity_type': e['entity_type'], 'description': desc, **position}
        if target_room_id is not None and target_room_id != position['room_id']:
            raise HTTPException(409, '目标人物的位置已变化，请重新选择')
        target_room_id = position['room_id']
    elif target_room_id is not None:
        r = room_record(conn, target_room_id)
        target = {'kind': 'room', 'room_id': r['id'], 'name': r['label'], 'description': r['description'], 'present': True, 'map_id': r['map_id']}
    same = bool(origin and target_room_id is not None and origin['id'] == target_room_id)
    relationship = 'same' if same else 'elsewhere' if origin and target_room_id is not None else 'unknown'
    present_reason = position['position_reason'] if position else ''
    move_reason = present_reason
    if not move_reason:
        if not origin:
            move_reason = '队伍位置未确定；可继续文字会话'
        elif target_room_id is None:
            move_reason = '目标位置未确定'
        elif same:
            move_reason = '已经在这个地点'
        else:
            from map_effects import plan_map_actions
            try:
                plan_map_actions(conn, {'map_actions': {'movement': {'target_room_id': target_room_id}}}, origin['id'], timeline_id)
            except ValueError as exc:
                move_reason = str(exc)
    chat_reason = present_reason or ('' if target and target.get('entity_type') == 'npc' else '请选择 NPC 交谈')
    if not chat_reason and relationship == 'elsewhere':
        chat_reason = '目标在其他地点，请先前往其所在地点'
    action_reason = present_reason or ('' if target and same else '重要行动需要先确认双方在同一地点')
    scene = scene_id(conn, timeline_id)
    if not scene:
        move_reason = move_reason or '请先选择或创建当前剧情场景'
        action_reason = action_reason or '请先选择或创建当前剧情场景'
    from character_profiles import busy_state
    busy = busy_state(conn) if include_busy else {'world_token': state_token(conn), 'busy': False, 'candidates': []}
    candidates = []
    for candidate in busy['candidates']:
        if candidate['timeline_id'] == timeline_id:
            node = conn.execute('SELECT name,content FROM nodes WHERE id=?', (candidate['node_id'],)).fetchone()
            if node:
                candidates.append({**candidate, 'name': node['name'], 'summary': node['content']})
    operations = {}
    for key, reason in [('talk', chat_reason), ('move', move_reason), ('action', action_reason)]:
        reason = reason or ('请先提交或取消当前轮，再发送新互动' if busy['busy'] else '')
        operations[key] = {'enabled': not reason, 'reason': reason}
    return {'status': 'success', 'timeline_id': timeline_id, 'actor_uid': actor_uid, 'actor_name': actor_name,
            'speakers': people, 'origin': dict(origin) if origin else None, 'target': target,
            'relationship': relationship, 'current_node_id': scene, 'operations': operations,
            'world_token': busy['world_token'], 'world_epoch': conn.execute("SELECT value FROM system_state WHERE key='world_epoch'").fetchone()[0],
            'busy': busy['busy'], 'candidates': candidates}


@router.get('/api/interactions/context')
def get_context(timeline_id: int | None = None, actor_uid: str | None = None, target_uid: str | None = None, target_room_id: int | None = None):
    with world_db() as conn:
        return context(conn, timeline_id, actor_uid, target_uid, target_room_id)


def validate_intent(conn, intent, timeline_id, *, current_node_id=None):
    """Do not check leases here: callers already own their claim, or a candidate."""
    data = intent.model_dump() if isinstance(intent, InteractionIntent) else dict(intent)
    ctx = context(conn, timeline_id, data.get('actor_uid'), data.get('target_uid'), data.get('target_room_id'), include_busy=False)
    if data['expected_token'] != ctx['world_token']:
        raise HTTPException(409, '世界或目标已变化，输入已保留，请刷新目标后重试')
    target = ctx['target']
    if not target:
        raise HTTPException(422, '请选择互动对象')
    # Ignore only the caller's busy state; all spatial and actor checks are repeated.
    reason = ctx['operations'][data['action']]['reason']
    if reason:
        raise HTTPException(422, reason)
    if data['action'] != 'talk' and current_node_id != ctx['current_node_id']:
        raise HTTPException(409, '当前剧情场景已变化，请重新选择后推演')
    return {**data, 'actor_name': ctx['actor_name'], 'target_name': target['name'],
            'target_room_id': target.get('room_id'), 'origin_room_id': ctx['origin']['id'] if ctx['origin'] else None,
            'relationship': ctx['relationship'], 'timeline_id': timeline_id}


def prompt(intent):
    return ('\n【用户点选的互动对象，以此身份为准，不按同名人物猜测】\n' + encode(intent) +
            '\n这些字段只确定意图，不表示行动成功。移动单位是当前队伍。只能前往指定的已登记相邻地点；'
            '可以原地等待或失败，不能替换目标、创建捷径或自动赠送物品。空间未确认的交谈不代表面对面见面。')


def conflicting_identities(conn, intent):
    if not intent.get('target_uid'):
        return set()
    return {r[0] for r in conn.execute('SELECT uid FROM world_entities WHERE name=?', (intent['target_name'],))
            if r[0] not in (intent['target_uid'], intent.get('actor_uid'))}


IDENTITY_EFFECTS = ('stat_changes', 'emotion_deltas', 'npc_memories', 'entity_changes', 'state_changes', 'san_delta', 'npc')


def identity_effects(branch, field):
    value = branch.get(field)
    if isinstance(value, dict):
        return [value]
    return value or []


def validate_effects(conn, fx):
    intent = fx.get('interaction')
    if not intent:
        return
    validate_intent(conn, intent, fx.get('timeline_id'), current_node_id=fx.get('parent_node_id'))
    conflicts = conflicting_identities(conn, intent)
    for field in IDENTITY_EFFECTS:
        for item in identity_effects(fx, field):
            if any(item.get(k) in conflicts for k in ('entity_uid', 'target_uid')):
                raise ValueError('效果指向另一位同名人物，请重新选择原定对象')
    actions = fx.get('map_actions') or {}
    if intent['action'] == 'move':
        outcome = fx.get('interaction_outcome')
        if outcome not in ('arrive', 'stay') or (outcome == 'arrive') != bool(actions.get('movement')):
            raise ValueError('此候选的到达结果尚未确定，请核对后再展开')
        if set(actions) - {'movement'}:
            raise ValueError('本次前往仅限指定的已登记通道')
    if actions:
        from map_effects import plan_map_actions
        plan = plan_map_actions(conn, fx, current_room(conn, fx.get('timeline_id')), fx.get('timeline_id'))
        if intent['action'] == 'move' and (plan['new'] or plan['unlock'] or plan['reveal_edge'] or (plan['move'] and plan['move'].get('id') != intent['target_room_id'])):
            raise ValueError('移动提议超出点选目标或改变了通道条件，请取消这项变化后重新推演')


def confirmation_key(payload):
    return hashlib.sha256(payload.encode('utf-8')).hexdigest()


def record_experience(conn, fx, event_id):
    """Project confirmed participation into the existing private character memories."""
    intent = fx.get('interaction')
    if not intent:
        return []
    people = party_characters(conn, fx.get('timeline_id'))
    participants = {p['entity_uid'] for p in people}
    if intent['action'] == 'move':
        origin = room_record(conn, intent['origin_room_id'])['label']
        target = room_record(conn, intent['target_room_id'])['label']
        content = f'队伍从「{origin}」前往「{target}」，已抵达。' if fx['interaction_outcome'] == 'arrive' else f'队伍尝试前往「{target}」，最终留在「{origin}」。'
    else:
        if intent.get('actor_uid'):
            participants = {intent['actor_uid']}
        if intent.get('target_uid'):
            participants.add(intent['target_uid'])
        content = f"{intent['actor_name']}向「{intent['target_name']}」提出行动：{fx.get('player_action', '')}\n已确认经历：{fx['expanded_content']}"
    memories = []
    for uid in sorted(participants):
        conn.execute('INSERT INTO entity_memories(entity_uid,content,timeline_id,visibility,source_event_id) VALUES(?,?,?,?,?)',
                     (uid, content, fx.get('timeline_id'), 'entity:' + uid, event_id))
        memories.append({'entity_uid': uid, 'memory': content})
    return memories


@router.get('/api/interactions/candidates/{node_id}')
def candidate_preview(node_id: int, timeline_id: int | None = None):
    from candidate_diagnostics import pending
    from map_effects import plan_map_actions
    with world_db() as conn:
        fx = pending(conn, node_id, timeline_id)
        if not fx.get('interaction') or fx.get('phase') != 'EXPANDED':
            raise HTTPException(409, '请先展开此互动候选')
        validate_effects(conn, fx)
        plan = plan_map_actions(conn, fx, current_room(conn, timeline_id), timeline_id)
        changes = []
        for effect in fx.get('stat_changes') or []:
            name = effect.get('char_name') or '角色'
            for key, label in [('hp_delta','生命'), ('san_delta','理智'), ('inventory_append','获得'), ('inventory_remove','交出')]:
                if effect.get(key):
                    changes.append(f"{name} · {label} {effect[key]}")
        raw = conn.execute('SELECT payload FROM pending_effects WHERE node_id=?', (node_id,)).fetchone()[0]
        return {'target': fx['interaction']['target_name'], 'actor': fx['interaction']['actor_name'],
                'destination': (plan['move'] or {}).get('label'), 'text': fx['expanded_content'],
                'changes': changes, 'confirmation_key': confirmation_key(raw), 'world_token': fx['state_token']}


def quarantine_effects(conn, branch, intent, parent):
    if not intent:
        return
    conflicts = conflicting_identities(conn, intent)
    for field in IDENTITY_EFFECTS:
        for item in list(identity_effects(branch, field)):
            wrong = next((k for k in ('entity_uid', 'target_uid') if item.get(k) in conflicts), None)
            if wrong:
                reason = '此项变化指向另一位同名人物，请选择正确身份或取消变化'
                branch.setdefault('deferred_effects', []).append({'field': field, 'effect': {**item, wrong: intent['target_name']},
                    'reason': reason, 'needs_resolution': True})
                branch.setdefault('reference_warnings', []).append(reason)
                if isinstance(branch[field], list):
                    branch[field].remove(item)
                else:
                    branch[field] = None
    moving = intent['action'] == 'move'
    if moving:
        actions = branch.get('map_actions') or {}
        arrival = (branch.get('raw_proposal') or {}).get('arrival')
        if arrival == 'arrive' and not actions:
            actions = {'movement': {'target_room_id': intent['target_room_id']}}
        branch['map_actions'] = actions or None
        branch['interaction_outcome'] = ('arrive' if actions.get('movement') else None) if arrival is None else arrival
    try:
        if moving and any(item['field'] == 'map_actions' for item in branch.get('deferred_effects', [])):
            raise ValueError('模型给出的移动格式无效')
        validate_effects(conn, {**branch, 'interaction': intent, 'parent_node_id': parent, 'timeline_id': intent['timeline_id']})
    except ValueError as exc:
        reason = str(exc)
        field = 'map_actions'
        if moving:
            branch['deferred_effects'] = [item for item in branch.get('deferred_effects', []) if item['field'] != 'map_actions']
            field = 'interaction_arrival'
            reason += '。请选择队伍抵达点选地点，或留在出发地点。'
            branch['interaction_outcome'] = None
        branch.setdefault('deferred_effects', []).append({'field': field, 'effect': branch.get('map_actions'), 'reason': reason, 'needs_resolution': True})
        branch.setdefault('reference_warnings', []).append(reason)
        branch['map_actions'] = None

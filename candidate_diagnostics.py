"""Human correction of isolated effects without discarding candidate prose."""
import copy
import json

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field
from character_cards import require_dm, world_db
from world import encode, resolve_entity, state_token

router = APIRouter(tags=['候选诊断'], dependencies=[Depends(require_dm)])


def pending(conn, node_id, timeline_id):
    row = conn.execute('SELECT payload FROM pending_effects WHERE node_id=?', (node_id,)).fetchone()
    if not row:
        raise HTTPException(409, '候选已确认或取消；原文仍保留在场景中')
    fx = json.loads(row[0])
    if fx.get('timeline_id') != timeline_id or fx.get('state_token') != state_token(conn):
        raise HTTPException(409, '候选属于其他队伍或世界已变化，请重新推演')
    return fx


def diagnostics(conn, node_id, fx):
    return {'status': 'diagnostics_required', 'node_id': node_id,
            'warnings': fx.get('reference_warnings', []),
            'effects': [{'index': i, **effect} for i, effect in enumerate(fx.get('deferred_effects', [])) if not effect.get('resolved')],
            'entities': [dict(r) for r in conn.execute("SELECT uid,name,entity_type FROM world_entities WHERE entity_type IN ('pc','npc')")],
            'identity': __import__('hashlib').sha256(encode(fx).encode()).hexdigest()}


@router.get('/api/ai/candidates/{node_id}/diagnostics')
def get_diagnostics(node_id: int, timeline_id: int | None = None):
    with world_db() as conn:
        return diagnostics(conn, node_id, pending(conn, node_id, timeline_id))


class ResolveDiagnostics(BaseModel):
    timeline_id: int | None = None
    identity: str
    choices: dict[str, str] = Field(default_factory=dict)


@router.post('/api/ai/candidates/{node_id}/diagnostics')
def resolve_diagnostics(node_id: int, req: ResolveDiagnostics):
    from engine import normalize_branch_references
    with world_db() as conn:
        fx = pending(conn, node_id, req.timeline_id)
        data = diagnostics(conn, node_id, fx)
        if data['identity'] != req.identity:
            raise HTTPException(409, '候选已更新，选择未覆盖新版本，请重新打开')
        if fx.get('phase') != 'DRAFT_SUMMARY':
            raise HTTPException(409, '此候选已进入展开阶段，请取消后重新推演')
        effects = fx.get('deferred_effects', [])
        for raw_index, choice in req.choices.items():
            if not raw_index.isdigit() or int(raw_index) >= len(effects):
                raise ValueError('诊断项目不存在')
            item = effects[int(raw_index)]
            if item.get('resolved'):
                raise ValueError('此诊断已处理')
            if item['field'] == 'interaction_arrival':
                if choice not in ('arrive', 'stay') or (fx.get('interaction') or {}).get('action') != 'move':
                    raise ValueError('请明确选择抵达或留在原地')
                fx['interaction_outcome'] = choice
                fx['map_actions'] = {'movement': {'target_room_id': fx['interaction']['target_room_id']}} if choice == 'arrive' else None
                from interactions import validate_effects
                validate_effects(conn, fx)
                item.update(resolved=choice, needs_resolution=False)
                continue
            if choice == 'omit':
                item.update(resolved='omit', needs_resolution=False)
                continue
            entity = resolve_entity(conn, uid=choice)
            if entity['entity_type'] not in ('pc', 'npc'):
                raise ValueError('请选择已有角色')
            effect = copy.deepcopy(item['effect'])
            if not isinstance(effect, dict):
                raise ValueError('此项格式不完整，请取消这项变化后继续')
            field = item['field']
            if field in ('npc', 'new_entities') or (field == 'entity_changes' and effect.get('new')):
                ref = effect.get('ref', 'new_npc' if field == 'npc' else '')
                # A reused declaration never overwrites the existing person's profile.
                for dependent in effects:
                    value = dependent.get('effect')
                    if not dependent.get('resolved') and isinstance(value, dict) and dependent is not item:
                        for key in ('entity_uid', 'target_uid'):
                            if ref and value.get(key) == ref:
                                value[key] = choice
                item.update(resolved='bind', needs_resolution=False)
                continue
            if field not in ('stat_changes', 'emotion_deltas', 'npc_memories', 'entity_changes', 'state_changes', 'san_delta'):
                raise ValueError('此项不能绑定人物，请取消这项变化')
            unresolved = []
            for key in ('entity_uid', 'target_uid'):
                value = effect.get(key)
                if value:
                    try:
                        resolve_entity(conn, uid=value)
                    except (ValueError, TypeError):
                        unresolved.append(key)
            key = unresolved[-1] if unresolved else 'entity_uid'
            effect[key] = choice
            effect.pop('new', None)
            if field == 'san_delta':
                fx[field] = effect
            else:
                fx.setdefault(field, []).append(effect)
            item.update(resolved='bind', needs_resolution=False)
        normalize_branch_references(conn, fx, tolerant=True, timeline_id=req.timeline_id, allow_declarations=False)
        conn.execute('UPDATE pending_effects SET payload=? WHERE node_id=?', (encode(fx), node_id))
        return {'status': 'success', 'warnings': fx.get('reference_warnings', [])}

"""Local DM card library and transactional world admission; no model calls."""
import json
import time
import uuid
from contextlib import contextmanager, closing
from pathlib import Path

from fastapi import APIRouter, Depends, HTTPException, Request
from pydantic import BaseModel, Field
from database import atomic, connect_db
from device_link import is_local
from world import encode, now, create_entity, link_character, record_event, refresh_wiki, resolve_entity, state_token
from character_profiles import (normalize_profile, read_profile, ensure_profile, write_profile,
    busy_state, require_idle, operation_result, save_operation)

_world_file = ''
_library_file = ''


def require_dm(request: Request):
    if not is_local(request.client.host if request.client else ''):
        raise HTTPException(403, '角色卡库与设定编辑仅限本机 DM 使用')


router = APIRouter(tags=['角色卡'], dependencies=[Depends(require_dm)])


def configure_cards(world_file):
    global _world_file, _library_file
    _world_file = str(world_file)
    _library_file = str(Path(world_file).resolve().with_name('character_cards.db'))


@contextmanager
def world_db():
    with closing(connect_db(_world_file)) as conn:
        try:
            with atomic(conn):
                yield conn
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc


@contextmanager
def library_db():
    with closing(connect_db(_library_file)) as conn:
        try:
            with atomic(conn):
                conn.execute('CREATE TABLE IF NOT EXISTS cards ('
                             'id TEXT PRIMARY KEY, name TEXT NOT NULL, profile TEXT NOT NULL, '
                             'revision INTEGER NOT NULL, created_at TEXT NOT NULL, updated_at TEXT NOT NULL)')
                conn.execute('CREATE TABLE IF NOT EXISTS operations ('
                             'key TEXT PRIMARY KEY, request TEXT NOT NULL, result TEXT NOT NULL)')
                yield conn
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc


def card_record(row):
    if not row:
        raise HTTPException(404, '角色卡不存在')
    return {**dict(row), 'profile': json.loads(row['profile'])}


def card_name(value):
    value = value.strip() or '未命名角色'
    if len(value) > 100:
        raise ValueError('显示名称最多 100 字符')
    return value


def library_operation(conn, key, request, perform):
    saved = conn.execute('SELECT * FROM operations WHERE key=?', (key,)).fetchone()
    signature = encode(request)
    if saved:
        if saved['request'] != signature:
            raise HTTPException(409, '请求已用于其他卡库操作，请重新操作')
        return json.loads(saved['result'])
    result = perform()
    conn.execute('INSERT INTO operations VALUES(?,?,?)', (key, signature, encode(result)))
    return result


def insert_card(conn, name, profile):
    identifier = 'card_' + uuid.uuid4().hex
    conn.execute('INSERT INTO cards VALUES(?,?,?,?,?,?)', (identifier, card_name(name), encode(normalize_profile(profile)), 1, now(), now()))
    return {'status': 'success', 'card': card_record(conn.execute('SELECT * FROM cards WHERE id=?', (identifier,)).fetchone())}


class Operation(BaseModel):
    operation_key: str = Field(min_length=1, max_length=200)


class CardWrite(Operation):
    name: str = '未命名角色'
    profile: dict = Field(default_factory=dict)
    expected_revision: int | None = None


class CardDelete(Operation):
    expected_revision: int


class ImportCard(Operation):
    document: dict
    preview: bool = True


class WorldAction(Operation):
    expected_token: str


class Instantiate(WorldAction):
    card_revision: int
    name: str
    role: str = 'NPC'
    timeline_id: int | None = None


class ProfileDraft(BaseModel):
    profile: dict
    expected_revision: int
    expected_draft_revision: int = 0


class ApplyProfile(WorldAction):
    expected_revision: int
    expected_draft_revision: int


class DiscardDraft(BaseModel):
    expected_draft_revision: int


class Presence(WorldAction):
    status: str


class ExportGrowth(Operation):
    name: str
    expected_revision: int
    fields: list[str] = Field(default_factory=list)
    memory_ids: list[int] = Field(default_factory=list)
    relation_ids: list[str] = Field(default_factory=list)


class CancelCandidates(WorldAction):
    timeline_id: int | None = None
    node_ids: list[int] = Field(default_factory=list)


@router.get('/api/character-cards')
def list_cards():
    with library_db() as conn:
        return {'status': 'success', 'cards': [card_record(row) for row in conn.execute('SELECT * FROM cards ORDER BY updated_at DESC,id')]}


@router.post('/api/character-cards')
def create_card(req: CardWrite):
    with library_db() as conn:
        return library_operation(conn, req.operation_key, {'kind': 'create', **req.model_dump()}, lambda: insert_card(conn, req.name, req.profile))


@router.post('/api/character-cards/import')
def import_card(req: ImportCard):
    doc = req.document
    if doc.get('format') != 'apertus-character-card' or doc.get('schema_version') != 1 or not isinstance(doc.get('name'), str):
        raise HTTPException(422, '不支持此文件：请选择 Apertus Mundus 第一版角色卡 JSON')
    try:
        profile = normalize_profile(doc.get('profile', {}))
        name = card_name(doc['name'])
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc
    if req.preview:
        return {'status': 'success', 'preview': {'name': name, 'profile': profile}}
    with library_db() as conn:
        return library_operation(conn, req.operation_key, {'kind': 'import', **req.model_dump()}, lambda: insert_card(conn, name, profile))


@router.get('/api/character-cards/{card_id}/export')
def export_card(card_id: str):
    with library_db() as conn:
        card = card_record(conn.execute('SELECT * FROM cards WHERE id=?', (card_id,)).fetchone())
        return {'format': 'apertus-character-card', 'schema_version': 1, 'name': card['name'], 'profile': card['profile']}


@router.put('/api/character-cards/{card_id}')
def update_card(card_id: str, req: CardWrite):
    with library_db() as conn:
        def perform():
            row = card_record(conn.execute('SELECT * FROM cards WHERE id=?', (card_id,)).fetchone())
            if row['revision'] != req.expected_revision:
                raise HTTPException(409, '此卡已有新版本，你的编辑尚未覆盖它；请重新打开后合并')
            conn.execute('UPDATE cards SET name=?,profile=?,revision=revision+1,updated_at=? WHERE id=?',
                         (card_name(req.name), encode(normalize_profile(req.profile)), now(), card_id))
            return {'status': 'success', 'card': card_record(conn.execute('SELECT * FROM cards WHERE id=?', (card_id,)).fetchone())}
        return library_operation(conn, req.operation_key, {'kind': 'update', 'id': card_id, **req.model_dump()}, perform)


@router.delete('/api/character-cards/{card_id}')
def delete_card(card_id: str, req: CardDelete):
    with library_db() as conn:
        def perform():
            card = card_record(conn.execute('SELECT * FROM cards WHERE id=?', (card_id,)).fetchone())
            if card['revision'] != req.expected_revision:
                raise HTTPException(409, '角色卡已更新，请刷新后再删除')
            conn.execute('DELETE FROM cards WHERE id=?', (card_id,))
            return {'status': 'success'}
        return library_operation(conn, req.operation_key, {'kind': 'delete', 'id': card_id, **req.model_dump()}, perform)


@router.get('/api/characters/profiles')
def list_profiles():
    with world_db() as conn:
        rows = conn.execute('SELECT c.id,c.entity_uid,c.name,c.role,c.status,p.revision,p.source_card_id,p.source_card_revision,'
                            'd.revision AS draft_revision FROM characters c LEFT JOIN character_profiles p ON p.entity_uid=c.entity_uid '
                            'LEFT JOIN character_profile_drafts d ON d.entity_uid=c.entity_uid ORDER BY c.id').fetchall()
        return {'status': 'success', 'characters': [dict(r) for r in rows], **busy_state(conn),
                'teams': [dict(r) for r in conn.execute("SELECT id,label FROM timelines WHERE status='active'")]}


@router.post('/api/character-cards/{card_id}/instantiate')
def instantiate_card(card_id: str, req: Instantiate):
    request = {'card_id': card_id, **req.model_dump()}
    # A replay survives template deletion and subsequent world changes.
    with world_db() as conn:
        saved = operation_result(conn, req.operation_key, 'instantiate', request)
        if saved:
            return saved
    with library_db() as library:
        card = card_record(library.execute('SELECT * FROM cards WHERE id=?', (card_id,)).fetchone())
        if card['revision'] != req.card_revision:
            raise HTTPException(409, '卡片已更新，请重新预览后入场')
    with world_db() as conn:
        saved = operation_result(conn, req.operation_key, 'instantiate', request)
        if saved:
            return saved
        require_idle(conn, req.expected_token)
        if req.role not in ('PC', 'NPC') or not req.name.strip():
            raise ValueError('请确认入场名称和 PC/NPC 身份')
        team = None
        if req.timeline_id is not None:
            team = conn.execute("SELECT * FROM timelines WHERE id=? AND status='active'", (req.timeline_id,)).fetchone()
            if not team:
                raise ValueError('队伍不存在或已结束')
        uid = create_entity(conn, name=card_name(req.name), entity_type=req.role.lower())
        char_id = conn.execute("INSERT INTO characters(name,role,hp,san,inventory,personality,status,entity_uid) VALUES(?,?,100,80,'','','active',?)",
                               (card_name(req.name), req.role, uid)).lastrowid
        write_profile(conn, uid, card['profile'], source_card_id=card_id, source_card_revision=card['revision'])
        if team:
            ids = [v for v in team['char_ids'].split(',') if v]
            conn.execute('UPDATE timelines SET char_ids=? WHERE id=?', (','.join([*ids, str(char_id)]), team['id']))
        record_event(conn, 'character_card_admitted', f'{req.name} 入场', {'entity_uid': uid})
        refresh_wiki(conn)
        return save_operation(conn, req.operation_key, 'instantiate', request, {'status': 'success', 'id': char_id, 'entity_uid': uid})


@router.get('/api/characters/{entity_uid}/profile')
def get_profile(entity_uid: str):
    with world_db() as conn:
        entity = resolve_entity(conn, uid=entity_uid)
        if entity['entity_type'] not in ('npc', 'pc'):
            raise HTTPException(422, '此实体不是角色')
        row = conn.execute('SELECT * FROM character_profiles WHERE entity_uid=?', (entity_uid,)).fetchone()
        if row is None:
            row = {'revision': 1, 'profile': encode(read_profile(conn, entity_uid)), 'source_card_id': ''}
        draft = conn.execute('SELECT * FROM character_profile_drafts WHERE entity_uid=?', (entity_uid,)).fetchone()
        return {'status': 'success', 'name': entity['name'], 'entity_uid': entity_uid, 'revision': row['revision'],
                'profile': json.loads(row['profile']), 'source_card_id': row['source_card_id'],
                'draft': {**dict(draft), 'profile': json.loads(draft['profile'])} if draft else None,
                'memories': [dict(r) for r in conn.execute('SELECT id,content FROM entity_memories WHERE entity_uid=? ORDER BY id DESC', (entity_uid,))],
                'relations': [dict(r) for r in conn.execute('SELECT r.uid,r.predicate,r.description,e.name AS target_name FROM entity_relations r '
                    'JOIN world_entities e ON e.uid=r.object_uid WHERE r.subject_uid=?', (entity_uid,))], **busy_state(conn)}


@router.put('/api/characters/{entity_uid}/profile')
def stage_profile(entity_uid: str, req: ProfileDraft):
    with world_db() as conn:
        row = ensure_profile(conn, entity_uid)
        draft = conn.execute('SELECT revision FROM character_profile_drafts WHERE entity_uid=?', (entity_uid,)).fetchone()
        revision = draft[0] if draft else 0
        if row['revision'] != req.expected_revision or revision != req.expected_draft_revision:
            raise HTTPException(409, '角色设定或待应用版本已更新；你的编辑已保留，请重新打开后合并')
        conn.execute('INSERT OR REPLACE INTO character_profile_drafts VALUES(?,?,?,?,?)',
                     (entity_uid, encode(normalize_profile(req.profile)), row['revision'], revision + 1, now()))
        return {'status': 'success', 'draft_revision': revision + 1, 'message': '修改已暂存，当前生效设定保持不变'}


@router.delete('/api/characters/{entity_uid}/profile')
def discard_profile(entity_uid: str, req: DiscardDraft):
    with world_db() as conn:
        draft = conn.execute('SELECT revision FROM character_profile_drafts WHERE entity_uid=?', (entity_uid,)).fetchone()
        if draft and draft[0] != req.expected_draft_revision:
            raise HTTPException(409, '待应用版本已更新，请刷新后重试')
        conn.execute('DELETE FROM character_profile_drafts WHERE entity_uid=?', (entity_uid,))
        return {'status': 'success'}


@router.post('/api/characters/{entity_uid}/profile/apply')
def apply_profile(entity_uid: str, req: ApplyProfile):
    request = {'entity_uid': entity_uid, **req.model_dump()}
    with world_db() as conn:
        saved = operation_result(conn, req.operation_key, 'profile_apply', request)
        if saved:
            return saved
        require_idle(conn, req.expected_token)
        row = ensure_profile(conn, entity_uid)
        draft = conn.execute('SELECT * FROM character_profile_drafts WHERE entity_uid=?', (entity_uid,)).fetchone()
        if not draft or row['revision'] != req.expected_revision or draft['base_revision'] != row['revision'] or draft['revision'] != req.expected_draft_revision:
            raise HTTPException(409, '设定版本已变化，请刷新后重试')
        write_profile(conn, entity_uid, json.loads(draft['profile']))
        conn.execute('DELETE FROM character_profile_drafts WHERE entity_uid=?', (entity_uid,))
        record_event(conn, 'character_profile_applied', '应用角色设定', {'entity_uid': entity_uid})
        refresh_wiki(conn)
        return save_operation(conn, req.operation_key, 'profile_apply', request, {'status': 'success', 'revision': row['revision'] + 1})


@router.post('/api/characters/{entity_uid}/presence')
def change_presence(entity_uid: str, req: Presence):
    request = {'entity_uid': entity_uid, **req.model_dump()}
    with world_db() as conn:
        saved = operation_result(conn, req.operation_key, 'presence', request)
        if saved:
            return saved
        require_idle(conn, req.expected_token)
        if req.status not in ('active', 'benched'):
            raise ValueError('请选择登场或离场')
        char = conn.execute('SELECT name FROM characters WHERE entity_uid=?', (entity_uid,)).fetchone()
        if not char:
            raise HTTPException(404, '局内角色不存在')
        conn.execute('UPDATE characters SET status=? WHERE entity_uid=?', (req.status, entity_uid))
        record_event(conn, 'character_presence', char['name'] + (' 重新登场' if req.status == 'active' else ' 暂时离场'), {'entity_uid': entity_uid})
        refresh_wiki(conn)
        return save_operation(conn, req.operation_key, 'presence', request, {'status': 'success'})


@router.post('/api/characters/{entity_uid}/export-card')
def export_growth(entity_uid: str, req: ExportGrowth):
    with world_db() as conn:
        row = ensure_profile(conn, entity_uid)
        if row['revision'] != req.expected_revision:
            raise HTTPException(409, '角色设定已变化，请刷新后选择导出内容')
        profile = read_profile(conn, entity_uid)
        if any(k not in profile for k in req.fields):
            raise ValueError('包含未知角色模块')
        selected = {k: profile[k] for k in req.fields}
        memories = {r['id']: r['content'] for r in conn.execute('SELECT id,content FROM entity_memories WHERE entity_uid=?', (entity_uid,))}
        relations = {r['uid']: f"{r['predicate']} · {r['name']}：{r['description']}" for r in conn.execute(
            'SELECT r.*,e.name FROM entity_relations r JOIN world_entities e ON e.uid=r.object_uid WHERE r.subject_uid=?', (entity_uid,))}
        if any(i not in memories for i in req.memory_ids) or any(i not in relations for i in req.relation_ids):
            raise ValueError('选定经历不属于此角色或已不存在')
        selected['past_memories'] = '\n'.join(filter(None, [selected.get('past_memories', ''), *[memories[i] for i in dict.fromkeys(req.memory_ids)]]))
        selected['relationships'] = '\n'.join(filter(None, [selected.get('relationships', ''), *[relations[i] for i in dict.fromkeys(req.relation_ids)]]))
    with library_db() as library:
        return library_operation(library, req.operation_key, {'kind': 'growth', 'entity_uid': entity_uid, **req.model_dump()}, lambda: insert_card(library, req.name, selected))


@router.post('/api/ai/candidates/cancel')
def cancel_candidates(req: CancelCandidates):
    with world_db() as conn:
        saved = operation_result(conn, req.operation_key, 'cancel_candidates', req.model_dump())
        if saved:
            return saved
        if req.expected_token != state_token(conn):
            raise HTTPException(409, '世界已变化，请刷新候选列表后重试')
        cancelled = []
        for row in conn.execute('SELECT node_id,payload FROM pending_effects').fetchall():
            fx = json.loads(row['payload'])
            if fx.get('timeline_id') == req.timeline_id and (not req.node_ids or row['node_id'] in req.node_ids):
                cancelled.append(row['node_id'])
                conn.execute('DELETE FROM pending_effects WHERE node_id=?', (row['node_id'],))
        for row in conn.execute('SELECT * FROM npc_generation_reviews').fetchall():
            payload = json.loads(row['payload'])
            request = payload.get('request_input', payload.get('request', {}))
            matches = row['kind'] in ('summary', 'branch') and request.get('timeline_id') == req.timeline_id
            if req.node_ids and row['kind'] == 'branch':
                matches = request.get('node_id') in cancelled
            if row['kind'] == 'expansion':
                matches = any(row['operation_key'].startswith(f'expand:{i}:') for i in cancelled)
            if matches:
                conn.execute("UPDATE npc_generation_reviews SET status='cancelled',lease_until=0 WHERE id=?", (row['id'],))
        # Nodes retain their draft text, but no effect or review may be applied later.
        return save_operation(conn, req.operation_key, 'cancel_candidates', req.model_dump(), {'status': 'success', 'cancelled_node_ids': cancelled})

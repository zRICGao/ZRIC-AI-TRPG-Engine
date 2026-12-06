"""World-owned character profiles. Templates and pending edits are never world facts."""
import json
import time

from fastapi import HTTPException
from world import encode, now, record_event, resolve_entity, state_token

FIELDS = ('background', 'core', 'style', 'past_memories', 'relationships', 'daily_life', 'goals', 'notes', 'gm_notes')
LABELS = dict(zip(FIELDS, ('背景', '性格内核', '行事风格', '既往记忆（角色自述）', '关系背景（未绑定）', '日常习惯', '目标', '补充设定', 'DM 备注')))


def normalize_profile(value):
    if not isinstance(value, dict):
        raise ValueError('角色设定必须为对象')
    result = {}
    for key in FIELDS:
        item = value.get(key, '')
        if not isinstance(item, str):
            raise ValueError(f'{LABELS[key]}必须为文字')
        result[key] = item
    custom = value.get('custom', [])
    if not isinstance(custom, list) or len(custom) > 50:
        raise ValueError('自定义模块必须为列表，最多 50 项')
    result['custom'] = []
    for item in custom:
        if not isinstance(item, dict) or not all(isinstance(item.get(k, ''), str) for k in ('title', 'content')):
            raise ValueError('自定义模块需要文字标题和内容')
        result['custom'].append({'title': item.get('title', ''), 'content': item.get('content', '')})
    if len(encode(result).encode('utf-8')) > 500_000:
        raise ValueError('角色设定超过 500 KB，请拆分过长的资料')
    return result


def legacy_profile(conn, uid):
    entity = resolve_entity(conn, uid=uid)
    try:
        desc = json.loads(entity['state_desc'] or '{}')
    except ValueError:
        desc = {'desc': entity['state_desc']}
    if not isinstance(desc, dict):
        desc = {'desc': str(desc)}
    char = conn.execute('SELECT personality FROM characters WHERE entity_uid=?', (uid,)).fetchone()
    return normalize_profile({'background': str(desc.get('desc', '')), 'core': (char[0] or '') if char else ''})


def init_profiles(conn):
    conn.execute('CREATE TABLE IF NOT EXISTS character_profiles ('
                 'entity_uid TEXT PRIMARY KEY, profile TEXT NOT NULL, revision INTEGER NOT NULL DEFAULT 1, '
                 "source_card_id TEXT NOT NULL DEFAULT '', source_card_revision INTEGER, updated_at TEXT NOT NULL)")
    conn.execute('CREATE TABLE IF NOT EXISTS character_profile_drafts ('
                 'entity_uid TEXT PRIMARY KEY, profile TEXT NOT NULL, base_revision INTEGER NOT NULL, '
                 'revision INTEGER NOT NULL, updated_at TEXT NOT NULL)')
    conn.execute('CREATE TABLE IF NOT EXISTS character_operations ('
                 'operation_key TEXT PRIMARY KEY, epoch TEXT NOT NULL, kind TEXT NOT NULL, '
                 'request TEXT NOT NULL, result TEXT NOT NULL)')
    for row in conn.execute("SELECT uid FROM world_entities WHERE entity_type IN ('npc','pc')").fetchall():
        ensure_profile(conn, row['uid'])


def ensure_profile(conn, uid):
    row = conn.execute('SELECT * FROM character_profiles WHERE entity_uid=?', (uid,)).fetchone()
    if not row:
        profile = legacy_profile(conn, uid)
        conn.execute('INSERT INTO character_profiles(entity_uid,profile,updated_at) VALUES(?,?,?)', (uid, encode(profile), now()))
        row = conn.execute('SELECT * FROM character_profiles WHERE entity_uid=?', (uid,)).fetchone()
    return row


def read_profile(conn, uid):
    row = conn.execute('SELECT * FROM character_profiles WHERE entity_uid=?', (uid,)).fetchone()
    return json.loads(row['profile']) if row else legacy_profile(conn, uid)


def profile_text(conn, uid, *, budget=6000):
    """Bounded context shared by all model entrypoints; GM notes never enter dialogue."""
    profile = read_profile(conn, uid)
    parts = []
    for key in ('core', 'style', 'goals', 'past_memories', 'background', 'relationships', 'daily_life', 'notes'):
        if profile.get(key):
            parts.append(f'{LABELS[key]}：{profile[key]}')
    parts += [f"{item['title']}：{item['content']}" for item in profile.get('custom', []) if item['content']]
    text = '\n'.join(parts)
    return text if budget is None else text[:max(0, budget)]


def busy_state(conn):
    token = state_token(conn)
    candidates = []
    for row in conn.execute('SELECT node_id,payload FROM pending_effects'):
        fx = json.loads(row['payload'])
        if fx.get('state_token') == token:
            candidates.append({'node_id': row['node_id'], 'timeline_id': fx.get('timeline_id')})
    epoch = conn.execute("SELECT value FROM system_state WHERE key='world_epoch'").fetchone()[0]
    generating = conn.execute("SELECT COUNT(*) FROM npc_generation_reviews WHERE lease_until>? AND epoch=? AND state_token=?",
                              (time.time(), epoch, token)).fetchone()[0]
    generating += conn.execute("SELECT COUNT(*) FROM chat_operations WHERE status='generating' AND lease_until>? AND epoch=?",
                               (time.time(), epoch)).fetchone()[0]
    return {'busy': bool(candidates or generating), 'candidates': candidates, 'generating': generating, 'world_token': token}


def require_idle(conn, expected_token=None):
    state = busy_state(conn)
    if expected_token is not None and expected_token != state['world_token']:
        raise HTTPException(409, '世界已变化，修改尚未应用；请刷新后重试')
    if state['busy']:
        raise HTTPException(409, '当前仍有生成任务或待确认候选。修改已保留，请先提交或取消当前轮，再应用')


def write_profile(conn, uid, value, *, source_card_id=None, source_card_revision=None):
    value = normalize_profile(value)
    previous = ensure_profile(conn, uid)
    conn.execute('UPDATE character_profiles SET profile=?,revision=revision+1,updated_at=?,source_card_id=?,source_card_revision=? WHERE entity_uid=?',
                 (encode(value), now(), source_card_id if source_card_id is not None else previous['source_card_id'],
                  source_card_revision if source_card_revision is not None else previous['source_card_revision'], uid))
    # Compatibility projections contain only the two legacy fields, never private modules.
    entity = resolve_entity(conn, uid=uid)
    try:
        desc = json.loads(entity['state_desc'] or '{}')
    except ValueError:
        desc = {}
    if not isinstance(desc, dict):
        desc = {}
    desc['desc'] = value['background']
    conn.execute('UPDATE world_entities SET state_desc=? WHERE uid=?', (encode(desc), uid))
    conn.execute('UPDATE characters SET personality=? WHERE entity_uid=?', (value['core'], uid))


def edit_legacy_profile(conn, uid, **changes):
    """Legacy editors use the same canonical writer, without overwriting other modules."""
    current = read_profile(conn, uid)
    changed = {k: v for k, v in changes.items() if v != current.get(k, '')}
    if not changed:
        return
    require_idle(conn)
    if conn.execute('SELECT 1 FROM character_profile_drafts WHERE entity_uid=?', (uid,)).fetchone():
        raise HTTPException(409, '此角色有待应用设定，请在角色卡中处理后再编辑')
    write_profile(conn, uid, {**current, **changed})


def operation_result(conn, key, kind, request):
    row = conn.execute('SELECT * FROM character_operations WHERE operation_key=?', (key,)).fetchone()
    if row:
        epoch = conn.execute("SELECT value FROM system_state WHERE key='world_epoch'").fetchone()[0]
        if (row['epoch'], row['kind'], row['request']) != (epoch, kind, encode(request)):
            raise HTTPException(409, '请求已用于其他操作或旧世界，请刷新后重试')
        return json.loads(row['result'])


def save_operation(conn, key, kind, request, result):
    epoch = conn.execute("SELECT value FROM system_state WHERE key='world_epoch'").fetchone()[0]
    conn.execute('INSERT INTO character_operations VALUES(?,?,?,?,?)', (key, epoch, kind, encode(request), encode(result)))
    return result

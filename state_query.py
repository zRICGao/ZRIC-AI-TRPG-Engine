"""One read representation for model context, logical conditions and historical evidence."""
import json
from state_protocol import Query


def slot(query):
    return (query['entity_uid'], query['state_key'], query.get('target_uid') or '')


def snapshot(conn, *, viewer='gm', timeline_id=None, temporary_entities=()):
    from knowledge import allowed
    from world import entity_state_context, known_definitions, state_token
    from state_store import rules, epoch
    entities, states = {}, []
    characters = {r['entity_uid']: dict(r) for r in conn.execute('SELECT entity_uid,hp,san,inventory FROM characters')}
    for row in conn.execute('SELECT * FROM world_entities'):
        if not allowed(row['visibility'], None, viewer, timeline_id):
            continue
        entities[row['uid']] = {'uid': row['uid'], 'name': row['name'], 'type': row['entity_type'],
                                'aliases': json.loads(row['aliases'] or '[]'), 'visibility': row['visibility'],
                                'core': {'location': row['location'], 'status': row['status'],
                                         **{k: v for k, v in characters.get(row['uid'], {}).items() if k != 'entity_uid'}}}
        for s in entity_state_context(conn, row['uid'], viewer, timeline_id):
            states.append({'entity_uid': row['uid'], 'state_key': s['key'], 'target_uid': s['target_uid'],
                           'value': s['value'], 'source_event_id': s['source_event_id'],
                           'visibility': s['visibility'], 'expires_at_tick': s['expires_at_tick']})
    for e in temporary_entities:
        entities[e['ref']] = {'uid': e['ref'], 'name': e['name'], 'type': e.get('entity_type', 'npc'),
                              'visibility': e.get('visibility', 'public'), 'temporary': True}
    return dict(entities=entities, states=states, definitions=known_definitions(conn),
                rules=rules(conn, viewer, timeline_id), viewer=viewer, timeline_id=timeline_id,
                token=state_token(conn), epoch=epoch(conn),
                tick=int(conn.execute("SELECT value FROM system_state WHERE key='game_tick'").fetchone()[0]))


def model_context(state, text):
    """Send focused values plus a compact discovery index; queries read the full snapshot."""
    text = text.casefold()
    focus = {uid for uid, entity in state['entities'].items()
             if any(label and label.casefold() in text for label in [uid, entity['name'], *entity.get('aliases', [])])}
    relevant = {key: value for key, value in state['rules'].items()
                if key.casefold() in text or any(uid in json.dumps(value['definition'], ensure_ascii=False) for uid in focus)}
    rule_text = json.dumps(relevant, ensure_ascii=False)
    focus.update(uid for uid in state['entities'] if uid in rule_text)
    selected_states = [s for s in state['states'] if s['entity_uid'] in focus or s['target_uid'] in focus]
    return {**state,
            'entities': {uid: e if uid in focus else {k: e[k] for k in ('uid', 'name', 'type')} for uid, e in state['entities'].items()},
            'states': selected_states, 'rules': relevant,
            'rule_index': {key: {'revision': r['revision'], 'description': r['definition']['description']} for key, r in state['rules'].items()},
            'omitted_state_count': len(state['states'])-len(selected_states),
            'query_note': '未列出不等于不存在；使用 queries 查询实体状态及其历史。'}


def read(snapshot, query):
    query = Query.model_validate(query).model_dump()
    if query['entity_uid'] not in snapshot['entities']:
        return dict(query=query, known=False, value=None, reason='unavailable_entity')
    row = next((s for s in snapshot['states'] if slot(s) == slot(query)), None)
    if row is None:
        return dict(query=query, known=False, value=None, reason='missing_expired_or_hidden')
    return dict(query=query, known=True, value=row['value'], source_event_id=row.get('source_event_id'))


def query(conn, spec, *, viewer='gm', timeline_id=None):
    from state_store import observations
    spec = Query.model_validate(spec).model_dump()
    current = read(snapshot(conn, viewer=viewer, timeline_id=timeline_id), spec)
    history = observations(conn, viewer, timeline_id, spec['entity_uid'], spec['state_key'])
    history = [r for r in history if (r['observation']['effect'].get('target_uid') or '') == spec['target_uid']]
    return {'current': current, 'history': history}


def context(conn, texts=(), *, viewer='gm', timeline_id=None, focus_uids=(), budget=6000, include_history=True):
    from state_store import observations, rules
    from knowledge import terms
    from world import encode
    needles = terms(' '.join(texts))
    focus = set(focus_uids or ())
    entries = []
    for r in observations(conn, viewer, timeline_id) if include_history else []:
        item = dict(kind=r['kind'], effect=r['observation']['effect'], event_id=r['source_event_id'],
                    effective_tick=r['effective_tick'], sources=r['sources'], historical=True)
        body = encode(item)
        score = 10 * (r['entity_uid'] in focus) + sum(t in body.lower() for t in needles)
        if score:
            entries.append((score, r['source_event_id'], body))
    for key, r in rules(conn, viewer, timeline_id).items():
        body = encode(dict(rule_key=key, revision=r['revision'], definition=r['definition']))
        score = sum(t in body.lower() for t in needles) + 10 * any(uid in body for uid in focus if uid)
        if score:
            entries.append((score, r['source_event_id'], body))
    selected, used = [], 0
    for _, _, body in sorted(entries, reverse=True):
        if used + len(body) + 1 > budget:
            continue
        selected.append(body); used += len(body) + 1
    return '\n'.join(selected)

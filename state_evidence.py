"""Resolve quoted primary evidence and invalidate interpretations of changed sources."""
from knowledge import allowed, digest


def resolve(conn, identifier, viewer='gm', timeline_id=None, source_views=None):
    prefix, _, key = identifier.partition(':')
    kind, scope, team, revision = 'narrative', 'gm', None, None
    if prefix == 'event':
        row = conn.execute('SELECT content,timeline_id FROM world_events WHERE event_uid=? AND valid=1', (key,)).fetchone()
        if not row: return None
        text, team = row['content'], row['timeline_id']
    elif prefix == 'chat':
        row = conn.execute('''SELECT l.message,l.timeline_id FROM npc_chat_logs l
            JOIN chat_operations o ON o.operation_key=l.operation_key
            JOIN world_events e ON e.id=o.event_id WHERE l.id=? AND e.valid=1''', (key,)).fetchone()
        if not row: return None
        text, team, kind = row['message'], row['timeline_id'], 'dialogue'
    elif prefix == 'source':
        # Reasoning projections and compiled pages cannot corroborate their own conclusions.
        if key.startswith(('state_observation/', 'state_rule/')): return None
        row = conn.execute('''SELECT s.*,r.content FROM knowledge_sources s
            JOIN source_revisions r ON r.revision_uid=s.revision_uid
            WHERE s.source_key=? AND s.active=1 AND s.enabled=1''', (key,)).fetchone()
        if not row: return None
        if source_views is not None:
            actual = source_views.get(key)
            if actual is None or digest(actual) != row['fingerprint']: return None
        text, team, scope = row['content'], row['timeline_id'], row['visibility']
        revision, kind = row['revision_uid'], row['kind']
    else:
        return None
    if not allowed(scope, team, viewer, timeline_id): return None
    return dict(source_id=identifier, text=text, kind=kind, revision=revision or digest(text))


def valid(conn, refs, viewer='gm', timeline_id=None, source_views=None):
    for ref in refs:
        current = resolve(conn, ref['source_id'], viewer, timeline_id, source_views)
        if current is None or current['revision'] != ref['source_revision'] or ref['quote'] not in current['text']:
            return False
    return True


def check_inputs(conn, sources, timeline_id=None):
    for item in sources:
        if item['source_id'].partition(':')[0] not in ('event', 'chat', 'source'):
            continue  # Candidate/scene text is bound by the caller's version check.
        current = resolve(conn, item['source_id'], timeline_id=timeline_id)
        if current is None or current['revision'] != item['revision']:
            raise ValueError('Evidence source changed or became unavailable: '+item['source_id'])


def bind_committed(refs, event):
    """Promote candidate quotes to the immutable committed narrative that contains them."""
    result = []
    for ref in refs:
        if ref['source_id'].partition(':')[0] not in ('event', 'chat', 'source'):
            if ref['quote'] not in event['content']:
                raise ValueError('Committed event does not contain the reviewed narrative evidence')
            start = event['content'].index(ref['quote'])
            ref = {**ref, 'source_id': 'event:'+event['event_uid'], 'source_revision': digest(event['content']),
                   'start': start, 'end': start+len(ref['quote'])}
        result.append(ref)
    return result

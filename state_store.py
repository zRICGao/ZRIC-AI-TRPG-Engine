"""Versioned reasoning records; model IO never runs in a write transaction."""
import json

TABLES = ('state_rules', 'state_observations', 'state_reasoning_runs', 'state_reasoning_jobs')


def init(conn):
    conn.execute('''CREATE TABLE IF NOT EXISTS state_rules (
        rule_key TEXT NOT NULL, revision INTEGER NOT NULL, definition TEXT NOT NULL,
        visibility TEXT NOT NULL, timeline_id INTEGER, source_event_id INTEGER NOT NULL,
        sources TEXT NOT NULL, PRIMARY KEY(rule_key,revision))''')
    conn.execute('''CREATE TABLE IF NOT EXISTS state_observations (
        uid TEXT PRIMARY KEY, entity_uid TEXT NOT NULL, state_key TEXT NOT NULL,
        kind TEXT NOT NULL, observation TEXT NOT NULL, sources TEXT NOT NULL,
        visibility TEXT NOT NULL, timeline_id INTEGER, source_event_id INTEGER NOT NULL,
        effective_tick INTEGER NOT NULL, current_write INTEGER NOT NULL DEFAULT 0)''')
    conn.execute('''CREATE TABLE IF NOT EXISTS state_reasoning_runs (
        uid TEXT PRIMARY KEY, operation_key TEXT UNIQUE NOT NULL, epoch TEXT NOT NULL,
        state_token TEXT NOT NULL, request_hash TEXT NOT NULL, status TEXT NOT NULL,
        payload TEXT NOT NULL, event_id INTEGER, created_at TEXT NOT NULL)''')
    conn.execute('''CREATE TABLE IF NOT EXISTS state_reasoning_jobs (
        event_id INTEGER PRIMARY KEY, status TEXT NOT NULL DEFAULT 'pending',
        attempts INTEGER NOT NULL DEFAULT 0, last_error TEXT NOT NULL DEFAULT '')''')
    conn.execute('CREATE INDEX IF NOT EXISTS idx_observation_entity ON state_observations(entity_uid,state_key)')


def epoch(conn):
    return conn.execute("SELECT value FROM system_state WHERE key='world_epoch'").fetchone()[0]


def rules(conn, viewer='gm', timeline_id=None, source_views=None):
    from knowledge import allowed
    from state_evidence import valid
    rows = conn.execute('''SELECT r.*,e.valid AS event_valid FROM state_rules r LEFT JOIN world_events e ON e.id=r.source_event_id
        ORDER BY r.revision DESC''').fetchall()
    latest = {}
    for r in rows:
        # Select the latest revision before visibility filtering; never resurrect an old rule.
        if r['rule_key'] not in latest:
            latest[r['rule_key']] = dict(r)
    return {key: {**r, 'definition': json.loads(r['definition']), 'sources': json.loads(r['sources'])}
            for key, r in latest.items() if r['event_valid'] and allowed(r['visibility'], r['timeline_id'], viewer, timeline_id)
            and valid(conn, json.loads(r['sources']), viewer, timeline_id, source_views)}


def observations(conn, viewer='gm', timeline_id=None, entity_uid=None, state_key=None, source_views=None):
    from knowledge import allowed
    from state_evidence import valid
    filters, parameters = ['e.valid=1'], []
    for column, value in (('entity_uid', entity_uid), ('state_key', state_key)):
        if value is not None:
            filters.append('o.'+column+'=?'); parameters.append(value)
    rows = conn.execute('SELECT o.* FROM state_observations o JOIN world_events e ON e.id=o.source_event_id WHERE '
                        +' AND '.join(filters)+' ORDER BY o.effective_tick DESC,o.source_event_id DESC,o.rowid DESC', parameters)
    return [{**dict(r), 'observation': json.loads(r['observation']), 'sources': json.loads(r['sources'])}
            for r in rows if allowed(r['visibility'], r['timeline_id'], viewer, timeline_id)
            and valid(conn, json.loads(r['sources']), viewer, timeline_id, source_views)]


def enqueue(conn, event_id):
    conn.execute('INSERT OR IGNORE INTO state_reasoning_jobs(event_id) VALUES(?)', (event_id,))


def projections(conn, source_views=None):
    """Original quoted evidence and accepted metadata, never another model-made fact copy."""
    for r in observations(conn, source_views=source_views):
        item = r['observation']
        body = json.dumps({'kind': r['kind'], 'effective_tick': r['effective_tick'],
                           'historical_record': True, 'observation': item,
                           'sources': r['sources']}, ensure_ascii=False)
        yield dict(key='state_observation/'+r['uid'], title=r['state_key']+' · '+r['kind'],
                   body=body, kind='history', scope=r['visibility'], team=r['timeline_id'],
                   entity=r['entity_uid'], events=[r['source_event_id']], tick=r['effective_tick'])
    for key, r in rules(conn, source_views=source_views).items():
        yield dict(key='state_rule/'+key, title=r['definition']['description'],
                   body=json.dumps({'revision': r['revision'], 'rule': r['definition'], 'sources': r['sources']}, ensure_ascii=False),
                   kind='rules', scope=r['visibility'], team=r['timeline_id'], events=[r['source_event_id']])

"""DM inspection and explicit interpretation of existing event evidence."""
import json
from contextlib import closing
from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field, model_validator
from character_cards import require_dm
from database import connect_db, atomic
from state_protocol import Query

router = APIRouter(tags=['状态推理'], dependencies=[Depends(require_dm)])
_db_file = ''


def configure(db_file):
    global _db_file
    _db_file = db_file


class QueryRequest(BaseModel):
    query: Query | None = None
    expression: dict | None = None
    viewer: str = 'gm'
    timeline_id: int | None = None


@router.post('/api/world/reasoning/query')
def query_state(req: QueryRequest):
    from state_query import query, snapshot
    from state_rules import evaluate
    with closing(connect_db(_db_file)) as conn:
        try:
            return {'status': 'success',
                    'state': query(conn, req.query.model_dump(), viewer=req.viewer, timeline_id=req.timeline_id) if req.query else None,
                    'logic': evaluate(req.expression, snapshot(conn, viewer=req.viewer, timeline_id=req.timeline_id)) if req.expression else None}
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc


class AnalyzeRequest(BaseModel):
    event_id: int | None = None
    source_key: str | None = None
    operation_key: str = Field(min_length=1)
    current_write: bool = False

    @model_validator(mode='after')
    def one_source(self):
        if (self.event_id is None) == (self.source_key is None):
            raise ValueError('Specify exactly one event_id or source_key')
        return self


@router.post('/api/world/reasoning/analyze')
def analyze(req: AnalyzeRequest):
    from state_reasoning import event_sources, review
    from world import state_token
    with closing(connect_db(_db_file)) as conn:
        try:
            if req.event_id is not None:
                event, sources = event_sources(conn, req.event_id)
                timeline_id = event['timeline_id']
            else:
                from state_evidence import resolve
                item = resolve(conn, 'source:'+req.source_key)
                if item is None: raise ValueError('Source is unavailable or is a reasoning projection')
                sources = [item]
                timeline_id = conn.execute('SELECT timeline_id FROM knowledge_sources WHERE source_key=?', (req.source_key,)).fetchone()[0]
            result = review(conn, sources, operation_key='manual-state:'+req.operation_key,
                            source_event_id=req.event_id, current_write=req.current_write, timeline_id=timeline_id)
            return {**result, 'state_token': state_token(conn)}
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc


class CommitRequest(BaseModel):
    run_id: str
    operation_key: str = Field(min_length=1)
    expected_token: str


@router.post('/api/world/reasoning/commit')
def commit(req: CommitRequest):
    from state_reasoning import commit_review
    from world import record_event, state_token, encode, refresh_wiki
    with closing(connect_db(_db_file)) as conn:
        try:
            with atomic(conn):
                row = conn.execute('SELECT * FROM state_reasoning_runs WHERE uid=?', (req.run_id,)).fetchone()
                if not row: raise HTTPException(404, '找不到状态解析记录')
                previous = conn.execute('SELECT id,payload FROM world_events WHERE operation_key=?', ('state-interpret:'+req.operation_key,)).fetchone()
                if previous:
                    result = json.loads(previous['payload'])
                    if result.get('run_id') != req.run_id: raise HTTPException(409, '操作键已用于其他解析')
                    return {**result, 'status': 'already_applied', 'event_id': previous['id']}
                if row['state_token'] != state_token(conn) or req.expected_token != row['state_token']:
                    raise HTTPException(409, '世界已变化，需要重新解析')
                payload = json.loads(row['payload'])
                event_id = record_event(conn, 'state_interpretation', '模型解析与状态规则判定',
                                        {'run_id': req.run_id}, payload['timeline_id'], 'state-interpret:'+req.operation_key)
                result = commit_review(conn, req.run_id, event_id)
                conn.execute('UPDATE world_events SET payload=? WHERE id=?', (encode(result), event_id))
                refresh_wiki(conn)
                return {**result, 'event_id': event_id, 'state_token': state_token(conn)}
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc


@router.get('/api/world/reasoning/runs/{run_id}')
def get_run(run_id: str):
    with closing(connect_db(_db_file)) as conn:
        row = conn.execute('SELECT * FROM state_reasoning_runs WHERE uid=?', (run_id,)).fetchone()
        if not row: raise HTTPException(404, '找不到状态解析记录')
        return {**dict(row), 'payload': json.loads(row['payload'])}


@router.get('/api/world/reasoning/rules')
def get_rules(viewer: str = 'gm', timeline_id: int | None = None):
    from state_store import rules
    with closing(connect_db(_db_file)) as conn:
        return {'status': 'success', 'rules': rules(conn, viewer, timeline_id)}


class IndexRequest(BaseModel):
    event_ids: list[int] = Field(min_length=1, max_length=500)


@router.get('/api/world/reasoning/jobs')
def get_jobs():
    with closing(connect_db(_db_file)) as conn:
        return {'jobs': [dict(r) for r in conn.execute('SELECT * FROM state_reasoning_jobs ORDER BY event_id DESC LIMIT 200')]}


@router.post('/api/world/reasoning/index')
def index_events(req: IndexRequest):
    from state_store import enqueue
    with closing(connect_db(_db_file)) as conn, atomic(conn):
        for event_id in req.event_ids:
            if not conn.execute('SELECT id FROM world_events WHERE id=? AND valid=1', (event_id,)).fetchone():
                raise HTTPException(404, '来源事件不存在')
            enqueue(conn, event_id)
            conn.execute("UPDATE state_reasoning_jobs SET status='pending',last_error='' WHERE event_id=? AND status='failed'", (event_id,))
    return {'status': 'queued', 'events': req.event_ids}

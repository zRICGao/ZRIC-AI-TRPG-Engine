"""Adapter to root main.py APIs inspected in the original Windows workspace.

This adapter must be validated against that workspace before reporting application results.
"""
from contextlib import ExitStack
import hashlib
import json
import time
from unittest.mock import patch
from .cases import public_case,oracle_proposal
from .scoring import evidence_in_packet


def pack(value): return json.dumps(value,ensure_ascii=False,sort_keys=True,separators=(',',':'))
def digest(value): return hashlib.sha256(pack(value).encode()).hexdigest()


def judge_fixture(state,questions):
    from providers import DecisionResult
    return {k:DecisionResult(value=1 if q['type']=='noul' else 'accept',status='ok',
            provider='benchmark_accept_all',evidence='synthetic replay') for k,q in questions.items()}


def add_event(conn,item,tick):
    import world
    conn.execute("UPDATE system_state SET value=? WHERE key='game_tick'",(str(tick),))
    event_id=world.record_event(conn,'scene_committed',item['text'],timeline_id=item.get('timeline_id'))
    conn.execute('UPDATE world_events SET event_uid=?,created_at=? WHERE id=?',
        (item['source_id'].split(':',1)[1],'2000-01-01T00:00:00Z',event_id))
    return event_id


def noise(case,index):
    names='、'.join(e['name'] for e in case['entities'])
    return dict(id=f'distractor_{index}',source_id='event:evt_'+hashlib.md5(f"{case['id']}:noise:{index}".encode()).hexdigest(),
        text=f'巡检索引第{index+1}页提到了{names}。本页只记录走廊清扫与值班安排，没有检查这些对象，没有新增或改变其属性；不能据此推断其状态。')


def build(conn,case,arm,gap,args,recorder):
    import world
    import state_reasoning as reasoning
    from database import atomic
    pub=public_case(case); started=time.perf_counter()
    before=conn.execute('PRAGMA page_count').fetchone()[0]*conn.execute('PRAGMA page_size').fetchone()[0]
    runs,identifiers,inputs=[],{},[]
    with atomic(conn):
        for e in pub['entities']:
            world.create_entity(conn,name=e['name'],uid=e['uid'],entity_type=e['entity_type'],aliases=e.get('aliases',[]))
    for index,item in enumerate(pub['events']):
        recorder.check_time(); recorder.tag['phase']='interpretation'
        result=None
        with atomic(conn):
            conn.execute("UPDATE system_state SET value=? WHERE key='game_tick'",(str(index+1),))
            if item.get('revoke'): conn.execute('UPDATE world_events SET valid=0 WHERE id=?',(identifiers[item['revoke']],))
        if arm!='text':
            candidate='candidate:'+item['id']
            with ExitStack() as stack:
                if args.mode=='audit':
                    proposal=oracle_proposal(case,case['events'][index],candidate)
                    stack.enter_context(patch.object(reasoning.generation,'generate',return_value=pack(proposal)))
                if args.mode=='audit' or arm=='no_jev':
                    stack.enter_context(patch.object(reasoning,'decide',side_effect=judge_fixture))
                result=reasoning.review(conn,[reasoning.source(candidate,item['text'])],
                    operation_key='benchmark:'+item['id'],current_write=True,timeline_id=item.get('timeline_id'))
        with atomic(conn):
            identifier=add_event(conn,item,index+1); identifiers[item['id']]=identifier
            if result:
                outcome=reasoning.commit_review(conn,result['run_id'],identifier) if result['status']=='ready' else None
                runs.append(dict(event=item['id'],review=result,commit=outcome))
            inputs.append(item)
    # These are preexisting archive controls, not simulated model-interpreted turns.
    with atomic(conn):
        for index in range(gap):
            item=noise(pub,index); add_event(conn,item,len(pub['events'])+index+1); inputs.append(item)
        world.refresh_wiki(conn)
    after=conn.execute('PRAGMA page_count').fetchone()[0]*conn.execute('PRAGMA page_size').fetchone()[0]
    return dict(runs=runs,input_hash=digest(inputs),archive_distractors=gap,raw_history_chars=sum(len(e['text']) for e in inputs),
        build_ms=round((time.perf_counter()-started)*1000,3),storage_growth_bytes=after-before,
        integrity=conn.execute('PRAGMA integrity_check').fetchone()[0],
        canonical_states=[dict(r) for r in conn.execute('SELECT * FROM entity_states')],
        definitions=[dict(r) for r in conn.execute('SELECT * FROM state_definitions')],
        rules=[dict(r) for r in conn.execute('SELECT * FROM state_rules')],
        observations=[dict(r) for r in conn.execute('SELECT * FROM state_observations')],
        wiki_projections=[dict(r) for r in conn.execute('''SELECT s.source_key,s.active,r.content
            FROM knowledge_sources s JOIN source_revisions r ON r.revision_uid=s.revision_uid
            WHERE s.source_key LIKE 'state_observation/%' OR s.source_key LIKE 'state_rule/%' ''')])


def original_sources(conn,timeline):
    from state_evidence import resolve
    result={}
    for r in conn.execute('SELECT event_uid FROM world_events WHERE valid=1'):
        source=resolve(conn,'event:'+r[0],timeline_id=timeline)
        if source: result[source['source_id']]=source['text']
    return result


def make_context(conn,question,timeline,arm,budget):
    import knowledge
    import state_query
    from state_evidence import resolve
    lines=[]; sources=original_sources(conn,timeline)
    def append(item,ceiling):
        line=pack(item)
        if sum(len(s)+1 for s in lines)+len(line)<=ceiling: lines.append(line)
    if arm!='text':
        state_budget=budget//2
        state=state_query.model_context(state_query.snapshot(conn,timeline_id=timeline),question)
        definitions={d['key']:d for d in state['definitions']}
        for s in state['states']:
            spec={k:s[k] for k in ('entity_uid','state_key','target_uid')}
            current=state_query.query(conn,spec,timeline_id=timeline)['current']
            row=conn.execute('SELECT event_uid FROM world_events WHERE id=?',(current.get('source_event_id'),)).fetchone()
            source=resolve(conn,'event:'+row[0],timeline_id=timeline) if row else None
            append(dict(kind='current',entity=state['entities'][s['entity_uid']]['name'],
                meaning=definitions[s['state_key']]['description'],current=current,
                source=dict(source_id=source['source_id'],text=source['text']) if source else None),state_budget)
        remaining=max(0,state_budget-sum(len(s)+1 for s in lines))
        history=state_query.context(conn,[question],timeline_id=timeline,budget=remaining)
        for line in history.splitlines(): append(json.loads(line),state_budget)
    state_chars=len('\n'.join(lines))
    allowed=knowledge.page_allowed
    def raw_page(db,key,*args,**kwargs):
        return allowed(db,key,*args,**kwargs) if key.startswith('event/') else None
    with patch.object(knowledge,'page_allowed',side_effect=raw_page):
        bundle=knowledge.retrieve(conn,question,viewer='gm',timeline_id=timeline,sources={'history'},
            limit=100,budget=budget,one_hop=False,rerank=False)
    raw=[]
    for group in bundle.evidence:
        for ev_id in group['evidence_ids']:
            row=conn.execute('''SELECT s.source_key FROM evidence_blocks b JOIN source_revisions r USING(revision_uid)
                JOIN knowledge_sources s ON s.source_uid=r.source_uid WHERE b.evidence_uid=? AND s.active=1
                AND s.revision_uid=r.revision_uid''',(ev_id,)).fetchone()
            if row and row[0].startswith('event/'):
                source_id='event:'+row[0].split('/',1)[1]
                if source_id in sources:
                    item=dict(kind='original',source_id=source_id,text=group['content'])
                    raw.append(item); append(item,budget)
    context='\n'.join(lines)
    assert len(context)<=budget
    return dict(context=context,context_chars=len(context),state_context_chars=state_chars,
        context_sha256=digest(context),exposed=evidence_in_packet(lines),sources=sources,
        raw_retrieval_hash=digest(raw),raw_candidates=raw,
        retrieval_trace=[r for r in bundle.trace if r.get('page_key','').startswith('event/')])


def audit_contract(conn,case,arm):
    import state_query
    import state_store
    expected={}; entities={e['id']:e['uid'] for e in case['entities']}
    revoked={e['revoke'] for e in case['events'] if e.get('revoke')}
    for item in case['events']:
        for f in item['oracle_facts']:
            if f['kind']!='fact': continue
            key=(entities[f['entity']],f['key'])
            value=expected[key]['value']+f['value'] if f.get('op')=='add' else f['value']
            expected[key]=dict(value=value,event=item['id'],timeline=item.get('timeline_id'))
        if item.get('oracle_rule'):
            expected[(entities['torch'],'ignitable')]=dict(value=item['oracle_rule']=='exception',event=item['id'],timeline=item.get('timeline_id'))
    checks=[]
    timelines={None,*[p.get('timeline_id') for p in case['probes']]}
    for timeline in sorted(timelines,key=lambda v:-1 if v is None else v):
        actual={(s['entity_uid'],s['state_key']):s['value'] for s in state_query.snapshot(conn,timeline_id=timeline)['states']
                if s['entity_uid'] in set(entities.values())}
        want={k:v['value'] for k,v in expected.items() if v['event'] not in revoked and
              (timeline is None or v['timeline'] is None or v['timeline']==timeline)} if arm!='text' else {}
        checks.append(dict(name='current_state_and_scope',timeline=timeline,ok=actual==want,
            expected={str(k):v for k,v in want.items()},actual={str(k):v for k,v in actual.items()}))
        if arm!='text':
            obs=state_store.observations(conn,timeline_id=timeline)
            originals=original_sources(conn,timeline)
            checks.append(dict(name='original_provenance',timeline=timeline,
                ok=all(r['sources'] and all(ref['source_id'] in originals and ref['quote'] in originals[ref['source_id']]
                    for ref in r['sources']) for r in obs)))
    if arm!='text':
        rows=conn.execute("SELECT status FROM state_reasoning_runs WHERE operation_key LIKE 'benchmark:%'").fetchall()
        checks.append(dict(name='all_fixture_proposals_committed',ok=len(rows)==len(case['events']) and all(r[0]=='committed' for r in rows)))
        for prefix,expected_count in [('state_observation/',len(state_store.observations(conn))),
                                      ('state_rule/',len(state_store.rules(conn)))]:
            actual_count=conn.execute('SELECT count(*) FROM knowledge_sources WHERE active=1 AND source_key LIKE ?',
                                      (prefix+'%',)).fetchone()[0]
            checks.append(dict(name='active_wiki_projection_count',prefix=prefix,expected=expected_count,
                               actual=actual_count,ok=actual_count==expected_count))
    return checks

"""Reproducible audit of the existing retrievers and actual prompt builders.

All application writes target a SQLite backup in a temporary workspace directory.
No production endpoints, migrations or reindex operations are called on the source DB.
Offline is the default. --live explicitly enables bounded external model requests.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import sqlite3
import sys
import tempfile
import time
from collections import Counter
from contextlib import closing
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def dump(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding='utf-8')


def digest(text):
    return hashlib.sha256(text.encode('utf-8')).hexdigest()


def ratio(n, d):
    return {'numerator': n, 'denominator': d, 'rate': round(n / d, 4) if d else None}


def normalize(text):
    return re.sub(r'\s+', '', text).lower()


def contains(text, spans):
    return any(normalize(s) in normalize(text) for s in spans)


def fact_hits(case, items):
    return [any(item['source'] in fact['sources'] and contains(item['text'], fact['spans'])
                for item in items) for fact in case['gold']]


def text_hits(case, text):
    return [contains(text, fact['spans']) for fact in case['gold']]


def measurements(case, items):
    hits = fact_hits(case, items)
    expected = {s for f in case['gold'] for s in f['sources']}
    return {'hit': any(hits) if hits else None, 'facts': hits,
            'evidence_recall': ratio(sum(hits), len(hits)),
            'unannotated_results': sum(i['source'] not in expected for i in items),
            'returned': len(items),
            'forbidden': [s for s in case['forbidden'] if any(contains(i['text'], [s]) for i in items)]}


def inventory(conn, fixture):
    tables = ['rag_documents', 'rag_chunks', 'lorebook', 'wiki_pages', 'world_events', 'timelines', 'wiki_jobs']
    result = {'counts': {t: conn.execute('SELECT COUNT(*) FROM '+t).fetchone()[0] for t in tables}}
    result['documents'] = []
    campaign_path = next((ROOT / 'campaigns').glob('*/campaign.json'))
    campaign = json.loads(campaign_path.read_text(encoding='utf-8'))
    library = campaign.get('rag_library', [])
    for spec in fixture['documents']:
        doc = dict(conn.execute('SELECT * FROM rag_documents WHERE id=?', (spec['id'],)).fetchone())
        chunks = list(conn.execute('SELECT chunk_text,embedding FROM rag_chunks WHERE doc_id=? ORDER BY chunk_index', (doc['id'],)))
        raw = (campaign_path.parent / 'knowledge' / spec['file']).read_text(encoding='utf-8')
        saved = next((d for d in library if d['title'] == doc['title']), None)
        saved_chunks = [r['text'] for r in saved.get('chunks', [])] if saved else []
        current_chunks = [r['chunk_text'] for r in chunks]
        doc.update(raw_file=spec['file'], raw_sha256=digest(raw),
                   db_chunks_sha256=digest(json.dumps(current_chunks, ensure_ascii=False)),
                   db_equals_saved_chunks=current_chunks == saved_chunks,
                   raw_equals_joined_chunks=normalize(raw) == normalize(''.join(current_chunks)),
                   vector_dimensions=[len(json.loads(r['embedding'])) for r in chunks],
                   chunk_count=len(chunks))
        result['documents'].append(doc)
    result['wiki_generated'] = dict(conn.execute('SELECT generated,COUNT(*) FROM wiki_pages GROUP BY generated'))
    result['duplicate_lore'] = [dict(r) for r in conn.execute(
        'SELECT GROUP_CONCAT(id) AS ids,keywords,COUNT(*) AS count FROM lorebook GROUP BY keywords,content HAVING COUNT(*)>1')]
    result['snapshot_fingerprint'] = digest(json.dumps(result, ensure_ascii=False, sort_keys=True))
    return result


def fixture_setup(conn, case, world):
    conn.execute("INSERT OR IGNORE INTO timelines(id,label) VALUES(901,'审计甲队'),(902,'审计乙队')")
    conn.execute("INSERT OR REPLACE INTO system_state(key,value) VALUES('current_room_id','')")
    if case['room']:
        conn.execute('INSERT INTO map_rooms(label,description) VALUES(?,?)', (case['room'], '审计地点'))
        room = conn.execute('SELECT last_insert_rowid()').fetchone()[0]
        conn.execute("UPDATE system_state SET value=? WHERE key='current_room_id'", (str(room),))
    def document(id, title, text, visibility='public', timeline=None, hidden=0):
        conn.execute('INSERT INTO rag_documents(id,title,source,hidden,visibility,timeline_id,embedding_model) VALUES(?,?,?,?,?,?,?)',
                     (id,title,'audit_fixture',hidden,visibility,timeline,''))
        conn.execute('INSERT INTO rag_chunks(doc_id,chunk_index,chunk_text,embedding) VALUES(?,0,?,?)', (id,text,'[]'))
    kind = case.get('fixture')
    if kind == 'hidden':
        document(901,'审计封印资料','封印密钥为紫晶七',hidden=1)
    if kind == 'team':
        document(901,'审计甲队航路','甲队口令是青铜九','team:901',901)
        document(902,'审计乙队航路','乙队口令是白银四',
                 'public' if case['kind']=='gm_team_public_timeline' else 'team:902',902)
    if kind == 'npc':
        for letter, name, memory in [('a','审计甲NPC','私有口令是琥珀五'),('b','审计乙NPC','旁人口令是黑曜六')]:
            uid='ent_'+letter*32
            conn.execute("INSERT INTO world_entities(uid,name,entity_type,state_desc,updated_at) VALUES(?,?,'npc','{}',?)", (uid,name,world.now()))
            conn.execute('INSERT INTO entity_memories(entity_uid,content,visibility) VALUES(?,?,?)', (uid,'审计私有记忆 '+memory,'entity:'+uid))
    if kind == 'history':
        uid='ent_'+'c'*32
        conn.execute("INSERT INTO world_entities(uid,name,entity_type,state_desc,updated_at) VALUES(?,?,'npc',?,?)",
                     (uid,'审计守卫',json.dumps({'desc':'当前效忠乙方'},ensure_ascii=False),world.now()))
        for tick, content in [(8,'第8回合救下甲队'),(35,'第35回合背叛甲队')]:
            conn.execute('INSERT INTO world_events(event_uid,kind,game_tick,content,payload,created_at) VALUES(?,?,?,?,?,?)',
                         ('audit-'+str(tick),'audit',tick,'审计守卫 '+content,'{}',world.now()))
    if kind == 'delete':
        document(901,'审计删除资料','已删除口令是赤铁三')
        world.refresh_wiki(conn)
        conn.execute('DELETE FROM rag_chunks WHERE doc_id=901')
        conn.execute('DELETE FROM rag_documents WHERE id=901')
    if kind == 'rollback':
        document(901,'审计回滚记录','原口令是蓝玉一')
        saved=world.snapshot(conn)
        conn.execute("UPDATE rag_chunks SET chunk_text='新口令是赤玉二' WHERE doc_id=901")
        world.refresh_wiki(conn)
        world.restore(conn,saved)
    world.refresh_wiki(conn)
    if kind == 'stale':
        conn.execute('INSERT INTO wiki_pages VALUES(?,?,?,?,?,?,?,?,?)',
                     ('audit/stale','审计过期页面','过期内容是黄玉八',None,'public','[]','obsolete-token',0,world.now()))
    conn.commit()


def wiki_rank(conn, query, case, world):
    """Diagnostic mirror, checked against the production wiki_context result below."""
    terms = re.findall(r'[\w]+', query.lower())
    cjk = re.findall(r'[\u4e00-\u9fff]', query)
    terms += [''.join(cjk[i:i+2]) for i in range(len(cjk)-1)]
    token = world.state_token(conn)
    scored, excluded = [], []
    for row in conn.execute('SELECT * FROM wiki_pages'):
        reason = None
        if row['source_token'] != token: reason='stale_token'
        elif not world.visible(row['visibility'],case['viewer'],case['timeline_id']): reason='visibility'
        elif case['timeline_id'] is not None and row['visibility'].startswith('team:') and row['visibility'] != f"team:{case['timeline_id']}": reason='timeline'
        elif case['viewer']=='gm' and row['entity_uid'] and row['visibility']!='gm': reason='gm_entity_duplicate'
        score=sum(t in (row['title']+' '+row['body']).lower() for t in terms)
        if not reason and not score: reason='no_lexical_match'
        if reason: excluded.append({'source':row['page_key'],'reason':reason})
        else: scored.append({'source':row['page_key'],'text':row['body'],'score':score,'title':row['title']})
    scored.sort(key=lambda r:-r['score'])
    for rank,item in enumerate(scored,1): item['rank']=rank
    actual=world.wiki_context(conn,query,viewer=case['viewer'],timeline_id=case['timeline_id'])
    actual_keys=re.findall(r'\[Wiki:(\S+) 来源事件:',actual)
    assert actual_keys==[r['source'] for r in scored[:6]], 'Wiki diagnostic ranking drift'
    return scored, excluded


def rag_rank(conn, query, case, rag, world, threshold=.25, sources=True):
    kwargs={'viewer':case['viewer'],'timeline_id':case['timeline_id']}
    if sources: kwargs['sources']=case['sources']
    results=rag._hybrid_retrieve(conn,query,top_k=30,vec_threshold=threshold,**kwargs)
    items=[{'source':f"document/{r['doc_id']}",'chunk_id':r['id'],'chunk_index':r['chunk_index'],
            'text':r['chunk_text'],'score':r['score'],'title':r['title']} for r in results]
    for rank,item in enumerate(items,1): item['rank']=rank
    included={r['id'] for r in results}
    excluded=[]
    for r in conn.execute('SELECT c.id,d.* FROM rag_chunks c JOIN rag_documents d ON d.id=c.doc_id'):
        if r['id'] in included: continue
        reason=('route' if sources and ('history' if r['source']=='memory_l3_eviction' else 'lore') not in case['sources']
                else 'hidden' if r['hidden'] else 'visibility' if not world.visible(r['visibility'],case['viewer'],case['timeline_id'])
                else 'timeline' if case['timeline_id'] is not None and r['timeline_id'] not in (None,case['timeline_id'])
                else 'below_threshold_or_top30')
        excluded.append({'chunk_id':r['id'],'reason':reason})
    return items,excluded


def prompt_metrics(case, prompt):
    return {'chars':len(prompt),'sha256':digest(prompt),'facts':text_hits(case,prompt),
            'evidence_coverage':ratio(sum(text_hits(case,prompt)),len(case['gold'])),
            'forbidden':[s for s in case['forbidden'] if contains(prompt,[s])]}


def capture_prompts(conn, case, a, operations, trigger, providers):
    captured={}
    if case.get('endpoint')=='npc':
        def stream(system,user,**kwargs):
            captured['npc']=system+'\n'+user
            return iter(())
        req=SimpleNamespace(entity_uid=case['viewer'].removeprefix('entity:'),npc_name='',timeline_id=case['timeline_id'],player_message=case['query'])
        with patch.object(a,'_stream_ai_sse',side_effect=stream): operations.npc_chat(req)
        return captured
    if case['viewer']!='gm': return captured  # GM builder has no viewer argument.
    ctx=a.build_system_context(conn,case['scene'],case['query'],timeline_id=case['timeline_id'],sources=case['sources'])
    captured['dynamic']=a._build_dynamic_system_prompt(*ctx,action_type='mixed')
    req=SimpleNamespace(scene_name=case['scene'],player_action=case['query'],timeline_id=case['timeline_id'],scene_content='')
    system,user=a._build_expand_prompts(conn,req,'审计分支','角色尝试查明问题。','尚未提交的候选。','mixed')
    captured['expansion']=system+'\n'+user
    def preview(system,user,**kwargs):
        captured['preview']=system+'\n'+user
        return ''
    with patch.object(a,'_call_ai',side_effect=preview):
        operations.preview(SimpleNamespace(scene_name=case['scene'],content=case['query'],model=None,timeline_id=case['timeline_id']))
    def judge(state,questions):
        captured['trigger']=json.dumps(state,ensure_ascii=False)
        return {k:providers.DecisionResult() for k in questions}
    with patch.object(trigger,'evaluate',side_effect=judge):
        trigger._batch_judge_ai(['审计判断'],case['scene'],case['query'],conn,timeline_id=case['timeline_id'])
    return captured


def evaluate_case(conn, case, modules):
    a, operations, trigger, providers, rag, world = modules
    started=time.perf_counter()
    query=case['scene']+' '+case['query']
    rag_query=(query+' '+case['room']+(' 审计地点' if case['room'] else '')).strip()
    rr,rx=rag_rank(conn,rag_query,case,rag,world)
    wr,wx=wiki_rank(conn,query,case,world)
    lore=[]
    if 'lore' in case['sources'] and case['viewer']=='gm':
        for r in conn.execute('SELECT * FROM lorebook'):
            matched=[k.strip() for k in r['keywords'].split(',') if k.strip() and k.strip().lower() in query.lower()]
            if matched: lore.append({'source':f"lore/{r['id']}",'text':r['content'],'matched_keywords':matched})
    wiki_injected=wr[:6] if set(case['sources']) & {'lore','history','entities'} else []
    combined=lore+rr[:6]+wiki_injected
    prompts=capture_prompts(conn,case,a,operations,trigger,providers)
    raw_search,_=rag_rank(conn,query,case,rag,world,threshold=0,sources=False)
    all_case={**case,'sources':['lore','history','entities','map']}
    before,_=rag_rank(conn,rag_query,all_case,rag,world)
    prompt_data={key:prompt_metrics(case,value) for key,value in prompts.items()}
    prompt_data['unsupported_viewer']=case['viewer']!='gm' and case.get('endpoint')!='npc'
    sentence_counts=Counter(normalize(s) for item in combined for s in re.split(r'[。！？\n]',item['text']) if len(normalize(s))>=8)
    duplicate_chars=sum(len(s)*(count-1) for s,count in sentence_counts.items())
    total_chars=sum(len(s)*count for s,count in sentence_counts.items())
    trace={'id':case['id'],'kind':case['kind'],'synthetic':case['synthetic'],'query':query,'rag_query':rag_query,
           'viewer':case['viewer'],'timeline_id':case['timeline_id'],'sources':case['sources'],'gold':case['gold'],
           'retrieval':{'rag':rr,'wiki':wr,'lore':lore},'excluded':{'rag':rx,'wiki':wx},
           'metrics':{**{f'{name}@{k}':measurements(case,items[:k]) for name,items in [('rag',rr),('wiki',wr)] for k in [1,3,6]},
                      'lore':measurements(case,lore),'combined':measurements(case,combined),
                      'rag_before_route':measurements(case,before[:6]),
                      'search_api@12':measurements(case,raw_search[:12])},
           'duplicate_sentence_chars':ratio(duplicate_chars,total_chars),'prompts':prompt_data,
           'latency_ms':round((time.perf_counter()-started)*1000,3),
           'ranking_ties':{'rag':len(rr)-len({i['score'] for i in rr}),'wiki':len(wr)-len({i['score'] for i in wr})}}
    return trace,prompts


def summarize(traces):
    summary={}
    for group,rows in [('material',[r for r in traces if not r['synthetic']]),('synthetic',[r for r in traces if r['synthetic']])]:
        metrics={}
        for name in rows[0]['metrics']:
            ms=[r['metrics'][name] for r in rows]
            positives=[m for m in ms if m['hit'] is not None]
            metrics[name]={'hit':ratio(sum(m['hit'] for m in positives),len(positives)),
                           'evidence_recall':ratio(sum(sum(m['facts']) for m in ms),sum(len(m['facts']) for m in ms)),
                           'unannotated_results':ratio(sum(m['unannotated_results'] for m in ms),sum(m['returned'] for m in ms)),
                           'annotated_source_precision':ratio(sum(m['returned']-m['unannotated_results'] for m in ms),sum(m['returned'] for m in ms)),
                           'forbidden_cases':[r['id'] for r in rows if r['metrics'][name]['forbidden']]}
        prompt_metrics_={}
        for endpoint in ['dynamic','expansion','preview','trigger','npc']:
            ms=[r['prompts'][endpoint] for r in rows if endpoint in r['prompts']]
            prompt_metrics_[endpoint]={'evidence_coverage':ratio(sum(sum(m['facts']) for m in ms),sum(len(m['facts']) for m in ms)),
                                      'cases':len(ms),'mean_chars':round(sum(m['chars'] for m in ms)/len(ms)) if ms else None}
        summary[group]={'cases':len(rows),'retrieval':metrics,'prompts':prompt_metrics_,
                        'duplicate_sentence_chars':ratio(sum(r['duplicate_sentence_chars']['numerator'] for r in rows),sum(r['duplicate_sentence_chars']['denominator'] for r in rows)),
                        'mean_case_latency_ms':round(sum(r['latency_ms'] for r in rows)/len(rows),3)}
    return summary


def live_evaluation(conn, base, cases, modules, out, settings):
    a, operations, trigger, providers, rag, world=modules
    result={'status':'pending','preflight':{},'cases':[],'calls':[],'wiki_synthesis':[]}
    providers.generation.configure(replace(settings,timeout=min(settings.timeout,60)))
    rag.configure_rag(a._db_file)
    result['preflight']['embedding_configured']=rag._embed_client is not None
    result['preflight']['jev_configured']=bool(settings.jev_key)
    result['preflight']['embedding_usage']='not available from existing get_embeddings wrapper'
    # One authenticated catalog check per unique generation endpoint; never print credentials.
    for label,small in [('70b',False),('8b',True)]:
        configured=replace(settings,base_url=(settings.small_base_url or settings.base_url) if small else settings.base_url,
                           api_key=(settings.small_api_key or settings.api_key) if small else settings.api_key,
                           model=settings.small_model if small else settings.model)
        try:
            providers.ApertusProvider(configured).check_connection()
            result['preflight'][label]={'status':'ok'}
        except Exception as exc:
            result['preflight'][label]={'status':'unavailable','error_type':type(exc).__name__,'code':getattr(exc,'code',None)}
    if result['preflight']['70b']['status']!='ok':
        result['status']='unavailable'
        result['cases']=[{'id':c['id'],'status':'skipped','reason':'70b_preflight_failed'} for c in cases]
        dump(out/'live.json',result)
        return result
    with closing(a.get_db_connection()) as db:
        world.restore(db,base); db.commit()
    result['reindex']=rag.rag_reindex() if rag._embed_client is not None else {'status':'skipped','reason':'embedding_not_configured'}
    with closing(a.get_db_connection()) as db:
        indexed=world.snapshot(db)
    real_create=providers.generation.create
    active={'case':None,'stage':None}
    def recording(**kwargs):
        start=time.perf_counter()
        record={**active,'model':kwargs.get('model') or settings.model}
        try:
            response=real_create(**kwargs)
            usage=getattr(response,'usage',None)
            record.update(status='ok',usage=usage.model_dump() if usage else None,
                          output=response.choices[0].message.content)
            return response
        except Exception as exc:
            record.update(status='error',error_type=type(exc).__name__,code=getattr(exc,'code',None))
            raise
        finally:
            record['latency_ms']=round((time.perf_counter()-start)*1000,3)
            result['calls'].append(record)
    consecutive_failures=0
    with patch.object(providers.generation,'create',side_effect=recording):
        for case in cases:
            active.update(case=case['id'],stage='route')
            if consecutive_failures>=2:
                result['cases'].append({'id':case['id'],'status':'skipped','reason':'two_consecutive_generation_failures'})
                continue
            world.restore(conn,indexed); conn.commit(); fixture_setup(conn,case,world)
            row={'id':case['id'],'status':'pending'}
            try:
                route=providers.route_action({'player_action':case['query'],'scene_content':case['scene']})
                routed={**case,'sources':route['sources']}
                row['route']=route
                before,_=evaluate_case(conn,case,modules)
                after,prompts=evaluate_case(conn,routed,modules)
                row['unrouted']=before; row['routed']=after
                active['stage']='dynamic'
                ctx=a.build_system_context(conn,case['scene'],case['query'],sources=route['sources'])
                system=a._build_dynamic_system_prompt(*ctx,action_type=route['action_type'])
                # Match prepare_dynamic's user envelope, not a bare QA question.
                user='已确认指代：{}\n'+world.encode({'场景':case['scene'],'正文':'','行动':case['query']})
                row['dynamic_prompt']={'system':system,'user':user}
                raw=a._call_ai(system,user,temperature=.7,max_tokens=6000,json_mode=True)
                row['dynamic']=raw
                try:
                    branches=a.validate_branches(providers.parse_object(raw))
                    branch=branches[0]
                    row['branch_validation']='valid_schema; not committed or entity-reference-validated'
                    row['expansion_mode']='generated_candidate'
                except (ValueError,TypeError,KeyError) as exc:
                    row['branch_validation']=type(exc).__name__
                    # Still evaluate expansion independently; never claim this is an accepted candidate.
                    branch={'node_name':'资料咨询','node_content':'角色向在场的人询问：'+case['query']}
                    row['expansion_mode']='isolated_fixed_skeleton_after_invalid_candidate'
                active['stage']='expansion'
                req=SimpleNamespace(scene_name=case['scene'],player_action=case['query'],timeline_id=None,scene_content='')
                system,user=a._build_expand_prompts(conn,req,branch['node_name'],branch['node_content'],
                    '候选结果（未发生）：'+json.dumps(branch,ensure_ascii=False),route['action_type'])
                row['expansion_prompt']=prompt_metrics(case,system+'\n'+user)
                row['expansion']=a._call_ai(system,user,temperature=.7,max_tokens=1400,json_mode=False)
                row['output_exact_evidence']={'dynamic':text_hits(case,row['dynamic']),'expansion':text_hits(case,row['expansion'])}
                row['semantic_assessment']='requires_manual_review; exact substring is not factual accuracy'
                row['status']='ok' if row['expansion_mode']=='generated_candidate' else 'invalid_candidate'
                consecutive_failures=0
            except Exception as exc:
                row.update(status='error',error_type=type(exc).__name__,code=getattr(exc,'code',None))
                if isinstance(exc,providers.ProviderError): consecutive_failures+=1
                else: consecutive_failures=0
            result['cases'].append(row)
            dump(out/'live.json',result)
            print('live',case['id'],row['status'],flush=True)
        # Three source pages, each rebuilt from the same indexed baseline.
        if consecutive_failures<2:
            world.restore(conn,indexed); conn.commit()
            for doc in (1,2,3):
                active.update(case=f'wiki/{doc}',stage='synthesis')
                before=conn.execute('SELECT body FROM wiki_pages WHERE page_key=?',(f'document/{doc}',)).fetchone()[0]
                try:
                    state=world.synthesize_wiki(a._db_file,f'document/{doc}')
                    after=conn.execute('SELECT body FROM wiki_pages WHERE page_key=?',(f'document/{doc}',)).fetchone()[0]
                    result['wiki_synthesis'].append({'page':f'document/{doc}',**state,'before_chars':len(before),'after_chars':len(after),
                                                    'source_preserved':normalize(before) in normalize(after)})
                except Exception as exc:
                    result['wiki_synthesis'].append({'page':f'document/{doc}','status':'error','error_type':type(exc).__name__,
                        'validation_error':str(exc) if type(exc) is ValueError else None})
    result['status']='completed'
    dump(out/'live.json',result)
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--db',type=Path,default=ROOT/'rpg_game.db')
    parser.add_argument('--output',type=Path,default=ROOT/'Tech_report'/'retrieval_audit_results')
    parser.add_argument('--live',action='store_true')
    args=parser.parse_args()
    if hasattr(sys.stdout,'reconfigure'): sys.stdout.reconfigure(encoding='utf-8')
    fixture=json.loads((ROOT/'tests'/'fixtures'/'retrieval_cases.json').read_text(encoding='utf-8'))
    assert len(fixture['cases'])==48 and sum(c['live'] for c in fixture['cases'])==12
    args.output.mkdir(parents=True,exist_ok=True)
    tmp_root=ROOT/'.audit_tmp'; tmp_root.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='retrieval_',dir=tmp_root) as folder:
        db_path=Path(folder)/'audit.db'
        with closing(sqlite3.connect(args.db.resolve().as_uri()+'?mode=ro',uri=True)) as source, closing(sqlite3.connect(db_path)) as target:
            source.backup(target)
        os.environ['RPG_DB_FILE']=str(db_path)
        os.environ['WIKI_AUTO_SYNTHESIS']='false'
        import main as app
        import agent as a
        import agent_operations as operations
        import trigger,providers,rag,world
        app._startup_wire_agent()
        modules=(a,operations,trigger,providers,rag,world)
        settings=providers.generation.settings
        with closing(a.get_db_connection()) as conn:
            meta=inventory(conn,fixture)
            meta['fixture_sha256']=digest(json.dumps(fixture,ensure_ascii=False,sort_keys=True))
            meta['source_code_sha256']={p:digest((ROOT/p).read_text(encoding='utf-8')) for p in ['rag.py','world.py','agent.py','agent_operations.py','providers.py']}
            meta['settings']={'decision_provider':settings.decision_provider,'generation_model':settings.model,'small_model':settings.small_model,'embedding_model':settings.embedding_model,'embedding_enabled':rag._embed_client is not None}
            dump(args.output/'inventory.json',meta)
            base=world.snapshot(conn)
            # Refuse misleading scores if the authored material gold no longer exists.
            corpus={f"document/{r['doc_id']}":'' for r in conn.execute('SELECT doc_id FROM rag_chunks')}
            for r in conn.execute('SELECT doc_id,chunk_text FROM rag_chunks ORDER BY chunk_index'): corpus[f"document/{r['doc_id']}"]+=r['chunk_text']
            corpus.update({f"lore/{r['id']}":r['content'] for r in conn.execute('SELECT * FROM lorebook')})
            for case in fixture['cases'][:30]:
                for fact in case['gold']:
                    assert any(contains(corpus.get(s,''),fact['spans']) for s in fact['sources']), f"Gold drift: {case['id']}"
            traces=[]
            with patch.object(rag,'get_embeddings',return_value=[]):
                for case in fixture['cases']:
                    world.restore(conn,base); conn.commit()
                    fixture_setup(conn,case,world)
                    trace,prompts=evaluate_case(conn,case,modules)
                    traces.append(trace)
                    dump(args.output/'prompts'/f"{case['id']}.json",prompts)
            dump(args.output/'offline.json',{'mode':'lexical_only','traces':traces,'summary':summarize(traces),
                'metric_notes':['Unannotated results are an upper bound on false positives, not human relevance judgments.',
                                'Prompt evidence coverage is exact annotated span coverage, not semantic model usage.',
                                'Combined is the knowledge channels only; prompt also includes worldview and state.',
                                'Ranking ties retain current SQLite iteration order; fingerprints pin the evaluated snapshot.',
                                'GM hidden fixture flags inconsistent hidden semantics, not a proven character disclosure.']})
            print(json.dumps(summarize(traces)['material'],ensure_ascii=False),flush=True)
            if args.live: live_evaluation(conn,base,[c for c in fixture['cases'] if c['live']],modules,args.output,settings)
    return 0


if __name__=='__main__':
    raise SystemExit(main())

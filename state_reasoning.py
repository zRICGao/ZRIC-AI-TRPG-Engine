"""Text -> proposals -> queries/logic/JEV -> version-bound state changes."""
import json
import os
import time
from contextlib import closing
from copy import deepcopy

from database import atomic, connect_db
from providers import generation, parse_object, evaluate as decide, ProviderError
from state_protocol import Proposal, EXPRESSION_HELP
from state_query import snapshot, read, slot, model_context
from state_rules import evaluate, effect_change, advance
from state_store import epoch
from state_evidence import resolve as resolve_source, check_inputs, bind_committed


def enabled():
    return os.getenv('STATE_REASONING_ENABLED', 'true').lower() == 'true'


def digest(value):
    from knowledge import digest as fingerprint
    return fingerprint(value)


def candidate_binding(fx, text):
    return digest({'candidate': {k: v for k, v in fx.items()
                                if k not in ('phase', 'expanded_content', 'state_reasoning')}, 'text': text})


def source(identifier, text, kind='narrative'):
    return dict(source_id=identifier, text=text, kind=kind, revision=digest(text))


def event_sources(conn, event_id):
    row = conn.execute('SELECT * FROM world_events WHERE id=? AND valid=1', (event_id,)).fetchone()
    if not row: raise ValueError('Source event is missing or revoked')
    sources = [source('event:'+row['event_uid'], row['content'])]
    if row['kind'] == 'npc_chat':
        op = conn.execute('SELECT operation_key FROM chat_operations WHERE event_id=?', (event_id,)).fetchone()
        sources = [{**source('chat:'+str(r['id']), r['message'], 'dialogue'),
                    'sender': r['sender'], 'holder_uid': r['speaker_uid'] if r['sender'] == 'player' else r['entity_uid']}
                   for r in conn.execute('SELECT * FROM npc_chat_logs WHERE operation_key=? ORDER BY id', (op[0],))] if op else []
    if not sources: raise ValueError('Source contains no text')
    return dict(row), sources


def evidence(refs, sources):
    found = []
    by_id = {s['source_id']: s for s in sources}
    for ref in refs:
        ref = ref.model_dump() if hasattr(ref, 'model_dump') else ref
        s = by_id.get(ref['source_id'])
        if s is None or ref['quote'] not in s['text']:
            raise ValueError('Evidence quote does not occur in its source: '+ref['source_id'])
        start = s['text'].index(ref['quote'])
        found.append({**ref, 'start': start, 'end': start+len(ref['quote']),
                      'source_revision': s['revision'], 'source_kind': s['kind']})
    return found


def definitions_for(state, proposed):
    from world import encode
    result = {d['key']: dict(d) for d in state['definitions']}
    for item in proposed:
        d = item.model_dump()
        if d['value_type'] == 'enum' and not d['enum_values']:
            raise ValueError('Enum state needs allowed values')
        if d['min_value'] is not None and d['max_value'] is not None and d['min_value'] > d['max_value']:
            raise ValueError('State minimum exceeds maximum')
        d['enum_values'] = encode(d['enum_values'])
        old = result.get(d['key'])
        if old and any(old[k] != d[k] for k in ('description', 'value_type', 'enum_values', 'min_value', 'max_value')):
            raise ValueError('Existing state meaning cannot be redefined: '+d['key'])
        result[d['key']] = d
    return result


def accepted(answer):
    return answer is not None and answer.status == 'ok' and answer.value == 'accept'


def choice(instructions):
    return {'type': 'choice', 'instructions': instructions,
            'criteria': {'accept': '证据支持且符合当前情境', 'reject': '证据不支持或冲突',
                         'revise': '需要修订提案或补充证据', 'unknown': '无法确定'}}


def input_limit(text):
    maximum = max(1000, int(os.getenv('STATE_REASONING_MAX_INPUT_CHARS', '80000')))
    if len(text) > maximum:
        raise ValueError('State reasoning input exceeds configured character budget; narrow or split the source')


def adjudicate(proposal, state, sources, selected_outcomes, visibility, query_results=(), invocation=None):
    """Models decide domain meaning; Boolean false and structural errors remain explicit."""
    defs = definitions_for(state, proposal.definitions)
    rules = deepcopy(state['rules'])
    for r in proposal.rules:
        old = rules.get(r.key)
        if r.expected_revision != (old['revision'] if old else 0):
            raise ValueError('Rule revision mismatch: '+r.key)
        evidence(r.evidence, sources)
        rules[r.key] = {'definition': r.model_dump(), 'revision': r.expected_revision+1}
    for key in proposal.use_rules:
        if key not in rules: raise ValueError('Unknown or inaccessible rule: '+key)
    questions = {'consistent': choice('检查整份提案与原文、当前状态及 selected_outcomes 是否一致。'
        '允许从已确认叙事中发现新事实、建立或修订有依据的局部规则。区分实际变化、尝试、假设、谎言和人物认知。'
        '不得以新规则让已有明确冲突自我通过。selected_outcomes 是已选择的结果约束；不能擅自改变这些结果。')}
    expressions = []
    for ob in proposal.observations:
        evidence(ob.evidence, sources)
        effect_change(ob.effect.model_dump(), state, defs, visibility, validate_only=True)
        if ob.holder_uid and ob.holder_uid not in state['entities']:
            raise ValueError('Observation holder is unavailable')
        questions['ob:'+ob.id] = choice('判定 observation '+ob.id+' 是否准确表达其引用原文和事实性质。'
            'belief/claim/commitment/hypothesis 的采纳不代表命题本身为真。fact 必须是当前情境下已经发生或被授权的实际结果。')
        if ob.rule_key:
            if ob.rule_key not in rules: raise ValueError('Observation references unknown rule')
            expressions.append({'op': 'rule', 'key': ob.rule_key})
        if ob.condition: expressions.append(ob.condition)
    used = list(proposal.use_rules)+[r.key for r in proposal.rules]
    for key in used:
        definition = rules[key]['definition']
        expressions.append({'op': 'rule', 'key': key})
        questions['rule:'+key] = choice('判定规则 '+key+' 的含义、适用对象、局部范围与例外是否有依据。'
            '修订已有规则需考虑旧规则与新证据。条件为真不代表应立即产生效果，仍需核对本次行为。')
        questions['fire:'+key] = choice('规则 '+key+' 的效果是否确实属于本次行动或叙事的实际后果？'
            '仅提到规则、工具、计划或可能性不表示效果发生；不相关时 reject。')
        for effect in definition['effects']:
            effect_change(effect, state, defs, visibility, validate_only=True)
    semantic_questions = {}
    for expression in expressions:
        result = evaluate(expression, state, rules=rules, collect_all=True)
        for key, q in result['questions'].items():
            if key in semantic_questions and semantic_questions[key] != q:
                raise ValueError('Semantic ID has conflicting questions')
            semantic_questions[key] = q
    for key, q in semantic_questions.items():
        questions['semantic:'+key] = {'type': 'noul', 'instructions': q+'；证据不足返回0.5。'}
    maximum = max(1, min(96, int(os.getenv('STATE_REASONING_MAX_QUESTIONS', '24'))))
    if len(questions) > maximum:
        raise ValueError(f'Too many decision questions ({len(questions)}); simplify the proposal to at most {maximum}')
    prompt_data = dict(sources=sources, proposal=proposal.model_dump(), selected_outcomes=selected_outcomes, query_results=query_results)
    prompt_data['current'] = model_context(state, json.dumps(prompt_data, ensure_ascii=False))
    input_limit(json.dumps({'state': prompt_data, 'questions': questions}, ensure_ascii=False))
    size = max(1, min(16, int(os.getenv('STATE_REASONING_DECISION_BATCH_SIZE', '8'))))
    keys, answers, batches = list(questions), {}, []
    for offset in range(0, len(keys), size):
        batch = {key: questions[key] for key in keys[offset:offset+size]}
        responses = decide(prompt_data, batch)
        answers.update(responses)
        batches.append({'questions': list(batch), 'provider_stages': max((len(a.attempts) for a in responses.values()), default=0)})
        if 'consistent' in batch and not accepted(answers.get('consistent')): break
    decisions = {k: vars(v) for k, v in answers.items()}
    if not accepted(answers.get('consistent')):
        return dict(status='needs_review', decisions=decisions, decision_batches=batches, feedback='提案与文本或当前事实的整体一致性尚未确认')
    semantic = {}
    for key in semantic_questions:
        a = answers.get('semantic:'+key)
        semantic[key] = (a.value >= .8 if a and a.status == 'ok' and a.value is not None
                         and (a.value <= .2 or a.value >= .8) else None)
    changes, records, new_rules, deferred, trace = [], [], [], [], []
    working = deepcopy(state)
    adopted = {key for key in used if accepted(answers.get('rule:'+key))}
    # A proposed rejected rule cannot authorize another observation/rule transitively.
    for r in proposal.rules:
        if r.key not in adopted: rules.pop(r.key, None)
    for ob in proposal.observations:
        checks = ([{'op': 'rule', 'key': ob.rule_key}] if ob.rule_key else []) + ([ob.condition] if ob.condition else [])
        check = evaluate({'op': 'and', 'args': checks}, working, semantic, rules) if checks else dict(value=True, dependencies=[], questions={})
        trace.append({'observation': ob.id, **check})
        if not accepted(answers.get('ob:'+ob.id)) or check['value'] is not True:
            deferred.append({'observation': ob.id, 'reason': 'judgement_or_condition_unconfirmed'}); continue
        change = effect_change(ob.effect.model_dump(), working, defs, visibility)
        records.append(dict(observation=ob.model_dump(), sources=evidence(ob.evidence, sources),
                            dependencies=check['dependencies'], change=change))
        if ob.kind == 'fact':
            changes.append(change); working = advance(working, [change])
    for key in used:
        rule = rules.get(key)
        if key not in adopted or not rule:
            deferred.append({'rule': key, 'reason': 'rule_not_adopted'}); continue
        definition = rule['definition']
        if key in {r.key for r in proposal.rules} and definition['lifetime'] == 'persistent':
            new_rules.append(dict(definition=definition, sources=evidence(definition['evidence'], sources)))
        check = evaluate({'op': 'rule', 'key': key}, working, semantic, rules)
        trace.append({'rule': key, **check})
        if not accepted(answers.get('fire:'+key)) or check['value'] is not True:
            deferred.append({'rule': key, 'reason': 'effect_not_applicable', 'condition': check['value']}); continue
        refs = (evidence(definition['evidence'], sources) if key in {r.key for r in proposal.rules}
                else state['rules'][key]['sources'])
        # Include this invocation's narrative, not merely the historical rule description.
        current_source = invocation or sources[0]
        refs = [*refs, *evidence([{'source_id': current_source['source_id'], 'quote': current_source['text']}], sources)]
        for index, effect in enumerate(definition['effects']):
            change = effect_change(effect, working, defs, visibility)
            changes.append(change); working = advance(working, [change])
            records.append(dict(observation=dict(id=f'{key}:{index}', kind='fact', effect=effect,
                rule_key=key, rule_revision=rule['revision'], explanation=definition['description']),
                sources=refs, dependencies=check['dependencies'], change=change))
    # Existing selected effects are a constraint, not an independently corroborating source.
    selected = {slot(c): c for c in selected_outcomes.get('state_changes', [])}
    final = {slot(c): c for c in changes}
    for key, c in final.items():
        if key in selected and (selected[key].get('op', 'set') != c['op'] or
                                (c['op'] != 'remove' and selected[key].get('value') != c['value'])):
            raise ValueError('Extracted state contradicts the selected outcome: '+key[1])
    # The existing effect path owns explicitly selected values, visibility and expiry.
    changes = [c for c in changes if slot(c) not in selected]
    used_defs = {r['change']['state_key'] for r in records}
    used_defs.update(e['state_key'] for r in new_rules for e in r['definition']['effects'])
    return dict(status='ready', definitions=[d.model_dump() for d in proposal.definitions if d.key in used_defs],
                changes=changes, records=records, rules=new_rules, decisions=decisions, decision_batches=batches, trace=trace, deferred=deferred)


def review(conn, sources, *, operation_key, timeline_id=None, binding='', selected_outcomes=None,
           temporary_entities=(), current_write=False, source_event_id=None, visibility='gm'):
    from world import state_token, new_uid, now, encode
    from state_store import observations
    if conn.in_transaction: raise ValueError('State interpretation must run outside a database write transaction')
    if not sources or not all(s.get('text', '').strip() for s in sources):
        raise ValueError('State interpretation requires nonempty source text')
    sources = deepcopy(sources)
    invocation = sources[0]
    check_inputs(conn, sources, timeline_id)
    selected_outcomes = selected_outcomes or {}
    # Capture one coherent revision; release the short transaction before any model IO.
    with atomic(conn):
        state = snapshot(conn, timeline_id=timeline_id, temporary_entities=temporary_entities)
    state['interpretation_mode'] = 'current_transition' if current_write else 'historical_index'
    if not current_write:
        # Today's state cannot establish a historical precondition. The original narrative
        # and this proposal's ordered observations provide the available local evidence.
        state['states'] = []
        state['historical_snapshot_available'] = False
        for entity in state['entities'].values(): entity.pop('core', None)
    request_hash = digest(dict(sources=sources, binding=binding, selected=selected_outcomes,
                               current_write=current_write, source_event_id=source_event_id,
                               timeline_id=timeline_id, visibility=visibility, temporary_entities=list(temporary_entities)))
    old = conn.execute('SELECT * FROM state_reasoning_runs WHERE operation_key=?', (operation_key,)).fetchone()
    if old:
        if old['request_hash'] != request_hash: raise ValueError('Reasoning operation key reused for another input')
        if old['status'] == 'committed': return {**json.loads(old['payload']), 'run_id': old['uid'], 'status': 'committed'}
        if old['state_token'] == state['token'] and old['epoch'] == state['epoch'] and old['status'] == 'ready':
            cached = json.loads(old['payload'])
            check_inputs(conn, cached['sources'], timeline_id)
            return {**cached, 'run_id': old['uid']}
    feedback, traces, query_results, last_proposal = [], [], [], None
    rounds = max(1, min(4, int(os.getenv('STATE_REASONING_ROUNDS', '2'))))
    system = ('你是世界状态解释器。将文本解析成专有状态、角色认知、承诺和可执行的局部规则。'
        '可以自主定义新状态、提出因果规则或修订现有规则；优先复用相同含义的定义。'
        '只引用提供的实体ID和原文 source_id，evidence.quote 必须逐字出现在该原文中。'
        '角色说法、假设、意图不自动成为客观 fact；只记叙事明确发生的后果。非事实记录尽量带 holder_uid 标明认知者/说话人。'
        '同一原文的百科、摘要和结构化副本不是相互独立的证据；不能用副本数量提升结论。'
        'selected_outcomes 是已经选定的结果约束，不能编造相反结果。'
        '规则的 condition 使用提供的表达式语言；语义判断使用 semantic 叶节点。'
        '规则默认只适用本次情境；有持续依据才使用 persistent。现有规则修订必须带 expected_revision。'
        '规则 key 在存档中全局唯一；按适用对象/情境命名，避免无关规则相互覆盖。'
        'historical_index 模式只解释原文当时表达的事实和说法，不代表这些事实今天仍然成立，不能借用今天的状态验证历史条件。'
        'effects 只能改 entity_states 中的专有状态，不伪造 HP/位置等既有核心字段的别名。'
        'use_rules 选择本轮要检查/执行的已登记规则。queries 可请求补查状态及历史。'
        '缺失信息可以保留未知，不能以新规则让自己通过。只返回完整 JSON，不输出分析。\n'
        +encode({'schema': Proposal.model_json_schema(), 'expressions': EXPRESSION_HELP}))
    # Selected explicit effects become the provisional state against which new details are checked.
    selected_defs = list(state['definitions'])
    for d in selected_outcomes.get('state_definitions', []):
        if not any(existing['key'] == d['key'] for existing in selected_defs):
            selected_defs.append({**d, 'enum_values': encode(d.get('enum_values', [])),
                                  'min_value': d.get('min_value'), 'max_value': d.get('max_value')})
    state['definitions'] = selected_defs
    state = advance(state, [{**c, 'op': c.get('op', 'set')} for c in selected_outcomes.get('state_changes', [])])
    result = {'status': 'needs_review', 'feedback': '尚未完成状态解析'}
    for attempt in range(rounds):
        started = time.perf_counter()
        generation_called, unavailable = False, False
        body = encode(dict(sources=sources, current=model_context(state, encode([sources, selected_outcomes, query_results])), selected_outcomes=selected_outcomes,
                           query_results=query_results, feedback=feedback))
        try:
            input_limit(system+body)
            generation_called = True
            raw = generation.generate(system, body, json_mode=True, temperature=0,
                                      max_tokens=int(os.getenv('STATE_REASONING_MAX_TOKENS', '4500')))
            proposal = Proposal.model_validate(parse_object(raw))
            last_proposal = proposal.model_dump()
            for rule in proposal.rules:
                if rule.key not in state['rules'] and conn.execute(
                        'SELECT 1 FROM state_rules WHERE rule_key=? LIMIT 1', (rule.key,)).fetchone():
                    raise ValueError('Rule key is unavailable in this scope; use a new scoped key: '+rule.key)
            if proposal.queries and attempt+1 < rounds:
                query_results = []
                for q in proposal.queries:
                    history = [r for r in observations(conn, 'gm', timeline_id, q.entity_uid, q.state_key)
                               if (r['observation']['effect'].get('target_uid') or '') == q.target_uid][:12]
                    query_results.append({'current': read(state, q.model_dump()), 'history': history})
                    for record in history:
                        for ref in record['sources']:
                            if not any(s['source_id'] == ref['source_id'] for s in sources):
                                original = resolve_source(conn, ref['source_id'], timeline_id=timeline_id)
                                if original: sources.append(original)
                feedback.append('已返回查询结果；请生成最终提案。')
                result = {'status': 'needs_review', 'feedback': feedback[-1]}
            else:
                result = adjudicate(proposal, state, sources, selected_outcomes, visibility, query_results, invocation)
                if result['status'] != 'ready': feedback.append(result)
        except (ValueError, KeyError, TypeError) as exc:
            result = {'status': 'needs_review', 'feedback': str(exc)}
            feedback.append(result)
        except (ProviderError, TimeoutError) as exc:
            result = {'status': 'needs_review', 'feedback': 'State interpretation provider unavailable',
                      'provider_error': getattr(exc, 'code', 'timeout')}
            unavailable = True
        traces.append({'round': attempt+1, 'input_chars': len(system)+len(body),
                       'elapsed_ms': round((time.perf_counter()-started)*1000), 'status': result['status'],
                       'decision_batches': result.get('decision_batches', []), 'generation_called': generation_called})
        if result['status'] == 'ready' or unavailable: break
    payload = {**result, 'binding': binding, 'sources': sources, 'timeline_id': timeline_id,
               'visibility': visibility, 'current_write': current_write, 'source_event_id': source_event_id,
               'generation_attempts': traces, 'proposal': last_proposal}
    with atomic(conn):
        check_inputs(conn, sources, timeline_id)
        if state_token(conn) != state['token'] or epoch(conn) != state['epoch']:
            raise ValueError('World changed during state interpretation; result was not saved')
        existing = conn.execute('SELECT * FROM state_reasoning_runs WHERE operation_key=?', (operation_key,)).fetchone()
        if existing:
            if existing['request_hash'] != request_hash:
                raise ValueError('Reasoning operation key reused for another input')
            if existing['status'] == 'committed' or (existing['status'] == 'ready' and
                    existing['state_token'] == state['token'] and existing['epoch'] == state['epoch']):
                return {**json.loads(existing['payload']), 'run_id': existing['uid'], 'status': existing['status']}
        uid = existing['uid'] if existing else new_uid('reason')
        conn.execute('INSERT INTO state_reasoning_runs VALUES(?,?,?,?,?,?,?,?,?) '
                     'ON CONFLICT(operation_key) DO UPDATE SET epoch=excluded.epoch,state_token=excluded.state_token,'
                     'status=excluded.status,payload=excluded.payload',
                     (uid, operation_key, state['epoch'], state['token'], request_hash,
                      result['status'], encode(payload), None, now()))
    return {**payload, 'run_id': uid}


def review_candidate(conn, fx, text, node_id):
    entities = list(fx.get('new_entities', []))
    if fx.get('npc') and not fx['npc'].get('entity_uid'):
        entities.append({**fx['npc'], 'ref': fx['npc'].get('ref', 'new_npc'), 'entity_type': 'npc'})
    binding = candidate_binding(fx, text)
    return review(conn, [source('candidate:'+str(node_id), text)],
                  operation_key='candidate-state:'+str(node_id)+':'+binding, binding=binding,
                  timeline_id=fx.get('timeline_id'), selected_outcomes={k: fx.get(k) for k in
                      ('state_definitions', 'state_changes', 'stat_changes', 'map_actions', 'player_action') if fx.get(k)},
                  temporary_entities=entities, current_write=True)


def check_candidate(conn, fx):
    if not enabled(): return None
    from world import state_token
    identifier = (fx.get('state_reasoning') or {}).get('run_id')
    row = conn.execute('SELECT * FROM state_reasoning_runs WHERE uid=?', (identifier,)).fetchone()
    if not row or row['status'] != 'ready' or row['epoch'] != epoch(conn) or row['state_token'] != state_token(conn):
        raise ValueError('候选状态解析尚未完成或已过期，请重新扩写')
    payload = json.loads(row['payload'])
    check_inputs(conn, payload['sources'], payload['timeline_id'])
    if payload['binding'] != candidate_binding(fx, fx['expanded_content']):
        raise ValueError('正文或候选已改变，需要重新进行状态判定')
    return identifier


def commit_review(conn, run_id, event_id, references=None):
    """Caller checked the state token before its transaction's first world write."""
    from world import apply_state_changes, encode, new_uid
    references = references or {}
    row = conn.execute('SELECT * FROM state_reasoning_runs WHERE uid=?', (run_id,)).fetchone()
    if not row or row['epoch'] != epoch(conn): raise ValueError('State interpretation belongs to another world')
    if row['status'] == 'committed':
        if row['event_id'] != event_id: raise ValueError('Interpretation already used for another event')
        return {'run_id': run_id, 'status': 'already_applied'}
    if row['status'] != 'ready': raise ValueError('State interpretation is not ready')
    payload = json.loads(row['payload'])
    check_inputs(conn, payload['sources'], payload['timeline_id'])
    event = conn.execute('SELECT * FROM world_events WHERE id=?', (event_id,)).fetchone()
    if not event or event['timeline_id'] != payload['timeline_id']:
        raise ValueError('State interpretation has a different event scope')
    def bind(value):
        if isinstance(value, dict): return {k: bind(v) for k, v in value.items()}
        if isinstance(value, list): return [bind(v) for v in value]
        return references.get(value, value) if isinstance(value, str) else value
    if payload['current_write']:
        apply_state_changes(conn, payload.get('definitions', []), bind(payload.get('changes', [])), event_id)
        for r in payload.get('rules', []):
            definition = bind(r['definition'])
            refs = bind_committed(r['sources'], event)
            definition['evidence'] = [{k: ref[k] for k in ('source_id', 'quote')} for ref in refs]
            current = conn.execute('SELECT MAX(revision) FROM state_rules WHERE rule_key=?', (definition['key'],)).fetchone()[0] or 0
            if current != definition['expected_revision']: raise ValueError('Rule changed before commit')
            conn.execute('INSERT INTO state_rules VALUES(?,?,?,?,?,?,?)', (definition['key'], current+1,
                         encode(definition), payload['visibility'], payload['timeline_id'], event_id, encode(refs)))
    for sequence, r in enumerate(payload.get('records', [])):
        observation = bind(r['observation'])
        observation['sequence'] = sequence
        observation['dependencies'] = bind(r['dependencies'])
        observation['evaluated_change'] = bind(r['change'])
        origin = conn.execute('SELECT game_tick FROM world_events WHERE id=?', (payload.get('source_event_id'),)).fetchone()
        effective_tick = origin[0] if origin and not payload['current_write'] else event['game_tick']
        conn.execute('INSERT INTO state_observations VALUES(?,?,?,?,?,?,?,?,?,?,?)',
                     (new_uid('obs'), observation['effect']['entity_uid'], observation['effect']['state_key'],
                      observation['kind'], encode(observation), encode(bind_committed(r['sources'], event)), payload['visibility'],
                      payload['timeline_id'], event_id, effective_tick,
                      int(payload['current_write'] and observation['kind'] == 'fact')))
    conn.execute("UPDATE state_reasoning_runs SET status='committed',event_id=? WHERE uid=?", (event_id, run_id))
    return dict(run_id=run_id, status='committed', observations=len(payload.get('records', [])),
                changes=len(payload.get('changes', [])) if payload['current_write'] else 0)


def run_one(db_file):
    """Background interpretation indexes old events/claims without rewriting today's world."""
    if not enabled(): return False
    from background_generation import Deferred
    from world import state_token, refresh_wiki
    with closing(connect_db(db_file)) as conn:
        with atomic(conn):
            job = conn.execute("SELECT * FROM state_reasoning_jobs WHERE status='pending' ORDER BY event_id LIMIT 1").fetchone()
            if not job: return False
            conn.execute("UPDATE state_reasoning_jobs SET status='running',attempts=attempts+1 WHERE event_id=?", (job['event_id'],))
        try:
            event, sources = event_sources(conn, job['event_id'])
            captured = state_token(conn)
            report = review(conn, sources, operation_key='event-state:'+event['event_uid'],
                            timeline_id=event['timeline_id'], source_event_id=event['id'])
            if report['status'] not in ('ready', 'committed'): raise ValueError('State interpretation needs review')
            with atomic(conn):
                if state_token(conn) != captured: raise ValueError('World changed during event interpretation')
                commit_review(conn, report['run_id'], event['id'])
                conn.execute("UPDATE state_reasoning_jobs SET status='done',last_error='' WHERE event_id=?", (event['id'],))
                refresh_wiki(conn)
        except Deferred:
            maximum = max(1, min(5, int(os.getenv('STATE_REASONING_JOB_ATTEMPTS', '3'))))
            status = 'pending' if job['attempts']+1 < maximum else 'failed'
            with atomic(conn):
                conn.execute("UPDATE state_reasoning_jobs SET status=?,last_error='foreground_priority' WHERE event_id=?",
                             (status, job['event_id']))
        except Exception as exc:
            with atomic(conn):
                conn.execute("UPDATE state_reasoning_jobs SET status='failed',last_error=? WHERE event_id=?",
                             (str(exc)[:250] if isinstance(exc, ValueError) else type(exc).__name__, job['event_id']))
        return True

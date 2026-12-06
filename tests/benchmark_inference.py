"""Profile the real inference pipeline on a read-only backup of the current save.

Offline replaces only provider IO; live sends scene/context to configured services.
No server is started and the original database is never opened for writing.
"""
import argparse
import cProfile
import functools
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import pstats
import sqlite3
import statistics
import sys
import tempfile
import time
from contextlib import ExitStack, closing
from dataclasses import replace
from types import SimpleNamespace as NS
from unittest.mock import patch
from urllib.parse import urlsplit

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


class PendingReview(Exception):
    """A measured, non-error stop awaiting a real GM choice."""


def stats(values):
    values = sorted(values)
    return {'n': len(values), 'median_ms': statistics.median(values),
            'min_ms': values[0], 'max_ms': values[-1],
            'p95_nearest_rank_ms': values[math.ceil(.95 * len(values)) - 1]} if values else {'n': 0}


class Recorder:
    def __init__(self):
        self.rows = []
        self.stack = []
        self.origin = time.perf_counter()
        self.phase = 'game'

    def begin(self, name, **metadata):
        row = {'id': len(self.rows), 'parent': self.stack[-1]['id'] if self.stack else None,
               'name': name, 'phase': self.phase, 'start_ms': (time.perf_counter() - self.origin) * 1000, **metadata}
        self.rows.append(row)
        self.stack.append(row)
        row['_start'] = time.perf_counter()
        return row

    def end(self, row):
        row['ms'] = (time.perf_counter() - row.pop('_start')) * 1000
        self.stack.pop()
        if row['ms'] > 1000 or row['name'].startswith('remote.'):
            print(f"  {row['name']}: {row['ms']:.1f} ms", flush=True)

    def wrap(self, name, fn):
        @functools.wraps(fn)
        def call(*args, **kwargs):
            row = self.begin(name)
            try:
                result = fn(*args, **kwargs)
                if name == 'retrieval':
                    row.update(evidence_groups=len(result.evidence), context_chars=len(result.text),
                               diagnostics=result.diagnostics)
                if name.endswith('.evaluate'):
                    row['answers'] = {k: {'status': v.status, 'provider': v.provider,
                                         'fallback': v.fallback} for k, v in result.items()}
                if name == 'context':
                    row['component_chars'] = dict(zip(('worldview', 'party', 'lore', 'session_memory',
                        'l1', 'entities', 'evidence', 'map'), map(len, result)))
                if name == 'route':
                    row['route_result'] = result
                return result
            except Exception as exc:
                row['error_type'] = type(exc).__name__
                if isinstance(exc, json.JSONDecodeError):
                    row.update(json_error=exc.msg, json_line=exc.lineno, json_column=exc.colno)
                raise
            finally:
                self.end(row)
        return call

    def serializable(self):
        for row in self.rows:
            row['self_ms'] = max(0, row['ms'] - sum(r['ms'] for r in self.rows if r['parent'] == row['id']))
        return self.rows


def fake_completion(kwargs, branches):
    messages = kwargs.get('messages', [])
    user = messages[-1]['content'] if messages else ''
    system = messages[0]['content'] if messages else ''
    if '决策分类器' in system:
        data = json.loads(user)
        answers = {}
        for key, q in data['questions'].items():
            if q['type'] == 'noul':
                answers[key] = {'noul': 1, 'evidence': '离线测试'}
            else:
                options = q['criteria']
                value = next((v for v in ('mixed', 'create', 'enter', 'ok') if v in options), next(iter(options)))
                answers[key] = {'choice': value, 'evidence': '离线性能测试，独立人物参与互动'}
        return json.dumps({'answers': answers}, ensure_ascii=False)
    if kwargs.get('max_tokens') == 1400:
        return '你仔细查看眼前的环境，整理已知线索，然后与同伴商量下一步行动。'
    if '候选分支修正器' in system:
        return json.dumps({'branches': json.loads(user)['branches']}, ensure_ascii=False)
    return json.dumps({'branches': branches}, ensure_ascii=False)


class CapturedStream:
    """Drain the exact synchronous SSE generator without an ASGI event loop."""
    def __init__(self, content, **kwargs):
        self.body_iterator = iter(content)


def consume(response):
    first = None
    result = None
    events = []
    for line in response.body_iterator:
        if isinstance(line, bytes):
            line = line.decode()
        for block in line.split('\n\n'):
            if not block.startswith('data: '):
                continue
            event = json.loads(block[6:])
            events.append(event['type'])
            if event['type'] == 'text' and first is None:
                first = time.perf_counter()
            if event['type'] in {'result', 'review', 'clarification'}:
                result = event['data']
            elif event['type'] == 'done':
                result = {'status': 'success', 'content_chars': len(event.get('full_text', ''))}
            elif event['type'] == 'error':
                result = {'status': 'error', 'error': event.get('content', '')}
    return first, result, events


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mode', choices=('offline', 'live'), default='offline')
    parser.add_argument('--runs', type=int, default=3)
    parser.add_argument('--node-id', type=int)
    parser.add_argument('--timeline-id', type=int)
    parser.add_argument('--action', default='仔细观察周围环境，与在场同伴商量下一步行动。')
    parser.add_argument('--action-type', choices=('auto', 'action', 'dialogue', 'mixed'), default='auto')
    parser.add_argument('--branches', type=int, choices=range(1, 7), default=3)
    parser.add_argument('--npc', action='store_true', help='Offline only: include one new NPC per branch.')
    parser.add_argument('--no-rerank', action='store_true')
    parser.add_argument('--profile', action='store_true', help='Separate offline CPU profile after timed runs.')
    parser.add_argument('--keep-going', action='store_true', help='Continue independent runs after a failed pipeline.')
    parser.add_argument('--capture-responses', action='store_true', help='Save raw model responses locally for format diagnosis; may contain save data.')
    parser.add_argument('--transport', choices=('stream', 'workbench'), default='stream',
                        help='stream profiles SSE dynamic; workbench matches UI: blocking dynamic, SSE expansion.')
    parser.add_argument('--dynamic-only', action='store_true', help='Stop before branch expansion and commit.')
    parser.add_argument('--probe-decision', action='store_true', help='Explicit generic capability probe before timing; counts against the same remote-call limit.')
    parser.add_argument('--probe-generation', action='store_true', help='Explicit 70B format probe before timing; shares the remote-call limit.')
    parser.add_argument('--max-remote-calls', type=int, default=30)
    parser.add_argument('--db', type=Path, default=ROOT / 'rpg_game.db')
    parser.add_argument('--output', type=Path, default=ROOT / 'Tech_report/inference_benchmark')
    args = parser.parse_args()
    if not 1 <= args.runs <= 20 or not 1 <= args.max_remote_calls <= 100:
        parser.error('runs must be 1..20; max-remote-calls must be 1..100')
    if args.mode == 'live' and (args.npc or args.profile):
        parser.error('--npc/--profile are offline-only')
    args.output.mkdir(parents=True, exist_ok=True)
    temporary_root = ROOT / '.audit_tmp'
    temporary_root.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='inference_', dir=temporary_root) as folder:
        db = Path(folder) / 'test.db'
        baseline = Path(folder) / 'baseline.db'
        with closing(sqlite3.connect(args.db.resolve().as_uri() + '?mode=ro', uri=True)) as source, closing(sqlite3.connect(db)) as dest:
            source.backup(dest)
        os.environ['RPG_DB_FILE'] = str(db)
        os.environ['WIKI_AUTO_SYNTHESIS'] = 'false'
        import main as app
        import agent as a
        import agent_operations as ops
        import providers as p
        import knowledge as k
        import rag
        import reranking
        import npc_review as nr
        import map_review as mr
        import world
        import trigger
        import engine
        import scene_service
        import selected_branches
        app._startup_wire_agent()
        settings = replace(p.generation.settings, rerank_enabled=False) if args.no_rerank else p.generation.settings
        p.generation.configure(settings)
        with closing(a.get_db_connection()) as conn:
            if args.node_id:
                node_id = args.node_id
            elif args.timeline_id is not None:
                node_id = conn.execute('SELECT current_node_id FROM timelines WHERE id=?', (args.timeline_id,)).fetchone()[0]
            else:
                row = conn.execute("SELECT value FROM system_state WHERE key='player_current_scene_id'").fetchone()
                node_id = int(row[0]) if row and row[0] else None
            node = conn.execute('SELECT id,name,is_draft FROM nodes WHERE id=?', (node_id,)).fetchone()
            if node is None or node['is_draft']:
                parser.error('Choose an existing confirmed scene with --node-id')
            counts = {t: conn.execute('SELECT count(*) FROM ' + t).fetchone()[0] for t in
                      ('nodes', 'world_entities', 'wiki_pages', 'evidence_blocks', 'rag_chunks', 'triggers')}
            conn.commit()
            with closing(sqlite3.connect(baseline)) as dest:
                conn.backup(dest)
        manifest = {'mode': args.mode, 'python': platform.python_version(), 'platform': platform.platform(),
                    'source_database': str(args.db.resolve()), 'node_id': node_id, 'timeline_id': args.timeline_id,
                    'action': args.action, 'action_type': args.action_type, 'runs': args.runs,
                    'transport': args.transport,
                    'dynamic_only': args.dynamic_only,
                    'json_mode': settings.json_mode,
                    'offline_branches': args.branches if args.mode == 'offline' else None,
                    'offline_npc_per_branch': bool(args.npc) if args.mode == 'offline' else None,
                    'counts': counts, 'model': settings.model, 'small_model': settings.small_model,
                    'decision_provider': settings.decision_provider, 'rerank_enabled': settings.rerank_enabled,
                    'embedding_enabled': settings.embedding_enabled, 'rerank_timeout_s': settings.rerank_timeout,
                    'decision_timeout_s': settings.decision_timeout, 'generation_timeout_s': settings.timeout,
                    'services': {name: urlsplit(url).hostname for name, url in
                        [('generation', settings.base_url), ('decision', settings.small_base_url or settings.base_url),
                         ('embedding', settings.embedding_url), ('rerank', settings.rerank_base_url)]},
                    'scope': ('in-process dynamic (' + args.transport + '); ' +
                              ('dynamic only; ' if args.dynamic_only else 'first-branch SSE expansion + synchronous commit; ') +
                              'excludes ASGI scheduling, browser rendering, browser-to-backend transport, think time, background memory maintenance; live includes external service IO'),
                    'timing': 'perf_counter wall time, nested inclusive spans and exclusive self_ms; p95 is nearest-rank, descriptive for small n',
                    'implementation_sha256': {f: hashlib.sha256((ROOT / f).read_bytes()).hexdigest() for f in
                        ('agent.py', 'agent_operations.py', 'knowledge.py', 'providers.py', 'rag.py', 'npc_review.py', 'map_review.py', 'engine.py')}}
        calls = []
        runs = []
        for index in range(args.runs + int(args.profile)):
            with closing(sqlite3.connect(baseline)) as source, closing(sqlite3.connect(db)) as dest:
                source.backup(dest)
            recorder = Recorder()
            budget_denials = []
            branches = [{'text': '继续观察', 'node_name': f'观察结果{i}', 'node_content': '你仔细观察周围，发现需要与同伴核对线索。',
                         **({'npc': {'ref': f'visitor{i}', 'name': f'测试访客{i}', 'backstory': '提供线索的独立访客'}} if args.npc else {})}
                        for i in range(args.branches)]
            original_create = p.generation.create
            original_embedding = rag.get_embeddings
            original_rerank = reranking.request_scores
            original_jev = p.JevDecisionProvider.evaluate
            def budget():
                if args.mode == 'live':
                    if sum(c.get('sent', False) for c in calls) >= args.max_remote_calls:
                        budget_denials.append({'stage': recorder.stack[-1]['name'] if recorder.stack else None,
                                               'elapsed_ms': (time.perf_counter()-recorder.origin)*1000})
                        raise RuntimeError('benchmark_remote_call_limit')
            def save_response(row, text):
                if args.capture_responses:
                    path = args.output / 'responses' / f'run-{index+1}-span-{row["id"]}.txt'
                    path.parent.mkdir(parents=True, exist_ok=True)
                    path.write_text(text, encoding='utf-8')
                    row['response_file'] = str(path.resolve())
            def create(**kwargs):
                budget()
                row = recorder.begin('remote.model', model=kwargs.get('model') or 'apertus-70b',
                    stream=bool(kwargs.get('stream')), max_tokens=kwargs.get('max_tokens'),
                    input_chars=sum(len(m.get('content', '')) for m in kwargs.get('messages', [])),
                    sent=args.mode == 'live', run=index + 1)
                calls.append(row)
                try:
                    if args.mode == 'offline':
                        text = fake_completion(kwargs, branches)
                        if kwargs.get('stream'):
                            response = iter([NS(choices=[NS(delta=NS(content=text[i:i+20]), finish_reason=None)]) for i in range(0, len(text), 20)] +
                                            [NS(choices=[NS(delta=NS(content=None), finish_reason='stop')])])
                        else:
                            response = NS(choices=[NS(message=NS(content=text), finish_reason='stop')], usage=None)
                    else:
                        response = original_create(**kwargs)
                    if not kwargs.get('stream'):
                        row['output_chars'] = len(response.choices[0].message.content)
                        row['finish_reason'] = response.choices[0].finish_reason
                        save_response(row, response.choices[0].message.content)
                        usage = getattr(response, 'usage', None)
                        if usage:
                            row['usage'] = usage.model_dump()
                        recorder.end(row)
                        return response
                except Exception as exc:
                    row['error_type'] = type(exc).__name__
                    row['error_code'] = getattr(exc, 'code', None)
                    recorder.end(row)
                    raise
                def chunks():
                    count = 0
                    parts = []
                    try:
                        for chunk in response:
                            for choice in chunk.choices:
                                if choice.finish_reason is not None:
                                    row['finish_reason'] = choice.finish_reason
                                text = choice.delta.content or ''
                                if text and not count:
                                    row['ttft_ms'] = (time.perf_counter() - row['_start']) * 1000
                                count += len(text)
                                if args.capture_responses:
                                    parts.append(text)
                            yield chunk
                    except Exception as exc:
                        row['error_type'] = type(exc).__name__
                        row['error_code'] = getattr(exc, 'code', None)
                        raise
                    finally:
                        row['output_chars'] = count
                        recorder.end(row)
                        row['chars_per_s'] = count / (row['ms'] / 1000) if row['ms'] else 0
                        save_response(row, ''.join(parts))
                        close = getattr(response, 'close', None)
                        if close:
                            close()
                return chunks()
            def embedding(texts):
                budget()
                row = recorder.begin('remote.embedding', inputs=len(texts), sent=args.mode == 'live', run=index + 1)
                calls.append(row)
                try:
                    result = original_embedding(texts) if args.mode == 'live' else []
                    row['vectors'] = sum(bool(v) for v in result)
                    return result
                finally:
                    recorder.end(row)
            def rerank(s, query, documents):
                budget()
                row = recorder.begin('remote.rerank', documents=len(documents), input_chars=sum(map(len, documents)),
                                     sent=args.mode == 'live', run=index + 1)
                calls.append(row)
                try:
                    return original_rerank(s, query, documents) if args.mode == 'live' else ({i: float(len(documents)-i) for i in range(len(documents))}, {})
                except Exception as exc:
                    row['error_type'] = type(exc).__name__
                    raise
                finally:
                    recorder.end(row)
            def jev(provider, state, questions):
                budget()
                row = recorder.begin('remote.jev', questions=len(questions), sent=args.mode == 'live', run=index + 1)
                calls.append(row)
                try:
                    if args.mode == 'live':
                        return original_jev(provider, state, questions)
                    raw = fake_completion({'messages': [{'content': '决策分类器'}, {'content': json.dumps({'questions': questions})}]}, [])
                    return p._validated_answers(questions, json.loads(raw)['answers'], 'apertus')
                finally:
                    recorder.end(row)
            with ExitStack() as stack:
                stack.enter_context(patch.object(ops, 'StreamingResponse', CapturedStream))
                if args.mode == 'offline':
                    import httpx
                    stack.enter_context(patch.object(httpx.Client, 'send', side_effect=AssertionError('Unexpected network IO in offline benchmark')))
                    stack.enter_context(patch.object(p.urllib.request, 'urlopen', side_effect=AssertionError('Unexpected network IO in offline benchmark')))
                stack.enter_context(patch.object(p.generation, 'create', side_effect=create))
                stack.enter_context(patch.object(p.JevDecisionProvider, 'evaluate', jev))
                stack.enter_context(patch.object(rag, 'get_embeddings', side_effect=embedding))
                stack.enter_context(patch.object(reranking, 'request_scores', side_effect=rerank))
                for module, attr, label in [(ops, 'prepare_dynamic', 'dynamic.prepare'), (ops, 'finish_dynamic', 'dynamic.finish'),
                        (ops, 'prepare_expansion', 'expansion.prepare'), (ops, 'save_expansion', 'expansion.save'),
                        (a, 'build_system_context', 'context'), (a, 'refresh_wiki', 'wiki.refresh'),
                        (a, '_get_world_entities_text', 'entities.context'), (a, '_get_map_context', 'map.context'),
                        (k, 'retrieve', 'retrieval'), (rag, '_hybrid_retrieve', 'retrieval.hybrid'),
                        (ops, 'route_action', 'route'), (p.ApertusDecisionProvider, 'evaluate', 'decision.evaluate'),
                        (p.JevDecisionProvider, 'evaluate', 'jev.evaluate'), (nr, 'judge', 'npc.judge'),
                        (mr, 'judge', 'map.judge'), (nr, 'rewrite', 'npc.rewrite'),
                        (mr, 'repair_and_preflight', 'map.preflight'), (a, '_post_process_dynamic_result', 'draft.save'),
                        (scene_service, 'commit_scene', 'commit'), (trigger, 'evaluate_triggers', 'triggers'),
                        (engine, 'refresh_wiki', 'wiki.refresh'), (selected_branches, 'prepare', 'selected.prepare')]:
                    fn = getattr(module, attr)
                    if fn:
                        stack.enter_context(patch.object(module, attr, recorder.wrap(label, fn)))
                # Each module imported this function by value; instrument every alias.
                for module in (a, ops, nr, scene_service, engine, world, k):
                    if hasattr(module, 'state_token'):
                        stack.enter_context(patch.object(module, 'state_token', recorder.wrap('world.state_token', getattr(module, 'state_token'))))
                prof = cProfile.Profile() if index == args.runs else None
                if prof:
                    prof.enable()
                record = {'run': index + 1, 'profiled': bool(prof)}
                if index == 0 and args.probe_decision:
                    from decision_contracts import probe
                    recorder.phase = 'probe'
                    probe_result = probe()
                    (args.output / 'decision_probe.json').write_text(json.dumps(probe_result, ensure_ascii=False, indent=2), encoding='utf-8')
                    recorder.phase = 'game'
                if index == 0 and args.probe_generation:
                    from decision_contracts import probe
                    recorder.phase = 'probe'
                    probe_result = probe(model_override='apertus')
                    (args.output / 'generation_probe.json').write_text(json.dumps(probe_result, ensure_ascii=False, indent=2), encoding='utf-8')
                    recorder.phase = 'game'
                print(f"Starting {args.mode} run {index+1}", flush=True)
                try:
                    request = a.DynamicActionRequest(current_node_id=node_id, timeline_id=args.timeline_id,
                        player_action=args.action, action_type=args.action_type, operation_key=f'benchmark-{index}')
                    start = time.perf_counter()
                    if args.transport == 'workbench':
                        result = ops.dynamic(request, stream=False)
                        first, events = None, []
                    else:
                        first, result, events = consume(ops.dynamic(request, stream=True))
                    record.update(dynamic_ms=(time.perf_counter()-start)*1000,
                                  dynamic_first_text_ms=(first-start)*1000 if first else None,
                                  dynamic_status=result.get('status') if result else 'no_result', dynamic_events=events,
                                  branch_count=len(result.get('new_options', [])) if result else 0)
                    if result and result.get('status') == 'error':
                        record['dynamic_error'] = result.get('message', result.get('error', ''))
                    if result and result.get('new_options'):
                        record['summary_chars'] = [len(o.get('node_content', '')) for o in result['new_options']]
                    if result and result.get('status') == 'review_required':
                        record['review_entries'] = len(result.get('entries', []))
                    if not args.dynamic_only and result and result.get('status') == 'success' and result.get('new_options'):
                        candidate = result['new_options'][0]['next_node_id']
                        begin_prepare = time.perf_counter()
                        prepared = a.prepare_branch(a.PrepareBranchRequest(node_id=candidate, timeline_id=args.timeline_id, operation_key=f'prepare-{index}'))
                        record.update(preparation_ms=(time.perf_counter()-begin_prepare)*1000, preparation_status=prepared['status'])
                        if prepared['status'] != 'success':
                            record['total_ms'] = (time.perf_counter()-start)*1000
                            # Record a naturally pending review; never invent GM approval.
                            raise PendingReview()
                        begin = time.perf_counter()
                        first, expanded, events = consume(ops.expand(a.ExpandBranchRequest(node_id=candidate, timeline_id=args.timeline_id), stream=True))
                        record.update(expansion_ms=(time.perf_counter()-begin)*1000,
                                      expansion_first_text_ms=(first-begin)*1000 if first else None,
                                      expansion_status=expanded.get('status') if expanded else 'no_result',
                                      expansion_chars=expanded.get('content_chars') if expanded else None)
                        if expanded and expanded.get('status') == 'success':
                            begin_commit = time.perf_counter()
                            with closing(a.get_db_connection()) as conn:
                                committed = scene_service.commit_scene(conn, scene_service.SceneCommitRequest(
                                    node_id=candidate, timeline_id=args.timeline_id, operation_key=f'commit-{index}', confirm_npc_additions=True))
                            record['commit_status'] = committed['status']
                            record['commit_ms'] = (time.perf_counter()-begin_commit)*1000
                    record['total_ms'] = (time.perf_counter()-start)*1000
                except PendingReview:
                    pass
                except Exception as exc:
                    record.update(error_type=type(exc).__name__, error_code=getattr(exc, 'code', None))
                finally:
                    if prof:
                        prof.disable()
                        prof.dump_stats(str(args.output / 'local.prof'))
                        with (args.output / 'cpu_profile.txt').open('w', encoding='utf-8') as out:
                            pstats.Stats(prof, stream=out).strip_dirs().sort_stats('cumulative').print_stats(40)
                    record['spans'] = recorder.serializable()
                    record['remote_budget_denials'] = budget_denials
                if not prof:
                    runs.append(record)
                print(json.dumps({key: value for key, value in record.items() if key not in ('spans', 'dynamic_events')}, ensure_ascii=True), flush=True)
                (args.output / 'results.json').write_text(json.dumps({'manifest': manifest, 'runs': runs}, ensure_ascii=False, indent=2), encoding='utf-8')
                if not args.keep_going and (record.get('dynamic_status') in {'error', 'no_result'} or record.get('error_type')):
                    break
        summary = {'metrics': {key: stats([r[key] for r in runs if r.get(key) is not None]) for key in
                              ('dynamic_ms', 'dynamic_first_text_ms', 'preparation_ms', 'expansion_ms', 'expansion_first_text_ms', 'commit_ms', 'total_ms')},
                   'stages': {}, 'statuses': [{k: r[k] for k in ('run', 'dynamic_status', 'expansion_status', 'commit_status', 'branch_count') if k in r} for r in runs],
                   'attempted_remote_calls': sum(c.get('sent', False) for c in calls),
                   'budget_censored_runs': [r['run'] for r in runs if r.get('remote_budget_denials')]}
        names = sorted({s['name'] for r in runs for s in r['spans'] if s.get('phase', 'game') == 'game'})
        for name in names:
            values = [sum(s['ms'] for s in r['spans'] if s['name'] == name and s.get('phase', 'game') == 'game') for r in runs]
            summary['stages'][name] = {**stats(values), 'calls': sum(s['name'] == name and s.get('phase', 'game') == 'game' for r in runs for s in r['spans'])}
            summary['stages'][name]['per_call'] = stats([s['ms'] for r in runs for s in r['spans'] if s['name'] == name and s.get('phase', 'game') == 'game'])
        (args.output / 'summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding='utf-8')
        print(json.dumps(summary, ensure_ascii=True), flush=True)
        return 1 if any(r.get('error_type') or r.get('dynamic_status') in {'error', 'no_result'}
                        or r.get('expansion_status') in {'error', 'no_result'} for r in runs) else 0


if __name__ == '__main__':
    raise SystemExit(main())

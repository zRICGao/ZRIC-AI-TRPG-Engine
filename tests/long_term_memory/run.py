"""Controlled RAG ablation using root production context and real LLM answers.

Default: offline context/evidence audit only. --live: real paired model calls.
Only the knowledge.retrieve boundary is removed in the no-RAG arm.
"""
import argparse
from contextlib import nullcontext
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import random
import sys
import time
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from evaluation_support import ROOT, Sandbox, fingerprints
from scoring import grade, metrics

SYSTEM = ('你是历史事实核对员。只依据所提供的已确认记录回答。'
          '记录中没有答案时必须返回 JSON 对象 {"answer":"UNKNOWN"}，不能只输出裸文本 UNKNOWN。'
          '遇到变更，以时间较晚的明确更新为准。只返回 JSON 对象 {"answer":"最短完整答案"}，'
          '不要解释、不要列出多个可能答案、不要附加证据编号。')


def seed_history(s, cases):
    records = []
    answerable = [case for case in cases if case['history']]
    # Interleave unrelated sessions so retrieval cannot rely on contiguous answers.
    for i, case in enumerate(answerable):
        records.extend([case['history'][0], f'巡逻记录{i+1}：队伍清点普通蜡烛，未发现其他线索。'])
    for case in answerable:
        records.extend(case['history'][1:])
    records += [f'日常值班记录{i+1}：队伍打扫公共大厅并结束值班，无新线索。' for i in range(60)]
    # Preserve exact original records via the real archival failure fallback. No
    # summary model may destroy or invent a gold fact before the paired experiment.
    with patch.object(s.providers.generation, 'generate', side_effect=RuntimeError('controlled archival fallback')):
        for i, text in enumerate(records):
            s.memory._l1_append(s.conn, f'第{i+1:03d}轮', '确认记录', text)
            rows = s.conn.execute('SELECT * FROM memory_l1 ORDER BY id DESC').fetchall()
            if len(rows) > s.memory.L1_MAX_ENTRIES:
                s.memory._l1_evict_to_l3(s.conn, list(reversed(rows[s.memory.L1_MAX_ENTRIES:])))
    recent = s.memory.l1_get_working_context(s.conn)
    for case in cases:
        for answer in case['answers']:
            if answer in recent:
                raise AssertionError('Historical answer leaked into L1')
    return dict(total_turns=len(records), recent_turns=s.conn.execute('SELECT count(*) FROM memory_l1').fetchone()[0],
        archived_documents=s.conn.execute("SELECT count(*) FROM rag_documents WHERE source='memory_l3_eviction'").fetchone()[0],
        archive_policy='production raw-source fallback, no summary generation',
        session_summary='empty controlled fixture', historical_gap_turns=60)


def contexts(s, case):
    from knowledge import ContextBundle
    import knowledge
    real_retrieve = knowledge.retrieve
    bundles = []
    def capture(*args, **kwargs):
        bundle = real_retrieve(*args, **kwargs)
        bundles.append(bundle)
        return bundle
    with patch('knowledge.retrieve', side_effect=capture):
        enabled = s.agent.build_system_context(s.conn, case['question'])
    with patch('knowledge.retrieve', return_value=ContextBundle()) as disabled_retrieve:
        disabled = s.agent.build_system_context(s.conn, case['question'])
    assert disabled_retrieve.call_count == 1
    assert enabled[:6]+enabled[7:] == disabled[:6]+disabled[7:]
    assert disabled[6] == ''
    for answer in case['answers']:
        assert answer not in '\n'.join(disabled), 'Answer leaked into no-RAG context'
    bundle = bundles[0]
    return {'rag_on': enabled, 'rag_off': disabled}, bundle


def paired_summary(rows):
    result = {arm: metrics([r for r in rows if r['arm'] == arm]) for arm in ('rag_on', 'rag_off')}
    by_case = {}
    for row in rows:
        if row['answerable']:
            by_case.setdefault((row['repeat'], row['id']), {})[row['arm']] = row
    pairs = [v for v in by_case.values() if len(v) == 2 and all(r.get('grade') is not None for r in v.values())]
    delta = [int(p['rag_on']['grade']['correct'])-int(p['rag_off']['grade']['correct']) for p in pairs]
    result['paired'] = dict(completed=len(pairs), historical_accuracy_delta=sum(delta)/len(delta) if delta else None,
        rag_only_correct=delta.count(1), no_rag_only_correct=delta.count(-1), ties=delta.count(0))
    return result


def write_report(path, report):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')


def run(args):
    fixture = HERE/'cases.json'
    cases = json.loads(fixture.read_text(encoding='utf-8'))['cases']
    before = fingerprints()
    report = dict(timestamp=datetime.now(timezone.utc).isoformat(), source=str(ROOT), source_sha256=before,
        fixture_sha256=hashlib.sha256(fixture.read_bytes()).hexdigest(), mode='live' if args.live else 'context_only',
        seed=args.seed, repeats=args.repeats, system_prompt=SYSTEM, prompt_version=2,
        evaluator_sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in (Path(__file__), HERE/'scoring.py', HERE.parent/'evaluation_support.py')},
        retrieval='production lexical retrieval; embeddings and reranking disabled in both arms',
        ablation='knowledge.retrieve returns empty ContextBundle only in rag_off',
        limitations=['synthetic GM-scoped history', 'controlled empty session summary',
                    'archival compression excluded; raw-source fallback', 'exact-match grading, no semantic judge',
                    'custom QA prompt over production build_system_context; not the narrative generation endpoint'],
        status='running', rows=[], context_audit=[])
    with Sandbox() as s:
        report['model'] = s.providers.generation.settings.model
        report['generation'] = dict(temperature=0, max_tokens=128, timeout=45, seed_supported=False)
        if args.live:
            try:
                s.providers.generation.check_connection()
            except Exception as exc:
                report.update(status='blocked', preflight_error=dict(type=type(exc).__name__, code=getattr(exc, 'code', None)),
                              source_unchanged=before == fingerprints())
                write_report(args.output, report)
                print('BLOCKED: generation service preflight failed; see report.', flush=True)
                return 2
        report['history'] = seed_history(s, cases)
        cached = {}
        for case in cases:
            pair, bundle = contexts(s, case)
            cached[case['id']] = pair
            hit = any(a in pair['rag_on'][6] for a in case['answers']) if case['answers'] else None
            report['context_audit'].append(dict(id=case['id'], answerable=bool(case['answers']),
                gold_in_retrieval=hit, evidence=bundle.evidence, trace=bundle.trace,
                non_rag_context_identical=True, no_rag_answer_leak=False,
                context_sha256={arm:hashlib.sha256('\n'.join(ctx).encode()).hexdigest() for arm,ctx in pair.items()}))
        hits = [r for r in report['context_audit'] if r['answerable']]
        report['retrieval_gold_coverage'] = sum(r['gold_in_retrieval'] for r in hits)/len(hits)
        if not args.live:
            report.update(status='context_only_complete', source_unchanged=before == fingerprints(),
                answer_accuracy=None, note='No model answers generated; context coverage is NOT answer accuracy.')
            write_report(args.output, report)
            print(f'Context audit complete: {len(cases)} pairs; gold coverage {report["retrieval_gold_coverage"]:.1%}.', flush=True)
            return 0
        rng = random.Random(args.seed)
        for repeat in range(args.repeats):
            ordered = cases.copy()
            rng.shuffle(ordered)
            for index, case in enumerate(ordered):
                # Alternate first arm for 15/15 balance on each complete 30-case run.
                arms = ('rag_on','rag_off') if (index+repeat)%2 else ('rag_off','rag_on')
                for arm in arms:
                    context = cached[case['id']][arm]
                    user = '已确认上下文：\n'+'\n\n'.join(context)+'\n\n问题：'+case['question']
                    row = dict(id=case['id'], repeat=repeat+1, category=case['category'], arm=arm,
                               answerable=bool(case['answers']), question=case['question'],
                               prompt_sha256=hashlib.sha256((SYSTEM+user).encode()).hexdigest(), grade=None)
                    started = time.perf_counter()
                    try:
                        raw = s.providers.generation.generate(SYSTEM, user, temperature=0, max_tokens=128, timeout=45)
                        row.update(raw_answer=raw, grade=grade(raw, case))
                    except Exception as exc:
                        # Avoid persisting credentials or arbitrary upstream error bodies.
                        row['error'] = dict(type=type(exc).__name__, code=getattr(exc, 'code', None))
                    row['seconds'] = round(time.perf_counter()-started, 3)
                    report['rows'].append(row)
                    report['metrics'] = paired_summary(report['rows'])
                    write_report(args.output, report)
                    print(f'{len(report["rows"])}/{len(cases)*2*args.repeats} {case["id"]} {arm}: '
                          f'{row["grade"]["correct"] if row["grade"] else "ERROR"}', flush=True)
        report.update(status='complete' if all(r['grade'] is not None for r in report['rows']) else 'incomplete',
                      source_unchanged=before == fingerprints())
        write_report(args.output, report)
        return 0 if report['status'] == 'complete' and report['source_unchanged'] else 2


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--live', action='store_true', help='Use configured real model (60 calls per repeat).')
    parser.add_argument('--repeats', type=int, default=1)
    parser.add_argument('--seed', type=int, default=20261106)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error('--repeats must be positive')
    args.output = args.output or HERE/'results'/('live.json' if args.live else 'context_only.json')
    sys.exit(run(args))

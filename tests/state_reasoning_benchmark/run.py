"""Paired component benchmark for root main.py. --plan needs no application imports."""
import argparse
from contextlib import ExitStack,closing
from dataclasses import replace
from datetime import datetime,timezone
import hashlib
import json
import os
from pathlib import Path
import platform
import random
import sys
import time
from unittest.mock import patch
from urllib.parse import urlsplit

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from state_reasoning_benchmark.cases import cases,public_case
from state_reasoning_benchmark.integration import pack,digest,build,make_context,audit_contract
from state_reasoning_benchmark.runtime import Sandbox,Recorder,BudgetStop,no_network
from state_reasoning_benchmark.scoring import grade,coverage,summarize,paired,stability

SYSTEM=('你是封闭世界记录核对员，只依据所给记录回答。current 是当前状态，historical 是历史观察；'
        '说法、信念、承诺、假设不能直接当作已经发生的事实。按时间、来源有效性和适用队伍判断。'
        '证据不足或指代有歧义时回答 UNKNOWN。只输出 JSON：'
        '{"answer":"最短答案","citations":[{"source_id":"原始事件ID","quote":"原文逐字片段"}]}。'
        '布尔答案用 true/false，数量用阿拉伯数字；UNKNOWN 的 citations 必须为空。'
        '其他答案必须引用足够的原始证据，复合计算须引用所有必要事件。不得把多个副本当成独立证据。')


def fingerprints(root):
    return {p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(root.glob('*.py'))}


def plan(args,selected):
    events=sum(len(c['events']) for c in selected)*len(args.gaps)*args.repeats
    builds=len(selected)*len(args.arms)*len(args.gaps)*args.repeats
    probes=sum(len(c['probes']) for c in selected)*len(args.arms)*len(args.gaps)*len(args.budgets)*args.repeats
    parser=events*sum(a!='text' for a in args.arms)*args.rounds
    judge=events*sum(a=='full' for a in args.arms)*args.rounds*3*3
    return dict(worlds=len(selected),families=len({c['family'] for c in selected}),
        probes_per_configuration=sum(len(c['probes']) for c in selected),builds=builds,
        planned_contexts=probes,planned_answers=probes if args.mode=='live' else 0,
        interpreted_events=events*sum(a!='text' for a in args.arms),
        parser_attempts_upper_bound=parser if args.mode=='live' else 0,
        decision_attempts_upper_bound=judge if args.mode=='live' else 0,
        total_attempts_upper_bound=parser+judge+probes if args.mode=='live' else 0,
        note='Conservative ceiling: 24 questions, batches of 8, at most 3 provider stages. '
             'The call cap may stop an incomplete experiment. Builds reused across context budgets.')


def metric_cost(attempts):
    usages=[r['usage'] for r in attempts if r.get('usage') is not None]
    return dict(provider_attempts=len(attempts),failures=sum(r.get('status')=='error' for r in attempts),
        attempts_with_usage=len(usages),
        reported_prompt_tokens=sum(u.get('prompt_tokens') or 0 for u in usages) if usages else None,
        reported_completion_tokens=sum(u.get('completion_tokens') or 0 for u in usages) if usages else None,
        all_attempts_have_usage=len(usages)==len(attempts) if attempts else None,
        total_provider_ms=round(sum(r['ms'] for r in attempts if 'ms' in r),3))


def write_report(path,report):
    rows,mode=report['rows'],report['mode']
    report['metrics']=summarize(rows,mode)
    report['paired']=paired(rows,mode)
    if 'no_jev' in report['configuration']['arms']:
        report['paired_judge_ablation']=paired(rows,mode,reference='no_jev')
    report['stability']=stability(rows,mode)
    report['by_budget_gap']={f'{b}/{g}':dict(metrics=summarize([r for r in rows if r['budget']==b and r['gap']==g],mode),
        paired=paired([r for r in rows if r['budget']==b and r['gap']==g],mode))
        for b in report['configuration']['budgets'] for g in report['configuration']['gaps']}
    report['by_category']={c:summarize([r for r in rows if r['category']==c],mode) for c in sorted({r['category'] for r in rows})}
    report['cost']=metric_cost(report['provider_attempts'])
    report['cost_by_arm_phase']={f'{a}/{p}':metric_cost([r for r in report['provider_attempts'] if r.get('arm')==a and r.get('phase')==p])
        for a in report['configuration']['arms'] for p in ('interpretation','answer')}
    path.parent.mkdir(parents=True,exist_ok=True)
    pending=path.with_suffix('.pending')
    pending.write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    os.replace(pending,path)


def run(args,selected):
    before=fingerprints(args.root)
    report=dict(schema_version=1,mode=args.mode,timestamp=datetime.now(timezone.utc).isoformat(),
        source=str(args.root),source_sha256=before,fixture_sha256=digest(selected),
        harness_sha256=fingerprints(HERE),python=platform.python_version(),platform=platform.platform(),
        configuration={k:str(v) if isinstance(v,Path) else v for k,v in vars(args).items() if k!='output'},
        plan=plan(args,selected),system_prompt=SYSTEM,status='running',rows=[],builds=[],provider_attempts=[],
        readout='Component QA over root raw-event RAG plus state query/context, not full narrative endpoint',
        limitations=['Lexical retrieval only; embedding, reranking, wiki synthesis disabled in every arm',
            'Current-transition ingestion; distractors are preexisting unparsed archives after relevant events',
            'Synthetic short sources and a custom QA reader; no full narration or background-worker claims',
            'Semantic live state correctness requires blinded human review of the exported state/rule records',
            'Audit uses supplied proposals and accept-all semantic judgements, so has no model-quality accuracy',
            'Provider attempts include preflight failures/fallbacks; missing token usage is not estimated',
            'New requests stop at time/call caps; an in-flight request may last up to configured timeout'])
    lookup={}
    for repeat in range(args.repeats):
        for case in selected:
            for gap in args.gaps:
                for arm in args.arms:
                    for budget in args.budgets:
                        for q in case['probes']:
                            row=dict(case=case['id'],family=case['family'],category=case['category'],probe=q['id'],
                                question=q['question'],answerable=bool(q['answers']),repeat=repeat+1,gap=gap,arm=arm,
                                budget=budget,status='not_run',grade=None)
                            report['rows'].append(row)
                            lookup[(repeat,case['id'],gap,arm,budget,q['id'])]=row
    recorder=Recorder(args.max_remote_calls or 0,args.max_seconds)
    report['provider_attempts']=recorder.rows
    write_report(args.output,report)
    missing=[p for p in ('main.py','world.py','state_reasoning.py','state_query.py','state_store.py') if not (args.root/p).is_file()]
    try:
        if missing:
            report.update(status='blocked_missing_root',missing_files=missing)
            return 2
        with ExitStack() as stack:
            if args.mode=='audit': stack.enter_context(no_network())
            stack.enter_context(patch.dict(os.environ,{'STATE_REASONING_ENABLED':'true','STATE_REASONING_ROUNDS':str(args.rounds),
                'STATE_REASONING_MAX_QUESTIONS':'24','STATE_REASONING_DECISION_BATCH_SIZE':'8',
                'STATE_REASONING_MAX_TOKENS':str(args.parser_max_tokens),'STATE_REASONING_MAX_INPUT_CHARS':'80000'}))
            s=stack.enter_context(Sandbox(args.root))
            report['database_opens']=s.opened
            stack.enter_context(patch.object(s.providers.generation,'settings',replace(s.providers.generation.settings,
                timeout=args.timeout,decision_timeout=args.timeout)))
            stack.enter_context(recorder.install(s.providers))
            settings=s.providers.generation.settings
            report['providers']=dict(model=settings.model,small_model=settings.small_model,decision_provider=settings.decision_provider,
                jev_model=settings.jev_model,generation_host=urlsplit(settings.base_url).hostname,
                decision_host=urlsplit(settings.jev_url).hostname,temperature=0,seed_supported=False,timeout=args.timeout,
                automatic_transport_retries=0)
            from database import connect_db
            rng=random.Random(args.seed); completed=0
            for repeat in range(args.repeats):
                order=selected.copy(); rng.shuffle(order)
                for ci,case in enumerate(order):
                    for gap in args.gaps:
                        shift=(ci+repeat)%len(args.arms)
                        arms=args.arms[shift:]+args.arms[:shift]
                        for arm in arms:
                            recorder.check_time()
                            recorder.tag=dict(case=case['id'],repeat=repeat+1,gap=gap,arm=arm)
                            with closing(connect_db(str(s.folder/f'build_{completed}.db'))) as conn:
                                s.conn.backup(conn)
                                outcome=build(conn,case,arm,gap,args,recorder)
                                outcome.update(case=case['id'],repeat=repeat+1,gap=gap,arm=arm)
                                outcome['contract_checks']=audit_contract(conn,case,arm) if args.mode=='audit' else None
                                report['builds'].append(outcome)
                                for budget in args.budgets:
                                    for q in case['probes']:
                                        recorder.check_time()
                                        row=lookup[(repeat,case['id'],gap,arm,budget,q['id'])]
                                        recorder.tag.update(phase='answer',probe=q['id'],budget=budget)
                                        public_q=next(p for p in public_case(case)['probes'] if p['id']==q['id'])
                                        readout=make_context(conn,public_q['question'],public_q.get('timeline_id'),arm,budget)
                                        ids={e['id']:e['source_id'] for e in case['events']}
                                        row.update({k:v for k,v in readout.items() if k!='sources'})
                                        row.update(status='audit_complete',coverage=coverage(q,ids,readout['exposed']),
                                            context_scope_leak=any(v in readout['context'] for v in q.get('forbidden',[])))
                                        if args.mode=='live':
                                            prompt='记录（每行一个 JSON）：\n'+readout['context']+'\n问题：'+public_q['question']
                                            row['prompt_sha256']=digest([SYSTEM,prompt]); start=time.perf_counter()
                                            try:
                                                raw=s.providers.generation.generate(SYSTEM,prompt,json_mode=True,temperature=0,
                                                    max_tokens=args.answer_max_tokens,timeout=args.timeout)
                                                row.update(raw_answer=raw,status='answered',grade=grade(raw,q,readout['sources'],ids,readout['exposed']))
                                            except Exception as exc:
                                                row.update(status='error',error_type=type(exc).__name__,error_code=getattr(exc,'code',None))
                                            finally: row['answer_ms']=round((time.perf_counter()-start)*1000,3)
                                        write_report(args.output,report)
                            completed+=1
                            print(f"{completed}/{report['plan']['builds']} {case['id']} {arm} gap={gap}",flush=True)
            report['status']='audit_complete' if args.mode=='audit' else ('complete' if all(r['grade'] is not None for r in report['rows']) else 'incomplete')
    except BudgetStop as exc:
        report.update(status='budget_stopped',stop_reason=str(exc))
    except Exception as exc:
        report.update(status='error',error_type=type(exc).__name__)
        print(f'Benchmark stopped: {type(exc).__name__}; inspect checkpoint, no provider error body exported.',flush=True)
    finally:
        report['source_unchanged']=before==fingerprints(args.root)
        groups={}; raw={}
        for b in report['builds']: groups.setdefault((b['case'],b['gap'],b['repeat']),[]).append(b['input_hash'])
        for r in report['rows']:
            if 'raw_retrieval_hash' in r: raw.setdefault((r['case'],r['probe'],r['gap'],r['budget'],r['repeat']),[]).append(r['raw_retrieval_hash'])
        report['same_raw_inputs_across_completed_arms']=all(len(set(v))==1 for v in groups.values()) if groups else None
        report['same_raw_retrieval_across_completed_arms']=all(len(set(v))==1 for v in raw.values()) if raw else None
        report['all_sqlite_integrity_ok']=all(b['integrity']=='ok' for b in report['builds']) if report['builds'] else None
        checks=[c for b in report['builds'] for c in b.get('contract_checks') or []]
        report['audit_contract']=dict(total=len(checks),passed=sum(c['ok'] for c in checks),failed=sum(not c['ok'] for c in checks)) if args.mode=='audit' else None
        write_report(args.output,report)
        print(pack(dict(status=report['status'],audit_contract=report['audit_contract'],provider_attempts=len(recorder.rows),output=str(args.output))),flush=True)
    ok=report['status'] in ('complete','audit_complete') and report['source_unchanged'] and \
        report['same_raw_inputs_across_completed_arms'] and report['same_raw_retrieval_across_completed_arms'] and report['all_sqlite_integrity_ok']
    if args.mode=='audit': ok=ok and not report['audit_contract']['failed']
    return 0 if ok else 2


def cli():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=HERE.parents[1],help='Project root containing main.py, never track_2b')
    p.add_argument('--mode',choices=['audit','live'],default='audit')
    p.add_argument('--plan',action='store_true')
    p.add_argument('--split',choices=['dev','eval','all'],default='all')
    p.add_argument('--cases',nargs='+')
    p.add_argument('--arms',nargs='+',choices=['text','full','no_jev'],default=['text','full'])
    p.add_argument('--gaps',nargs='+',type=int,default=[8])
    p.add_argument('--budgets',nargs='+',type=int,default=[2400,6000])
    p.add_argument('--repeats',type=int,default=1)
    p.add_argument('--seed',type=int,default=20261125)
    p.add_argument('--rounds',type=int,default=2)
    p.add_argument('--parser-max-tokens',type=int,default=4500)
    p.add_argument('--answer-max-tokens',type=int,default=512)
    p.add_argument('--max-remote-calls',type=int)
    p.add_argument('--max-seconds',type=int,default=3600)
    p.add_argument('--timeout',type=int,default=45)
    p.add_argument('--output',type=Path)
    args=p.parse_args(); args.root=args.root.resolve()
    if args.root.name=='track_2b': p.error('Use the project root containing main.py, not track_2b')
    if args.mode=='live' and not args.plan and (not args.max_remote_calls or args.max_remote_calls<1):
        p.error('live requires an explicit positive --max-remote-calls')
    if not 1<=args.rounds<=4 or min(args.gaps)<0 or min(args.budgets)<500 or min(args.repeats,args.max_seconds,args.timeout,args.parser_max_tokens,args.answer_max_tokens)<1:
        p.error('Counts must be positive; gap >=0; budget >=500; rounds 1..4')
    if any(len(v)!=len(set(v)) for v in (args.arms,args.gaps,args.budgets)):
        p.error('Duplicate arms/gaps/budgets are not allowed')
    selected=[c for c in cases() if (args.split=='all' or c['split']==args.split) and (not args.cases or c['id'] in args.cases)]
    if not selected or args.cases and set(args.cases)-{c['id'] for c in selected}: p.error('Unknown case IDs or wrong split')
    if args.plan: print(json.dumps(plan(args,selected),ensure_ascii=False,indent=2)); return 0
    args.output=args.output or HERE/'results'/f'{args.mode}_{datetime.now(timezone.utc):%Y%m%d_%H%M%S}.json'
    if args.output.suffix!='.json': p.error('--output must be a .json report path')
    return run(args,selected)


if __name__=='__main__': sys.exit(cli())

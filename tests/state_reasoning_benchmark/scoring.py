"""Exact answers, source-bound citation checks, paired family-cluster summaries."""
import json
import random
import statistics
import unicodedata


def normalize(value):
    return ''.join(unicodedata.normalize('NFKC',value).casefold().split()).rstrip('。.!！')


def evidence_in_packet(lines):
    exposed={}
    def visit(value):
        if isinstance(value,list):
            for child in value: visit(child)
        elif isinstance(value,dict):
            source,quote=value.get('source_id'),value.get('quote',value.get('text'))
            if isinstance(source,str) and isinstance(quote,str): exposed.setdefault(source,[]).append(quote)
            for child in value.values(): visit(child)
    for line in lines: visit(json.loads(line))
    return exposed


def coverage(probe,event_ids,exposed):
    hits=[any(g['span'] in text for text in exposed.get(event_ids[g['event']],[])) for g in probe['evidence']]
    return dict(gold_groups=len(hits),found=sum(hits),recall=sum(hits)/len(hits) if hits else None,
                complete=all(hits) if hits else None)


def _unique_object(pairs):
    obj={}
    for key,value in pairs:
        if key in obj: raise ValueError('Duplicate JSON key')
        obj[key]=value
    return obj


def grade(raw,probe,sources,event_ids,exposed):
    invalid=dict(valid=False,correct=False,grounded=False,unsupported=None,stale=False,leaked=False,answer=None)
    try:
        data=json.loads(raw,object_pairs_hook=_unique_object)
        if not isinstance(data,dict) or set(data)!={'answer','citations'} or not isinstance(data['answer'],str) or not isinstance(data['citations'],list):
            return invalid
        if any(not isinstance(c,dict) or set(c)!={'source_id','quote'} or
               not all(isinstance(v,str) and v for v in c.values()) for c in data['citations']): return invalid
    except (ValueError,TypeError): return invalid
    answer=normalize(data['answer'])
    expected={normalize(a) for a in probe['answers']} if probe['answers'] else {'unknown'}
    citations=data['citations']
    valid=[c['source_id'] in sources and c['quote'] in sources[c['source_id']] and
           any(c['quote'] in text for text in exposed.get(c['source_id'],[])) for c in citations]
    covered=[any(ok and c['source_id']==event_ids[g['event']] and g['span'] in c['quote']
                 for c,ok in zip(citations,valid)) for g in probe['evidence']]
    correct=answer in expected
    grounded=correct and all(valid) and (bool(citations) and all(covered) if covered else not citations)
    return dict(valid=True,correct=correct,grounded=grounded,answer=data['answer'],abstained=answer=='unknown',
                unsupported=bool(citations) and not all(valid),citation_valid_count=sum(valid),citation_count=len(valid),
                evidence_group_recall=sum(covered)/len(covered) if covered else None,
                stale=answer in {normalize(a) for a in probe.get('obsolete',[])},
                leaked=any(normalize(a) in answer for a in probe.get('forbidden',[])))


def mean(values):
    return statistics.mean(values) if values else None


def summarize(rows,mode):
    result={}
    for arm in sorted({r['arm'] for r in rows}):
        items=[r for r in rows if r['arm']==arm]
        done=[r for r in items if r.get('grade') is not None]
        live=mode=='live'
        result[arm]=dict(planned=len(items),completed_answers=len(done),
            all_planned_accuracy=mean([bool(r.get('grade') and r['grade']['correct']) for r in items]) if live else None,
            completed_accuracy=mean([r['grade']['correct'] for r in done]) if live else None,
            grounded_accuracy=mean([bool(r.get('grade') and r['grade']['grounded']) for r in items]) if live else None,
            known_accuracy=mean([r['grade']['correct'] for r in done if r['answerable']]) if live else None,
            unknown_accuracy=mean([r['grade']['correct'] for r in done if not r['answerable']]) if live else None,
            stale_errors=sum(r['grade']['stale'] for r in done) if live else None,
            leaked_answers=sum(r['grade']['leaked'] for r in done) if live else None,
            invalid_format=sum(not r['grade']['valid'] for r in done) if live else None,
            context_scope_leaks=sum(bool(r.get('context_scope_leak')) for r in items),
            evidence_complete=mean([r['coverage']['complete'] for r in items if r.get('coverage',{}).get('complete') is not None]),
            mean_context_chars=mean([r['context_chars'] for r in items if 'context_chars' in r]),
            mean_answer_ms=mean([r['answer_ms'] for r in done]))
    return result


def paired(rows,mode,seed=73421,reference='text',treatment='full'):
    if mode!='live': return dict(complete_pairs=0,accuracy_delta=None,family_bootstrap_95=None)
    pairs={}
    for r in rows:
        if r['arm'] in (reference,treatment):
            pairs.setdefault((r['case'],r['probe'],r['gap'],r['budget'],r['repeat']),{})[r['arm']]=r
    complete,clusters=[],{}
    for pair in pairs.values():
        if set(pair)!={reference,treatment} or any(r.get('grade') is None for r in pair.values()): continue
        delta=int(pair[treatment]['grade']['correct'])-int(pair[reference]['grade']['correct'])
        complete.append(delta)
        clusters.setdefault(pair[treatment]['family'],[]).append(delta)
    means=[mean(v) for v in clusters.values()]
    rng=random.Random(seed)
    samples=sorted(mean(rng.choices(means,k=len(means))) for _ in range(2000)) if len(means)>1 else []
    return dict(reference=reference,treatment=treatment,planned_pair_slots=len(pairs),complete_pairs=len(complete),
                incomplete_pairs=len(pairs)-len(complete),accuracy_delta=mean(complete),
                treatment_only_correct=complete.count(1),reference_only_correct=complete.count(-1),
                independent_families=len(means),family_macro_delta=mean(means),
                family_bootstrap_95=[samples[49],samples[1949]] if samples else None,
                note='Exploratory cluster interval on family means. Incomplete pairs excluded; all-planned accuracy is separate.')


def stability(rows,mode):
    if mode!='live': return None
    groups={}
    for r in rows: groups.setdefault((r['case'],r['probe'],r['gap'],r['budget'],r['arm']),[]).append(r)
    result={}
    for arm in sorted({r['arm'] for r in rows}):
        planned=[v for k,v in groups.items() if k[-1]==arm and len(v)>1]
        done=[v for v in planned if all(r.get('grade') and r['grade']['valid'] for r in v)]
        result[arm]=dict(repeated_items=len(planned),completed_repeated_items=len(done),
            identical_answer_rate=mean([len({normalize(r['grade']['answer']) for r in v})==1 for v in done]),
            always_correct_rate=mean([all(r['grade']['correct'] for r in v) for v in done]))
    return result

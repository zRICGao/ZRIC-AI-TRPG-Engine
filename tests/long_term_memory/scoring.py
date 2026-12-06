"""Strict, predeclared answer grading; never score source hits as answers."""
import json
import unicodedata


def normalize(value):
    return ''.join(unicodedata.normalize('NFKC', value).casefold().split()).rstrip('。.!！')


def grade(raw, case):
    try:
        value = json.loads(raw)
        if not isinstance(value, dict) or set(value) != {'answer'} or not isinstance(value['answer'], str):
            raise ValueError('expected exactly one string answer field')
    except (ValueError, TypeError):
        return dict(correct=False, valid=False, abstained=False, answer=None)
    answer = normalize(value['answer'])
    abstained = answer == 'unknown'
    accepted = {normalize(a) for a in case['answers']} if case['answers'] else {'unknown'}
    return dict(correct=answer in accepted, valid=True, abstained=abstained, answer=value['answer'])


def metrics(rows):
    completed = [r for r in rows if r.get('grade') is not None]
    answerable = [r for r in completed if r['answerable']]
    unknown = [r for r in completed if not r['answerable']]
    rate = lambda items, key: sum(r['grade'][key] for r in items)/len(items) if items else None
    return dict(planned=len(rows), completed=len(completed), errors=len(rows)-len(completed),
        historical_accuracy=rate(answerable, 'correct'), historical_denominator=len(answerable),
        unanswerable_accuracy=rate(unknown, 'correct'), unanswerable_denominator=len(unknown),
        overall_accuracy=rate(completed, 'correct'), format_accuracy=rate(completed, 'valid'),
        # Infrastructure failures cannot inflate the primary all-planned success rate.
        all_planned_historical_accuracy=sum(r['grade']['correct'] for r in answerable)/sum(r['answerable'] for r in rows)
            if any(r['answerable'] for r in rows) else None)

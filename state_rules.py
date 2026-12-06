"""Three-valued expressions with semantic leaves and model-defined effect programs."""
import operator
from copy import deepcopy
from state_protocol import Effect
from state_query import read, slot

COMPARE = {'eq': operator.eq, 'ne': operator.ne, 'gt': operator.gt, 'ge': operator.ge,
           'lt': operator.lt, 'le': operator.le, 'contains': lambda a, b: b in a}


def evaluate(expression, snapshot, semantic=None, rules=None, stack=(), collect_all=False):
    semantic = semantic or {}
    rules = rules if rules is not None else snapshot.get('rules', {})
    if not isinstance(expression, dict) or len(stack) > 24:
        raise ValueError('Invalid or recursive logical expression')
    op = expression.get('op')
    if not isinstance(op, str): raise ValueError('Logical operator must be a string')
    dependencies, questions = [], {}
    if op in ('and', 'or', 'not'):
        args = expression.get('args')
        if not isinstance(args, list) or not args or (op == 'not' and len(args) != 1):
            raise ValueError('Logical operator has invalid operands')
        values = []
        for child in args:
            result = evaluate(child, snapshot, semantic, rules, (*stack, op), collect_all)
            values.append(result['value']); dependencies.extend(result['dependencies'])
            for key, question in result['questions'].items():
                if key in questions and questions[key] != question:
                    raise ValueError('Semantic condition ID has conflicting meanings')
                questions[key] = question
        if op == 'and': value = False if False in values else None if None in values else True
        elif op == 'or': value = True if True in values else None if None in values else False
        else: value = None if values[0] is None else not values[0]
        # A decisive Boolean result does not need more semantic IO.
        if value is not None and not collect_all: questions = {}
    elif op == 'semantic':
        key, question = expression.get('id'), expression.get('question')
        if not isinstance(key, str) or not key or not isinstance(question, str) or not question.strip():
            raise ValueError('Semantic condition needs an ID and a question')
        value = semantic.get(key)
        if value is not None and type(value) is not bool:
            raise ValueError('Semantic result must be true, false or unknown')
        if key not in semantic: questions[key] = question
    elif op == 'rule':
        key = expression.get('key')
        if not isinstance(key, str) or not key: raise ValueError('Rule reference needs a key')
        if key in stack: raise ValueError('Cyclic rule dependency: '+str(key))
        rule = rules.get(key)
        if rule is None:
            return dict(value=None, dependencies=[], questions={})
        rule = rule.get('definition', rule)
        return evaluate(rule['condition'], snapshot, semantic, rules, (*stack, key), collect_all)
    elif op in COMPARE or op == 'exists':
        result = read(snapshot, expression.get('query', {}))
        dependencies.append(result)
        if not result['known']: value = None
        elif op == 'exists': value = True
        else:
            try:
                a, b = result['value'], expression['value']
                if op != 'contains' and (type(a) is bool) != (type(b) is bool): raise TypeError('Boolean is not a number')
                value = bool(COMPARE[op](a, b))
            except (TypeError, KeyError): raise ValueError('Comparison has incompatible values') from None
    else:
        raise ValueError('Unknown logical operator: '+str(op))
    return dict(value=value, dependencies=dependencies, questions=questions)


def effect_change(effect, snapshot, definitions, visibility, validate_only=False):
    from world import _check_value
    effect = Effect.model_validate(effect).model_dump()
    for uid in (effect['entity_uid'], effect['target_uid']):
        if uid and uid not in snapshot['entities']: raise ValueError('Effect references an unavailable entity')
    definition = definitions.get(effect['state_key'])
    if definition is None: raise ValueError('Effect references an undefined state')
    if effect['op'] == 'add':
        if definition['value_type'] not in ('integer', 'number') or type(effect['value']) not in (int, float):
            raise ValueError('Addition requires a numeric definition and delta')
        if definition['value_type'] == 'integer' and type(effect['value']) is not int:
            raise ValueError('Integer state requires an integer delta')
        if validate_only: return {**effect, 'visibility': visibility}
        current = read(snapshot, {k: effect[k] for k in ('entity_uid', 'state_key', 'target_uid')})
        if not current['known'] or type(current['value']) not in (int, float) or type(effect['value']) not in (int, float):
            raise ValueError('Numeric addition requires a known numeric state')
        effect['value'] += current['value']; effect['op'] = 'set'
    if effect['op'] == 'set': _check_value(definition, effect['value'])
    if effect['expires_at_tick'] is not None and effect['expires_at_tick'] <= snapshot['tick']:
        raise ValueError('New state already expired')
    return {**effect, 'visibility': visibility}


def advance(snapshot, changes):
    result = deepcopy(snapshot)
    for change in changes:
        result['states'] = [s for s in result['states'] if slot(s) != slot(change)]
        if change['op'] != 'remove': result['states'].append(dict(change))
    return result

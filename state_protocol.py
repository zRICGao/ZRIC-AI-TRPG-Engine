"""Data contracts shared by text interpretation, queries and executable rules."""
from typing import Any, Literal
from pydantic import BaseModel, ConfigDict, Field, model_validator


class Contract(BaseModel):
    model_config = ConfigDict(extra='forbid', strict=True)


class Evidence(Contract):
    source_id: str = Field(min_length=1)
    quote: str = Field(min_length=1)


class Definition(Contract):
    key: str = Field(min_length=1, max_length=100)
    display_name: str
    description: str = Field(min_length=1)
    value_type: Literal['text', 'integer', 'number', 'boolean', 'enum', 'json']
    enum_values: list[Any] = Field(default_factory=list)
    min_value: float | int | None = None
    max_value: float | int | None = None
    effects: str = ''
    aliases: list[str] = Field(default_factory=list)


class Query(Contract):
    entity_uid: str = Field(min_length=1)
    state_key: str = Field(min_length=1)
    target_uid: str = ''


class Effect(Query):
    op: Literal['set', 'remove', 'add'] = 'set'
    value: Any = None
    expires_at_tick: int | None = Field(default=None, ge=0)


class Observation(Contract):
    id: str = Field(min_length=1)
    kind: Literal['fact', 'belief', 'claim', 'commitment', 'hypothesis']
    effect: Effect
    evidence: list[Evidence] = Field(min_length=1)
    condition: dict | None = None
    rule_key: str | None = None
    explanation: str = ''
    holder_uid: str | None = None


class Rule(Contract):
    key: str = Field(min_length=1, max_length=100)
    description: str = Field(min_length=1)
    expected_revision: int = Field(default=0, ge=0)
    lifetime: Literal['turn', 'persistent'] = 'turn'
    condition: dict
    effects: list[Effect] = Field(min_length=1, max_length=32)
    evidence: list[Evidence] = Field(min_length=1)


class Proposal(Contract):
    definitions: list[Definition] = Field(default_factory=list, max_length=32)
    observations: list[Observation] = Field(default_factory=list, max_length=48)
    rules: list[Rule] = Field(default_factory=list, max_length=12)
    use_rules: list[str] = Field(default_factory=list, max_length=16)
    queries: list[Query] = Field(default_factory=list, max_length=24)

    @model_validator(mode='after')
    def unique_keys(self):
        for items in ([x.key for x in self.definitions], [x.id for x in self.observations],
                      [x.key for x in self.rules], self.use_rules):
            if len(items) != len(set(items)):
                raise ValueError('Duplicate proposal identifiers')
        if set(self.use_rules) & {r.key for r in self.rules}:
            raise ValueError('Use the proposed rule revision, not both old and new rules')
        return self


EXPRESSION_HELP = {
    'and/or': {'op': 'and', 'args': ['expression', 'expression']},
    'not': {'op': 'not', 'args': ['expression']},
    'compare': {'op': 'eq', 'query': {'entity_uid': 'ent_...', 'state_key': 'wetness'}, 'value': 3},
    'operators': ['eq', 'ne', 'gt', 'ge', 'lt', 'le', 'contains', 'exists'],
    'semantic': {'op': 'semantic', 'id': 'usable_tool', 'question': '该工具在本次情境下是否适用？'},
    'rule': {'op': 'rule', 'key': 'registered_rule_key'},
    'unknown': '缺失、过期或不可见信息是 unknown；NOT unknown 仍是 unknown。',
}

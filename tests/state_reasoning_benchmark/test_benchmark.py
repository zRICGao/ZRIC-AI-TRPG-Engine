"""Scorer and isolation tests. These do not validate root application integration."""
from pathlib import Path
import json
import socket
import sqlite3
import sys
import tempfile
import unittest
from types import SimpleNamespace

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from state_reasoning_benchmark.cases import cases,public_case
from state_reasoning_benchmark.scoring import grade,coverage,summarize,paired,stability,evidence_in_packet
from state_reasoning_benchmark.runtime import Recorder,BudgetStop,isolated_sqlite,no_network
from state_reasoning_benchmark.run import plan,metric_cost


class BenchmarkTests(unittest.TestCase):
    def setUp(self):
        self.q=dict(answers=['6'],evidence=[dict(event='e1',span='七瓶'),dict(event='e2',span='取二还一')],
                    obsolete=['7'],forbidden=['SECRET'])
        self.ids={'e1':'event:1','e2':'event:2'}
        self.sources={'event:1':'原有七瓶','event:2':'取二还一'}
        self.packet=[json.dumps(dict(source_id=k,text=v),ensure_ascii=False) for k,v in self.sources.items()]
        self.exposed=evidence_in_packet(self.packet)
    def score(self,answer,citations=None):
        return grade(json.dumps(dict(answer=answer,citations=citations or [])),self.q,self.sources,self.ids,self.exposed)
    def row(self,arm='text',repeat=1,correct=True,family='f'):
        return dict(case='c',probe='q',gap=8,budget=2400,repeat=repeat,arm=arm,family=family,answerable=True,
            answer_ms=1,grade=dict(correct=correct,grounded=correct,valid=True,stale=False,leaked=False,answer='6' if correct else '7'))

    def test_exact_answer_no_substring_credit(self):
        self.assertFalse(self.score('16')['correct']); self.assertFalse(self.score('6 or 7')['correct'])
        self.assertTrue(self.score('６。')['correct'])
    def test_correct_but_incomplete_citations_not_grounded(self):
        result=self.score('6',[dict(source_id='event:1',quote='七瓶')])
        self.assertTrue(result['correct']); self.assertFalse(result['grounded'])
        self.assertTrue(self.score('6',[dict(source_id=k,quote=v) for k,v in self.sources.items()])['grounded'])
    def test_invalid_source_and_fabricated_quote(self):
        for c in (dict(source_id='event:999',quote='七瓶'),dict(source_id='event:1',quote='六瓶')):
            self.assertTrue(self.score('6',[c])['unsupported'])
    def test_quote_must_be_exposed_under_same_source(self):
        wrong={'event:1':['无关'],'event:2':['七瓶']}
        self.assertEqual(coverage(self.q,self.ids,wrong)['found'],0)
        raw=json.dumps(dict(answer='6',citations=[dict(source_id='event:1',quote='七瓶')]))
        self.assertTrue(grade(raw,self.q,self.sources,self.ids,wrong)['unsupported'])
    def test_revoked_or_hidden_source_is_not_grounding(self):
        raw=json.dumps(dict(answer='6',citations=[dict(source_id='event:1',quote='七瓶')]))
        self.assertTrue(grade(raw,self.q,{},self.ids,self.exposed)['unsupported'])
    def test_unknown_not_false_or_maybe(self):
        for answer,ok in [('UNKNOWN',True),('false',False),('maybe',False)]:
            self.assertEqual(grade(json.dumps(dict(answer=answer,citations=[])),dict(answers=[],evidence=[]),{}, {}, {})['correct'],ok)
    def test_malformed_contract_and_duplicate_keys(self):
        for raw in ['not json','[]','{"answer":"6","citations":[{}]}','{"answer":"6","answer":"7","citations":[]}']:
            self.assertFalse(grade(raw,self.q,{},self.ids,{})['valid'])
    def test_stale_and_leaked_answers(self):
        self.assertTrue(self.score('7')['stale']); self.assertTrue(self.score('SECRET')['leaked'])
    def test_public_allowlist_and_all_gold_spans(self):
        forbidden={'answers','evidence','oracle_facts','oracle_rule','obsolete','forbidden','family','split'}
        def keys(v):
            if isinstance(v,dict): return set(v).union(*(keys(x) for x in v.values()))
            if isinstance(v,list): return set().union(*(keys(x) for x in v))
            return set()
        for case in cases():
            self.assertFalse(keys(public_case(case))&forbidden)
            originals={e['id']:e['text'] for e in case['events']}
            for q in case['probes']:
                for g in q['evidence']: self.assertIn(g['span'],originals[g['event']])
    def test_fixture_counts_and_splits(self):
        self.assertEqual(len(cases()),14)
        self.assertEqual(len({c['family'] for c in cases()}),13)
        self.assertEqual(sum(len(c['probes']) for c in cases()),29)
        self.assertEqual(sum(c['split']=='dev' for c in cases()),4)
    def test_audit_has_no_model_accuracy(self):
        self.assertIsNone(summarize([self.row()],'audit')['text']['all_planned_accuracy'])
        self.assertIsNone(paired([self.row()],'audit')['accuracy_delta'])
    def test_incomplete_rows_remain_in_denominator(self):
        result=summarize([self.row(),{**self.row(repeat=2),'grade':None}],'live')['text']
        self.assertEqual(result['all_planned_accuracy'],.5)
        self.assertEqual(result['completed_accuracy'],1)
    def test_repeats_not_independent_families(self):
        rows=[self.row(arm=a,repeat=i,correct=a=='full') for i in (1,2,3) for a in ('text','full')]
        result=paired(rows,'live')
        self.assertEqual(result['complete_pairs'],3); self.assertEqual(result['independent_families'],1)
        self.assertIsNone(result['family_bootstrap_95'])
    def test_incomplete_pair_reported(self):
        result=paired([self.row(),{**self.row(arm='full'),'grade':None}],'live')
        self.assertEqual(result['complete_pairs'],0); self.assertEqual(result['incomplete_pairs'],1)
    def test_stable_wrong_is_not_always_correct(self):
        result=stability([self.row(repeat=i,correct=False) for i in (1,2)],'live')['text']
        self.assertEqual(result['identical_answer_rate'],1); self.assertEqual(result['always_correct_rate'],0)
    def test_sqlite_guard_blocks_outside_and_attach(self):
        with tempfile.TemporaryDirectory() as d,isolated_sqlite(d) as paths:
            conn=sqlite3.connect(str(Path(d)/'isolated.db'))
            try:
                with self.assertRaises(sqlite3.DatabaseError): conn.execute("ATTACH DATABASE ':memory:' AS forbidden")
            finally: conn.close()
            with self.assertRaises(RuntimeError): sqlite3.connect(str(Path(d).parent/'production.db'))
            self.assertEqual(len(paths),1)
    def test_call_cap_escapes_provider_exception_fallback(self):
        recorder=Recorder(1,60); recorder.call('external_decision',{},lambda:{})
        with self.assertRaises(BudgetStop):
            try: recorder.call('external_decision',{},lambda:{})
            except Exception: self.fail('Budget cap was swallowed by Exception fallback')
        self.assertEqual(len(recorder.rows),1)
    def test_deadline_blocks_next_call(self):
        recorder=Recorder(10,-1)
        with self.assertRaises(BudgetStop): recorder.call('external_decision',{},lambda:{})
        self.assertEqual(len(recorder.rows),0)
    def test_audit_network_boundary(self):
        with no_network(),socket.socket() as s:
            with self.assertRaises(RuntimeError): s.connect(('127.0.0.1',9))
    def test_missing_usage_is_not_zero_tokens(self):
        result=metric_cost([dict(status='ok',usage=None,ms=3)])
        self.assertIsNone(result['reported_prompt_tokens']); self.assertFalse(result['all_attempts_have_usage'])
    def test_plan_counts_bound_answer_and_ingestion_separately(self):
        args=SimpleNamespace(gaps=[8],budgets=[2400,6000],arms=['text','full'],repeats=1,rounds=2,mode='live')
        result=plan(args,cases())
        self.assertEqual(result['planned_answers'],116); self.assertEqual(result['interpreted_events'],21)
        self.assertEqual(result['total_attempts_upper_bound'],536)


if __name__=='__main__': unittest.main()

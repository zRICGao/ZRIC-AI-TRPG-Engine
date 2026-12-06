"""Isolation and cost boundaries. Importing this module does not import the application."""
from contextlib import contextmanager,ExitStack
from dataclasses import replace
import importlib
import json
import os
from pathlib import Path
import socket
import sqlite3
import sys
import tempfile
import time
from unittest.mock import patch


class BudgetStop(BaseException):
    """Escapes the provider chain's Exception handlers, preventing another fallback request."""


@contextmanager
def isolated_sqlite(root):
    root=Path(root).resolve()
    original=sqlite3.connect
    opened=[]
    def connect(database,*args,**kwargs):
        path=Path(database).resolve()
        if kwargs.get('uri') or not path.is_relative_to(root):
            raise RuntimeError('Database outside benchmark scratch root')
        opened.append(str(path))
        conn=original(str(path),*args,**kwargs)
        conn.set_authorizer(lambda action,*unused: sqlite3.SQLITE_DENY if action==sqlite3.SQLITE_ATTACH else sqlite3.SQLITE_OK)
        return conn
    with patch('sqlite3.connect',side_effect=connect): yield opened


@contextmanager
def no_network():
    def denied(*args,**kwargs): raise RuntimeError('Network forbidden in audit mode')
    with patch.object(socket.socket,'connect',denied),patch.object(socket.socket,'connect_ex',denied),patch('urllib.request.urlopen',denied):
        yield


class Sandbox:
    def __init__(self,root): self.root=Path(root).resolve()
    def __enter__(self):
        if 'main' in sys.modules: raise RuntimeError('Use a fresh Python process')
        missing=[n for n in ('main.py','world.py','state_reasoning.py','state_query.py','state_store.py') if not (self.root/n).is_file()]
        if missing: raise RuntimeError('Missing root application files: '+', '.join(missing))
        self.stack=ExitStack()
        try:
            scratch=self.root/'.test-tmp'; scratch.mkdir(exist_ok=True)
            self.folder=Path(self.stack.enter_context(tempfile.TemporaryDirectory(prefix='state_benchmark_',dir=scratch)))
            self.opened=self.stack.enter_context(isolated_sqlite(self.folder))
            self.stack.enter_context(patch.dict(os.environ,dict(RPG_DB_FILE=str(self.folder/'base.db'),
                RPG_CAMPAIGNS_DIR=str(self.folder/'campaigns'),RPG_CONFIG_FILE=str(self.folder/'settings.env'),
                RPG_REPORTS_DIR=str(self.folder/'reports'),WIKI_AUTO_SYNTHESIS='false',EMBEDDING_ENABLED='false',
                RERANK_ENABLED='false',LOG_LEVEL='ERROR')))
            sys.path.insert(0,str(self.root))
            self.stack.callback(lambda:sys.path.remove(str(self.root)))
            self.main=importlib.import_module('main')
            self.world=importlib.import_module('world')
            self.providers=importlib.import_module('providers')
            for name in ('main','world','knowledge','state_reasoning','state_query','state_store'):
                if Path(importlib.import_module(name).__file__).resolve()!=self.root/(name+'.py'):
                    raise RuntimeError('Wrong application source tree: '+name)
            self.stack.enter_context(patch('wiki_jobs.start_worker'))
            self.main._startup_wire_agent()
            self.stack.enter_context(patch('memory_service.maintain_memory'))
            self.stack.enter_context(patch('trigger._batch_judge_ai',return_value={}))
            self.stack.enter_context(patch.object(self.providers.generation,'settings',
                replace(self.providers.generation.settings,embedding_enabled=False,rerank_enabled=False)))
            self.conn=self.main.get_db_connection()
            self.stack.callback(self.conn.close)
            self.world.snapshot(self.conn)
            self.conn.commit()
            return self
        except BaseException:
            self.stack.close(); raise
    def __exit__(self,*args): return self.stack.__exit__(*args)


class Recorder:
    def __init__(self,max_calls,max_seconds):
        self.max_calls=max_calls; self.deadline=time.monotonic()+max_seconds
        self.rows=[]; self.tag={}
    def check_time(self):
        if time.monotonic()>=self.deadline: raise BudgetStop('Wall-time budget reached before next operation')
    def call(self,kind,request,fn):
        self.check_time()
        if len(self.rows)>=self.max_calls: raise BudgetStop('Provider-attempt cap reached')
        row=dict(index=len(self.rows),kind=kind,**self.tag,request=request,
                 input_chars=len(json.dumps(request,ensure_ascii=False)),usage=None)
        self.rows.append(row); start=time.perf_counter()
        try:
            result=fn()
            if kind=='generation':
                row['usage']=result.usage.model_dump() if getattr(result,'usage',None) else None
                row['response']=result.choices[0].message.content
                row['model']=result.model
                row['finish_reason']=result.choices[0].finish_reason
            else: row['response']={k:vars(v) for k,v in result.items()}
            row['status']='ok'
            return result
        except Exception as exc:
            row.update(status='error',error_type=type(exc).__name__,error_code=getattr(exc,'code',None)); raise
        finally: row['ms']=round((time.perf_counter()-start)*1000,3)
    @contextmanager
    def install(self,providers):
        create,judge=providers.generation.create,providers.JevDecisionProvider.evaluate
        def generate(**kwargs): return self.call('generation',kwargs.copy(),lambda:create(**kwargs))
        def decision(provider,state,questions):
            body=dict(provider=provider.provider_name,state=state,questions=questions)
            return self.call('external_decision',body,lambda:judge(provider,state,questions))
        with patch.object(providers.generation,'create',side_effect=generate),patch.object(providers.JevDecisionProvider,'evaluate',decision):
            yield

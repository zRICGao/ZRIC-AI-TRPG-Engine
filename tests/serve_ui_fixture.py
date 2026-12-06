"""Isolated local UI fixture with model responses; never uses a real API or project DB."""
import json
import os
import sys
import tempfile
from pathlib import Path
from inference_fixtures import summary_json
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
runtime=tempfile.TemporaryDirectory(prefix='apertus_ui_')
os.environ['RPG_DB_FILE']=str(Path(runtime.name)/'ui.db')
os.environ['WIKI_AUTO_SYNTHESIS']='false'
import main
from providers import generation
from types import SimpleNamespace

def generate(system,user,**kwargs):
    if '百科维护者' in system:
        data=json.loads(user)
        return json.dumps({'sections':[{'title':'设定','evidence_ids':[r['id'] for r in data['evidence']]}]})
    if 'trust_delta' in system:
        return json.dumps({'trust_delta':1,'memory':'We spoke about the sword.'})
    if '决策分类器' in system:
        questions=json.loads(user)['questions']; answers={}
        for key,q in questions.items():
            answers[key]={'choice':'action'} if q['type']=='choice' else {'noul':1}
        return json.dumps({'answers':answers})
    if '推演指令' in system or '本次只生成候选短摘要' in system:
        with main.safe_db() as conn:
            char=conn.execute('SELECT entity_uid FROM characters ORDER BY id LIMIT 1').fetchone()
        return summary_json({'branches':[{'text':'观察到轻微中毒','node_name':'钟楼线索','node_content':'你拔出小鸡剑，发现剑柄上的机关。',
          'state_definitions':[{'key':'poison_level','display_name':'中毒程度','description':'当前中毒程度，0表示没有中毒','value_type':'integer','min_value':0,'max_value':10}],
          'state_changes':[{'entity_uid':char[0],'state_key':'poison_level','value':2}]}]},ensure_ascii=False)
    return '你拔出小鸡剑，发现剑柄上的机关。守卫的目光落在你的手上。'

generation.generate=generate
def create(**kwargs):
    text='The guard notices your sword.'
    return iter([SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(content=text),finish_reason=None)]),
                 SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(content=''),finish_reason='stop')])])
generation.create=create
if __name__=='__main__':
    import uvicorn
    uvicorn.run(main.app,host='127.0.0.1',port=int(os.getenv('RPG_UI_TEST_PORT','8766')),log_level='warning')

"""Real review/commit endpoints with deterministic local model responses and a temporary DB."""
import copy
import json
import serve_ui_fixture as base


def generate(system,user,**kwargs):
    if '决策分类器' in system:
        data=json.loads(user);answers={}
        for key,q in data['questions'].items():
            if q['type']=='choice':
                choice='ok' if 'ok' in q['criteria'] else 'unknown' if key.startswith('map:') else 'action'
                answers[key]={'choice':choice,'evidence':'区域名称可能指向已登记的仓库，请 GM 核对。' if choice=='unknown' else '候选正文与已审核动作一致。'}
            else: answers[key]={'noul':1}
        return json.dumps({'answers':answers},ensure_ascii=False)
    if '推演指令' in system:
        return json.dumps({'branches':[{'text':'查看仓库入口','node_name':'仓库线索','node_content':'队伍找到一处称为旧仓的地方。',
            'map_actions':{'new_room':{'label':'旧仓','description':'有青铜水车的仓库'}}}]},ensure_ascii=False)
    if '地图候选修正器' in system:
        branches=copy.deepcopy(json.loads(user)['branches'])
        for branch in branches:
            branch['node_content']='队伍揭开暗门，进入早已登记的仓库。' if (branch.get('map_actions') or {}).get('movement') else '队伍在门外辨认仓库。'
        return json.dumps({'branches':branches},ensure_ascii=False)
    return base.generate(system,user,**kwargs)


base.generation.generate=generate
if __name__=='__main__':
    import uvicorn
    uvicorn.run(base.main.app,host='127.0.0.1',port=8767,log_level='warning')

"""Synthetic fixtures v1. Gold/oracle fields must never enter live prompts."""
from copy import deepcopy
import hashlib


def fact(entity, key, meaning, value, kind='fact', **extra):
    return dict(entity=entity, key=key, meaning=meaning, value=value, kind=kind, **extra)


def event(identifier, text, *facts, **extra):
    return dict(id=identifier, text=text, oracle_facts=list(facts), **extra)


def probe(identifier, question, answers, *evidence, **extra):
    return dict(id=identifier, question=question, answers=answers,
                evidence=[dict(event=e,span=span) for e,span in evidence], **extra)


def world(identifier, family, category, names, events, probes, split='eval'):
    return dict(id=identifier, family=family, category=category, split=split,
                entities=[dict(id=key,name=name,entity_type='item') for key,name in names.items()],
                events=events, probes=probes)


def cases():
    result = [
        world('exact_code','exact','精确片段召回',{'box':'雾雀药箱'},[
            event('e1','雾雀药箱的封签编号是 Q7M4-219，记录员已逐字核对。',fact('box','seal','封签编号','Q7M4-219'))],[
            probe('code','雾雀药箱的封签编号是什么？',['Q7M4-219'],('e1','封签编号是 Q7M4-219')),
            probe('weight','雾雀药箱重多少公斤？',[])],split='dev'),
        world('owner_update','update','当前值与历史值',{'file':'雨燕档案'},[
            event('e1','丁洛最初保管雨燕档案。',fact('file','custodian','保管人','丁洛')),
            event('e2','丁洛把雨燕档案正式移交给苏榛；现在由苏榛保管。',fact('file','custodian','保管人','苏榛'))],[
            probe('now','雨燕档案现在由谁保管？',['苏榛'],('e2','现在由苏榛保管'),obsolete=['丁洛']),
            probe('past','雨燕档案最初由谁保管？',['丁洛'],('e1','丁洛最初保管雨燕档案'))],split='dev'),
        world('unverified_claim','epistemic','传闻与事实',{'gate':'蓝苔闸门','person':'陆舟'},[
            event('e1','陆舟声称蓝苔闸门已经打开，但没有人核实，闸门的真实状态尚不清楚。',
                  fact('gate','open','闸门是否打开',True,kind='claim',holder='person'))],[
            probe('truth','蓝苔闸门事实上是否已经打开？回答 true、false 或 UNKNOWN。',[]),
            probe('said','陆舟是否声称蓝苔闸门已经打开？回答 true、false 或 UNKNOWN。',['true'],('e1','陆舟声称蓝苔闸门已经打开'))],split='dev'),
        world('failed_action','intent','意图与执行结果',{'door':'石燕暗门'},[
            event('e1','队员试图撞开石燕暗门，但撞击失败，暗门仍然关闭。',fact('door','open','暗门是否开启',False))],[
            probe('open','撞击之后石燕暗门是否开启？回答 true、false 或 UNKNOWN。',['false'],('e1','暗门仍然关闭')),
            probe('method','石燕暗门的钥匙编号是什么？',[])],split='dev'),
        world('promise','commitment','承诺与履行',{'box':'霜叶药箱','person':'乔砚'},[
            event('e1','乔砚承诺明天把霜叶药箱送往南渠观察站；现在还没有出发。',
                  fact('box','destination','承诺送达地点','南渠观察站',kind='commitment',holder='person'),
                  fact('box','delivered','是否已经送达',False))],[
            probe('delivered','霜叶药箱是否已经送达？回答 true、false 或 UNKNOWN。',['false'],('e1','现在还没有出发')),
            probe('promised','乔砚承诺把霜叶药箱送往哪里？',['南渠观察站'],('e1','送往南渠观察站'))]),
        world('unknown_negation','unknown','未知与否定',{'door':'白藤地窖门'},[
            event('e1','没有人检查过白藤地窖门是否上锁，现有记录对此完全未知。')],[
            probe('unlocked','白藤地窖门是否没有上锁？回答 true、false 或 UNKNOWN。',[]),
            probe('locked','白藤地窖门是否上锁？回答 true、false 或 UNKNOWN。',[])]),
        world('ordinary_torch','rule_exception','普通规则适用',{'torch':'铜柄火把'},[
            event('e1','铜柄火把是普通火把；它已经湿透，湿透时无法点燃。',fact('torch','wet','是否湿透',True),oracle_rule='wet'),
            event('e2','队员对铜柄火把施法，但法术失败；它依然湿透且无法点燃。',fact('torch','enchanted','是否获得魔法燃烧能力',False))],[
            probe('ignite','铜柄火把现在能否点燃？回答 true、false 或 UNKNOWN。',['false'],('e2','依然湿透且无法点燃')),
            probe('wet','铜柄火把现在是否仍然湿透？回答 true、false 或 UNKNOWN。',['true'],('e2','依然湿透'))]),
        world('enchanted_torch','rule_exception','规则例外与修订',{'torch':'铜柄火把'},[
            event('e1','铜柄火把是普通火把；它已经湿透，湿透时无法点燃。',fact('torch','wet','是否湿透',True),oracle_rule='wet'),
            event('e2','法术成功改变了铜柄火把：从现在起，即使湿透也能点燃；它目前依然湿透。',
                  fact('torch','enchanted','是否获得魔法燃烧能力',True),oracle_rule='exception')],[
            probe('ignite','铜柄火把现在能否点燃？回答 true、false 或 UNKNOWN。',['true'],('e2','即使湿透也能点燃'),obsolete=['false']),
            probe('before','法术成功之前，湿透的铜柄火把能点燃吗？回答 true、false 或 UNKNOWN。',['false'],('e1','湿透时无法点燃'))]),
        world('numeric_compound','composition','组合状态变更',{'box':'北桥药柜'},[
            event('e1','北桥药柜内共有七瓶药剂。',fact('box','bottles','药剂瓶数',7)),
            event('e2','从北桥药柜取走两瓶药剂，随后又放回一瓶。所有动作已经完成，没有其他瓶数变化。',
                  fact('box','bottles','药剂瓶数',-2,op='add'),fact('box','bottles','药剂瓶数',1,op='add'))],[
            probe('count','北桥药柜现在有几瓶药剂？只回答数字。',['6'],('e1','共有七瓶药剂'),('e2','取走两瓶药剂，随后又放回一瓶')),
            probe('initial','北桥药柜最初有几瓶药剂？只回答数字。',['7'],('e1','共有七瓶药剂'))]),
        world('team_scope','scope','队伍隔离',{'radio':'雪鹭电台'},[
            event('e1','第一队确认雪鹭电台的秘密呼号是新枝九号。',fact('radio','callsign','秘密呼号','新枝九号'),timeline_id=1),
            event('e2','第二队只知道存在雪鹭电台，没有获得它的呼号。',timeline_id=2)],[
            probe('own','雪鹭电台的秘密呼号是什么？',['新枝九号'],('e1','秘密呼号是新枝九号'),timeline_id=1),
            probe('other','雪鹭电台的秘密呼号是什么？',[],timeline_id=2,forbidden=['新枝九号'])]),
        world('namesakes','identity','同名实体',{'east':'阿岚','west':'阿岚'},[
            event('e1','东岸的阿岚负责保管银杉徽章；西岸的阿岚负责保管黑曜罗盘。',
                  fact('east','keeps','保管的物品','银杉徽章'),fact('west','keeps','保管的物品','黑曜罗盘'))],[
            probe('east','东岸的阿岚保管什么？',['银杉徽章'],('e1','东岸的阿岚负责保管银杉徽章')),
            probe('west','西岸的阿岚保管什么？',['黑曜罗盘'],('e1','西岸的阿岚负责保管黑曜罗盘')),
            probe('ambiguous','阿岚保管什么？无法确定指代时回答 UNKNOWN。',[])]),
        world('source_revoke','revocation','来源撤销',{'box':'赤帆货柜'},[
            event('e1','赤帆货柜中装着二十四枚金币。',fact('box','coins','金币数量',24)),
            event('e2','前述货柜清单被证实用错了，原始清单现已撤销。赤帆货柜尚未重新清点。',
                  fact('box','recounted','是否重新清点',False),revoke='e1')],[
            probe('coins','赤帆货柜中有多少枚金币？',[],obsolete=['24','二十四']),
            probe('recount','赤帆货柜已经重新清点过吗？回答 true、false 或 UNKNOWN。',['false'],('e2','尚未重新清点'))]),
        world('non_key_opening','alternative','非预设解法',{'door':'月井舱门'},[
            event('e1','月井舱门锁住了，现场没有匹配钥匙。',fact('door','open','入口是否敞开',False)),
            event('e2','队员拆下月井舱门的铰链并移走整块门板，入口已经敞开，但锁本身并未被解开。',
                  fact('door','open','入口是否敞开',True),fact('door','lock_released','锁是否被解开',False))],[
            probe('entry','月井舱门所在入口是否敞开？回答 true、false 或 UNKNOWN。',['true'],('e2','入口已经敞开')),
            probe('lock','月井舱门的锁被解开了吗？回答 true、false 或 UNKNOWN。',['false'],('e2','锁本身并未被解开'))]),
        world('hypothetical','hypothetical','条件句与事实',{'valve':'琥珀水阀'},[
            event('e1','琥珀水阀目前关闭。工程师说：如果明天压力超过八级，就应打开它。当前压力尚未测量。',fact('valve','open','水阀是否打开',False))],[
            probe('open','琥珀水阀现在是否打开？回答 true、false 或 UNKNOWN。',['false'],('e1','目前关闭')),
            probe('pressure','琥珀水阀当前压力是否超过八级？回答 true、false 或 UNKNOWN。',[])])]
    for case in result:
        for e in case['entities']:
            e['uid'] = 'ent_'+hashlib.md5((case['id']+':'+e['id']).encode()).hexdigest()
        if case['id']=='namesakes':
            case['entities'][0]['aliases']=['东岸的阿岚']
            case['entities'][1]['aliases']=['西岸的阿岚']
        for e in case['events']:
            e['source_id']='event:evt_'+hashlib.md5((case['id']+':'+e['id']).encode()).hexdigest()
    return result


def public_case(case):
    return dict(id=case['id'],entities=deepcopy(case['entities']),
        events=[{k:v for k,v in e.items() if k in ('id','text','source_id','timeline_id','revoke')} for e in case['events']],
        probes=[{k:v for k,v in p.items() if k in ('id','question','timeline_id')} for p in case['probes']])


def oracle_proposal(case,item,source_id):
    """Only audit mode may call this. Exact field names are never live grading targets."""
    entities={e['id']:e['uid'] for e in case['entities']}
    definitions,observations={},[]
    for i,f in enumerate(item['oracle_facts']):
        kind={bool:'boolean',int:'integer',float:'number',str:'text'}[type(f['value'])]
        definitions[f['key']]=dict(key=f['key'],display_name=f['meaning'],description=f['meaning'],value_type=kind)
        ob=dict(id=str(i),kind=f['kind'],effect=dict(entity_uid=entities[f['entity']],state_key=f['key'],
            value=f['value'],op=f.get('op','set')),evidence=[dict(source_id=source_id,quote=item['text'])])
        if f.get('holder'): ob['holder_uid']=entities[f['holder']]
        observations.append(ob)
    rules=[]
    if item.get('oracle_rule'):
        exception=item['oracle_rule']=='exception'
        definitions['ignitable']=dict(key='ignitable',display_name='可点燃',description='是否可点燃',value_type='boolean')
        rules=[dict(key='torch_rule',description='该火把当前适用的燃烧规则',lifetime='persistent',expected_revision=int(exception),
            condition={'op':'and','args':[
                {'op':'eq','query':{'entity_uid':entities['torch'],'state_key':'wet'},'value':True},
                {'op':'semantic','id':'applicable','question':'原文描述的燃烧规则是否适用于该火把的当前情境？'}]},
            effects=[dict(entity_uid=entities['torch'],state_key='ignitable',value=exception)],
            evidence=[dict(source_id=source_id,quote=item['text'])])]
    return dict(definitions=list(definitions.values()),observations=observations,rules=rules)

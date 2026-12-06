"""Background-only materialized memory documents; original evidence is retained."""
import json
from contextlib import closing
from pathlib import Path
from database import connect_db, atomic

EN = 'track_2b' in Path(__file__).parts


def init(conn):
    conn.execute('''CREATE TABLE IF NOT EXISTS memory_archives (
        source_key TEXT PRIMARY KEY, title TEXT NOT NULL, content TEXT NOT NULL,
        visibility TEXT NOT NULL, timeline_id INTEGER, entity_uid TEXT)''')


def refresh(db_file):
    """No LLM and no frontend dependency. The knowledge queue handles later organization."""
    import knowledge as k
    with closing(connect_db(db_file)) as conn, atomic(conn):
        groups = {}
        def add(group, title, text, ref, scope='gm', team=None, entity=None):
            if not text or not text.strip():
                return
            key = 'memory_archive/'+k.digest([group,scope,team])[:32]
            item = groups.setdefault(key,dict(title=title,lines=[],scope=scope,team=team,entity=entity))
            item['lines'].append('### '+ref+'\n\n'+text)
        session = conn.execute("SELECT value FROM system_state WHERE key='session_memory'").fetchone()
        add('session','剧情记忆' if not EN else 'Story memory',session[0] if session else '', 'session_memory')
        for r in conn.execute('SELECT * FROM timelines'):
            add('timeline/'+str(r['id']),r['label']+' · '+('剧情记忆' if not EN else 'Story memory'),r['memory'],f"timeline:{r['id']}",f"team:{r['id']}",r['id'])
        for r in conn.execute('SELECT * FROM memory_l1 ORDER BY id'):
            team = r['timeline_id']
            add('timeline/'+str(team) if team is not None else 'session',('剧情记忆' if not EN else 'Story memory')+(f' · {team}' if team is not None else ''),
                f"{r['scene_name']}\n\n{r['player_action']}\n\n{r['ai_summary']}\n\n{r['entity_updates']}",f"memory_l1:{r['id']}",f'team:{team}' if team is not None else 'gm',team)
        entities = {r['uid']:dict(r) for r in conn.execute('SELECT * FROM world_entities')}
        for uid,e in entities.items():
            try:
                data = json.loads(e['state_desc'])
                legacy = data.get('memory',[]) if isinstance(data,dict) else []
            except (ValueError,TypeError):
                legacy = []
            if isinstance(legacy,list):
                for i,text in enumerate(legacy):
                    if isinstance(text,str):
                        add('npc/'+uid,e['name']+' · '+('主观记忆' if not EN else 'Personal memories'),text,f'legacy_memory:{i}',f'entity:{uid}',entity=uid)
        for r in conn.execute('SELECT * FROM entity_memories ORDER BY id'):
            e = entities.get(r['entity_uid'])
            if not e:
                continue
            add('npc/'+e['uid'],e['name']+' · '+('主观记忆' if not EN else 'Personal memories'),r['content'],
                f"entity_memory:{r['id']} / event:{r['source_event_id']}",r['visibility'],r['timeline_id'],e['uid'])
        for r in conn.execute("SELECT l.* FROM npc_chat_logs l LEFT JOIN chat_operations o USING(operation_key) WHERE l.operation_key IS NULL OR o.status='done' ORDER BY l.id"):
            e = entities.get(r['entity_uid'])
            if not e:
                continue
            speaker = r['speaker_name'] or '队伍发言'
            label = (speaker+'说（未经核实）') if r['sender']=='player' else e['name']+'对'+speaker+'说'
            add('chat/'+e['uid']+('/speaker:'+r['speaker_uid'] if r['speaker_uid'] else ''),e['name']+' · '+('私聊记录' if not EN else 'Private conversations'),label+': '+r['message'],
                f"chat:{r['id']} / {r['created_at']}",f"entity:{e['uid']}",r['timeline_id'],e['uid'])
        for key,item in groups.items():
            note = '以下是有来源的记忆与对话；主观看法和转述不代表已确认的世界事实。' if not EN else 'Sourced memories and dialogue. Beliefs and reported claims are not confirmed world facts.'
            content = '# '+item['title']+'\n\n'+note+'\n\n'+'\n\n'.join(item['lines'])
            conn.execute('INSERT INTO memory_archives VALUES(?,?,?,?,?,?) ON CONFLICT(source_key) DO UPDATE SET title=excluded.title,content=excluded.content,visibility=excluded.visibility,timeline_id=excluded.timeline_id,entity_uid=excluded.entity_uid',
                (key,item['title'],content,item['scope'],item['team'],item['entity']))
        for row in conn.execute('SELECT source_key FROM memory_archives').fetchall():
            if row[0] not in groups:
                conn.execute('DELETE FROM memory_archives WHERE source_key=?',(row[0],))
        k.sync(conn)

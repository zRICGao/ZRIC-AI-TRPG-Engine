"""Start the Chinese app with an isolated, reproducible location-interaction world."""
import argparse
import json
import os
from pathlib import Path
import sys
import uuid
from dataclasses import replace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--port', type=int, default=8021)
    parser.add_argument('--output', default=str(ROOT / 'output' / 'interactions-qa'))
    args = parser.parse_args()
    output = Path(args.output).resolve(); output.mkdir(parents=True, exist_ok=True)
    os.environ['RPG_DB_FILE'] = str(output / ('qa-' + uuid.uuid4().hex + '.db'))
    os.environ['RPG_CAMPAIGNS_DIR'] = str(output / 'campaigns')
    os.environ['WIKI_AUTO_SYNTHESIS'] = 'false'
    import main as app
    import world
    from character_profiles import write_profile
    from database import atomic
    from fastapi.testclient import TestClient
    app._startup_wire_agent()
    app.generation.configure(replace(app.generation.settings, embedding_enabled=False, rerank_enabled=False, timeout=60, decision_timeout=15))
    client = TestClient(app.app)
    def post(path, body):
        r = client.post(path, json=body)
        if r.status_code != 200: raise RuntimeError(r.text)
        return r.json()
    def token():
        with app.safe_db() as conn: return world.state_token(conn)
    pc = post('/api/game/character', {'name': '许岚', 'role': 'PC', 'inventory': '旅行笔记'})
    second = post('/api/game/character', {'name': '沈舟', 'role': 'PC'})
    npc = post('/api/game/character', {'name': '林医生', 'role': 'NPC'})
    twin = post('/api/game/character', {'name': '林医生', 'role': 'NPC'})
    unknown = post('/api/game/character', {'name': '未定位的旅人', 'role': 'NPC'})
    rooms = [post('/api/map/rooms', {'label': name, 'x': x, 'y': y, 'w': 200, 'h': 150,
                                    'description': desc, 'state': 'discovered'})['id']
             for name,x,y,desc in [('会客厅',120,120,'安静的会客厅，桌上放着旅行地图。'), ('庭院',440,120,'与会客厅相邻的庭院，通道畅通。'), ('档案室',440,380,'档案室的门锁着。')]]
    for target, locked in [(rooms[1],False),(rooms[2],True)]:
        post('/api/map/edges', {'from_id': rooms[0], 'to_id': target, 'locked': locked, 'discovered': True})
    client.post('/api/map/move', params={'room_id': rooms[0], 'expected_token': token()}).raise_for_status()
    for actor, room in [(npc,rooms[0]),(twin,rooms[1])]:
        with app.safe_db() as conn: e=world.resolve_entity(conn, uid=actor['entity_uid'])
        client.put(f"/api/world-entities/{e['id']}/room", params={'room_id': room, 'expected_token': token()}).raise_for_status()
    with app.safe_db() as conn, atomic(conn):
        write_profile(conn,npc['entity_uid'], {'background':'你是会客厅里的药草医生，随身带着蓝色笔记本。', 'core':'谨慎温和', 'style':'简洁，先确认再回答', 'goals':'私下寻找失踪的哥哥', 'past_memories':'你以为哥哥曾提起北方，但这不是核实过的线索。', 'gm_notes':'验收私密标记：红宝石密令'})
        write_profile(conn,twin['entity_uid'], {'background':'你是庭院里的兽医，喜欢照料鸟类。', 'core':'热情', 'style':'爽朗直白'})
        world.refresh_wiki(conn)
    scene = post('/api/game/node', {'name':'会客厅里的午后','summary':'午后会谈','content':'许岚和沈舟在会客厅，与药草医生林医生交谈。庭院就在相邻的通道外，另一位同名兽医在庭院。档案室仍然上锁。'})['id']
    post('/api/player/state', {'current_scene_id': scene})
    post('/api/game/export', {'save_name': '地点互动验收'})
    (output/'fixture.json').write_text(json.dumps({'db':app.DB_FILE,'port':args.port,'pc':pc,'second':second,'npc':npc,'twin':twin,'unknown':unknown,'rooms':rooms,'scene':scene,'model':app.generation.settings.model}, ensure_ascii=False, indent=2),encoding='utf-8')
    client.close()
    import uvicorn
    uvicorn.run(app.app,host='127.0.0.1',port=args.port)


if __name__ == '__main__': main()

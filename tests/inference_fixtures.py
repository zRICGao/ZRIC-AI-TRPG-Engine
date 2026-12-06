"""Generation fixtures follow the new two-summary minimum without duplicating effects."""
import copy
import json


def summary_json(payload, **kwargs):
    payload = copy.deepcopy(payload)
    if len(payload.get('branches', [])) == 1:
        payload['branches'].append({'text': '稍候观察', 'node_name': '观察', 'node_content': '队伍暂缓行动，继续观察。'})
    return json.dumps(payload, **kwargs)


def prepare_first(client, result, timeline=None):
    if result.get('status') != 'success':
        return result
    node = result['new_options'][0]['next_node_id']
    prepared = client.post('/api/ai/prepare-branch', json={
        'node_id': node, 'timeline_id': timeline, 'operation_key': f'fixture-{node}'})
    if prepared.status_code != 200:
        raise AssertionError(prepared.text)
    data = prepared.json()
    if data['status'] == 'success':
        result['new_options'][0]['npc_additions'] = data.get('npc_additions', [])
    return {**result, **data}

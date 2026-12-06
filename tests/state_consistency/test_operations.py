"""Exercise real HTTP handlers and transactions; only model IO is simulated."""
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from evaluation_support import Sandbox

SCENARIOS = {
    'commit': '合法：生成、准备、扩写、提交，准确应用 HP/SAN/物品',
    'replay': '合法：同一提交反复重放，只生成一份事件和记忆',
    'concurrent': '合法：两个并发提交只能应用一次',
    'save_restore': '合法：已扩写候选存取档后继续提交',
    'summary_replay': '合法：相同生成请求复用结果，不重复调用模型',
    'expansion_replay': '合法：相同扩写请求复用正文',
    'unprepared': '非法：未准备候选不能扩写，准备后可恢复',
    'unexpanded': '非法：未扩写不能提交，扩写后可恢复',
    'wrong_team': '非法：其他队伍不能提交，正确队伍可继续',
    'stale_token': '非法：旧版本令牌不能提交，刷新后可继续',
    'stale_world': '非法：世界变化后的候选不能提交，重新生成可继续',
    'partial_stream': '非法：中断的流不能提交，重试完整扩写可继续',
    'missing_scene': '非法：不存在的场景不能提交',
    'invalid_body': '非法：空幂等键不能提交',
    'stale_edit': '非法：第二设备的旧编辑不能覆盖新正文',
    'invalid_room': '非法：不存在的房间不能成为当前位置',
    'stale_map': '非法：旧令牌不能移动，刷新后可继续',
    'fault_rollback': '故障：事务后半段异常，已写入的属性和事件全部回滚',
    'invalid_inventory': '非法：移除不存在的物品不能部分修改 HP',
    'invalid_stat': '非法：非整数属性变化不能部分提交',
}
VARIANTS = [
    (100, 80, -3, -2, '铜钥匙'), (1, 1, -5, -4, '红色药瓶'),
    (0, 0, 7, 9, '断裂徽章'), (17, 21, 0, 0, '北门通行证'),
    (50, 60, 12, -7, '绳索'), (200, 180, -101, -90, '蓝色水晶'),
    (2, 3, -2, -3, '纸条【甲】'), (99, 87, 1, 13, '备用齿轮'),
]


class StateConsistencyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.s = Sandbox().__enter__()
        cls.addClassCleanup(cls.s.__exit__, None, None, None)
        cls.network = patch('providers.ApertusProvider.create', side_effect=AssertionError('Offline suite attempted model IO'))
        cls.network.start()
        cls.addClassCleanup(cls.network.stop)

    def setUp(self):
        self.s.reset()

    def same_after_rejection(self, invoke, status):
        before = self.s.snapshot()
        response = invoke()
        self.assertEqual(response.status_code, status, response.text)
        self.assertEqual(self.s.snapshot(), before, 'Rejected operation changed persistent state')

    def run_case(self, scenario, variant):
        s, c = self.s, self.s.conn
        hp, san, dh, ds, item = VARIANTS[variant]
        character = s.post('/api/game/character', name=f'测试角色{variant}', role='PC', inventory=item)
        response = s.client.post(f'/api/game/character/{character["id"]}',
                                 json={'name': f'测试角色{variant}', 'hp': hp, 'san': san, 'inventory': item})
        self.assertEqual(response.status_code, 200, response.text)
        parent = s.post('/api/game/node', name='测试大厅', summary='', content='队伍在大厅核对档案。')['id']
        if scenario == 'invalid_room':
            # Reach room validation before a pending candidate activates the editing lock.
            self.same_after_rejection(lambda: s.client.post('/api/map/move',
                params={'room_id': 999999, 'expected_token': s.world.state_token(c)}), 422)
        effect = dict(entity_uid=character['entity_uid'], hp_delta=dh, san_delta=ds,
                      inventory_remove=item, inventory_append='已盖章凭据')
        if scenario == 'invalid_inventory':
            effect['inventory_remove'] = '从未持有的物品'
        if scenario == 'invalid_stat':
            effect['hp_delta'] = [True, 1.5, '3', None, [], {}, 1000001, -1000001][variant]
        raw = json.dumps({'branches': [dict(text='核对档案', node_name='已核对',
            node_content='队伍完成档案核对。', stat_changes=[effect]),
            dict(text='继续等待', node_name='等待', node_content='队伍留在大厅等待。')]}, ensure_ascii=False)
        request = dict(current_node_id=parent, player_action='核对档案', action_type='mixed', operation_key='summary')
        token = s.world.state_token(c)
        with patch.object(s.agent, '_call_ai', return_value=raw):
            summary = s.post('/api/ai/dynamic-options', **request)
        self.assertEqual(s.world.state_token(c), token, 'Draft generation modified confirmed state')
        node = summary['new_options'][0]['next_node_id']
        def prepare():
            return s.post('/api/ai/prepare-branch', node_id=node, operation_key=f'prepare-{node}')
        def expand():
            with patch.object(s.agent, '_call_ai', return_value='队伍核对档案后领取了已盖章凭据。'):
                return s.post('/api/ai/expand-branch', node_id=node)
        def commit(**extra):
            return s.client.post('/api/game/commit-scene', json=dict(node_id=node, operation_key='commit', **extra))

        if scenario == 'summary_replay':
            with patch.object(s.agent, '_call_ai', side_effect=AssertionError('Unexpected generation')):
                self.assertEqual(s.post('/api/ai/dynamic-options', **request), summary)
        if scenario == 'unprepared':
            self.same_after_rejection(lambda: s.client.post('/api/ai/expand-branch', json={'node_id': node}), 409)
        prepare()
        if scenario == 'unexpanded':
            self.same_after_rejection(commit, 409)
        if scenario == 'partial_stream':
            from agent_operations import sse
            before = s.world.state_token(c)
            with patch.object(s.agent, '_stream_ai_sse', return_value=iter([
                    sse('text', content='尚未完成'), sse('error', content='测试断流')])):
                result = s.client.post('/api/ai/expand-branch/stream', json={'node_id': node})
            self.assertIn('error', result.text)
            self.assertFalse(c.execute('SELECT expanded_content FROM nodes WHERE id=?', (node,)).fetchone()[0])
            self.assertEqual(s.world.state_token(c), before)
            self.same_after_rejection(commit, 409)
        expanded = expand()
        self.assertEqual(s.world.state_token(c), token, 'Preparation/expansion modified confirmed state')
        if scenario == 'expansion_replay':
            with patch.object(s.agent, '_call_ai', side_effect=AssertionError('Unexpected regeneration')):
                self.assertEqual(s.post('/api/ai/expand-branch', node_id=node)['content'], expanded['content'])
        if scenario == 'wrong_team':
            self.same_after_rejection(lambda: commit(timeline_id=999999), 409)
        if scenario == 'stale_token':
            self.same_after_rejection(lambda: commit(expected_token='expired-world-token'), 409)
        if scenario == 'missing_scene':
            self.same_after_rejection(lambda: s.client.post('/api/game/commit-scene',
                json={'node_id': 999999, 'operation_key': 'missing'}), 404)
        if scenario == 'invalid_body':
            self.same_after_rejection(lambda: s.client.post('/api/game/commit-scene',
                json={'node_id': node, 'operation_key': ''}), 422)
        if scenario == 'fault_rollback':
            before = s.snapshot()
            with patch('engine.apply_state_changes', side_effect=RuntimeError('injected after stat writes')):
                with self.assertRaisesRegex(RuntimeError, 'injected after stat writes'):
                    commit()
            self.assertEqual(s.snapshot(), before)
        if scenario in {'invalid_inventory', 'invalid_stat'}:
            self.same_after_rejection(commit, 422)
            # Recover through a newly generated valid candidate, not a patched database.
            effect.update(hp_delta=dh, inventory_remove=item)
            request['operation_key'] = 'recovery-summary'
            with patch.object(s.agent, '_call_ai', return_value=json.dumps({'branches': [
                    dict(text='重试', node_name='重试', node_content='重新核对档案。', stat_changes=[effect]),
                    dict(text='等待', node_name='等待', node_content='继续等待。')]})):
                node = s.post('/api/ai/dynamic-options', **request)['new_options'][0]['next_node_id']
            prepare(); expand()
        if scenario == 'save_restore':
            from campaigns import export_save, load_save
            saved = export_save(s.main.DB_FILE, str(s.folder / 'campaigns'), 'state-consistency')
            load_save(s.main.DB_FILE, str(Path(s.main.__file__).parent), saved['filename'],
                      campaigns_dir=str(s.folder / 'campaigns'))
            prepare()
            with patch.object(s.agent, '_call_ai', side_effect=AssertionError('Saved prose lost')):
                self.assertEqual(s.post('/api/ai/expand-branch', node_id=node)['content'], expanded['content'])
        if scenario in {'stale_world', 'stale_edit', 'stale_map'}:
            if scenario == 'stale_world':
                s.post('/api/game/character', name='后来者', role='NPC')
            elif scenario == 'stale_edit':
                original = ['测试大厅', '', '队伍在大厅核对档案。']
                edit = dict(name='第一台设备', summary='', content='新正文', expected_fields=original)
                self.assertEqual(s.client.put(f'/api/game/node/{parent}', json=edit).status_code, 200)
                self.same_after_rejection(lambda: s.client.put(f'/api/game/node/{parent}',
                    json=dict(edit, content='旧设备覆盖')), 409)
                self.assertEqual(c.execute('SELECT content FROM nodes WHERE id=?', (parent,)).fetchone()[0], '新正文')
            else:
                room = s.post('/api/map/rooms', label='新房间')['id']
                self.same_after_rejection(lambda: s.client.post('/api/map/move',
                    params={'room_id': room, 'expected_token': token}), 409)
                response = s.client.post('/api/map/move', params={'room_id': room, 'expected_token': s.world.state_token(c)})
                self.assertEqual(response.status_code, 200, response.text)
            self.same_after_rejection(commit, 409)
            request['operation_key'] = 'refresh-summary'
            with patch.object(s.agent, '_call_ai', return_value=raw):
                node = s.post('/api/ai/dynamic-options', **request)['new_options'][0]['next_node_id']
            prepare(); expand()
        if scenario == 'concurrent':
            with ThreadPoolExecutor(max_workers=2) as pool:
                results = list(pool.map(lambda _: commit(), range(2)))
            self.assertEqual(sorted(r.json()['status'] for r in results), ['already_applied', 'success'])
        else:
            result = commit()
            self.assertEqual(result.status_code, 200, result.text)
            self.assertEqual(result.json()['status'], 'success', result.text)
        if scenario == 'replay':
            before = s.snapshot()
            for _ in range(variant + 2):
                self.assertEqual(commit().json()['status'], 'already_applied')
            self.assertEqual(s.snapshot(), before)
        row = c.execute('SELECT hp,san,inventory FROM characters WHERE id=?', (character['id'],)).fetchone()
        self.assertEqual(tuple(row), (max(0, hp+dh), max(0, san+ds), '已盖章凭据'))
        self.assertEqual(c.execute("SELECT count(*) FROM world_events WHERE kind='branch_committed'").fetchone()[0], 1)
        for table in ('memory_l1', 'chronicle_log'):
            self.assertEqual(c.execute(f'SELECT count(*) FROM {table}').fetchone()[0], 1, table)
        self.assertEqual(c.execute('SELECT is_draft FROM nodes WHERE id=?', (node,)).fetchone()[0], 0)
        self.assertIsNone(c.execute('SELECT 1 FROM pending_effects WHERE node_id=?', (node,)).fetchone())
        self.assertEqual(c.execute('PRAGMA integrity_check').fetchone()[0], 'ok')


for _scenario in SCENARIOS:
    for _variant in range(len(VARIANTS)):
        def test(self, scenario=_scenario, variant=_variant):
            self.run_case(scenario, variant)
        test.__doc__ = f'{SCENARIOS[_scenario]} / 参数组 {_variant+1}'
        setattr(StateConsistencyTests, f'test_{_scenario}_{_variant+1:02d}', test)


if __name__ == '__main__':
    unittest.main(verbosity=2)

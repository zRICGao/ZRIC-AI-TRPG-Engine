"""Quarantine malformed model effects before executable-branch validation."""
import copy

LIST_EFFECTS = ('stat_changes', 'emotion_deltas', 'npc_memories', 'new_entities', 'entity_changes', 'state_definitions', 'state_changes')


def sanitize_model_branches(parsed, spatial):
    for branch in parsed.get('branches', []) if isinstance(parsed.get('branches'), list) else []:
        if not isinstance(branch, dict):
            continue
        original = copy.deepcopy(branch)
        for key in ('deferred_effects', 'reference_warnings', 'diagnostics_resolved', 'raw_proposal'):
            branch.pop(key, None)
        branch['raw_proposal'] = original

        def defer(field, effect, reason):
            branch.setdefault('deferred_effects', []).append({'field': field, 'effect': effect, 'reason': reason, 'needs_resolution': True})
            if reason not in branch.setdefault('reference_warnings', []):
                branch['reference_warnings'].append(reason)

        actions = branch.get('map_actions')
        if spatial['mode'] == 'text':
            if actions:
                branch.setdefault('reference_warnings', []).append('文字空间模式：地图提议未执行，不影响文字叙事')
            branch['map_actions'] = None
        elif actions is not None and not isinstance(actions, dict):
            defer('map_actions', actions, '地图提议格式不完整，尚未执行')
            branch['map_actions'] = None
        for field in LIST_EFFECTS:
            value = branch.get(field)
            if value is None:
                branch[field] = []
            elif not isinstance(value, list):
                defer(field, value, f'{field} 不是效果列表，尚未执行')
                branch[field] = []
            else:
                branch[field] = []
                for item in value:
                    if isinstance(item, dict):
                        branch[field].append(item)
                    else:
                        defer(field, item, f'{field} 中有不完整的效果，尚未执行')
        for field in ('npc', 'san_delta'):
            value = branch.get(field)
            if value is not None and not isinstance(value, dict):
                defer(field, value, f'{field} 格式不完整，尚未执行')
                branch[field] = None
        declarations = [('npc', branch['npc'])] if branch.get('npc') and not branch['npc'].get('entity_uid') else []
        declarations += [('new_entities', e) for e in branch['new_entities']]
        declarations += [('entity_changes', e) for e in branch['entity_changes'] if e.get('new') is True and not e.get('entity_uid')]
        counts = {}
        for field, item in declarations:
            ref = item.get('ref', 'new_npc' if field == 'npc' else '')
            if isinstance(ref, str) and ref:
                counts[ref] = counts.get(ref, 0) + 1
        invalid_refs = set()
        for field, item in declarations:
            ref = item.get('ref', 'new_npc' if field == 'npc' else '')
            name = item.get('name')
            reason = None
            if not isinstance(name, str) or not name.strip():
                reason = '人物或实体缺少名称，未登记；可绑定已有身份或取消此项变化'
            elif ref and (not isinstance(ref, str) or counts.get(ref, 0) > 1):
                reason = '临时身份引用重复或无效，相关变化未执行'
            elif not isinstance(item.get('aliases', []), list) or any(not isinstance(a, str) for a in item.get('aliases', [])):
                reason = '实体别名格式不完整，相关变化未执行'
            if reason:
                defer(field, item, reason)
                if isinstance(ref, str) and ref:
                    invalid_refs.add(ref)
                if field == 'npc':
                    branch[field] = None
                else:
                    branch[field] = [e for e in branch[field] if e is not item]
        for field in ('stat_changes', 'emotion_deltas', 'npc_memories', 'entity_changes', 'state_changes', 'san_delta'):
            items = [branch[field]] if field == 'san_delta' and branch.get(field) else branch.get(field, []) or []
            kept = []
            for item in items:
                refs = (item.get('entity_uid'), item.get('target_uid'))
                if any(isinstance(ref, str) and ref in invalid_refs for ref in refs):
                    defer(field, item, '此变化依赖尚未确定的人物，未执行')
                else:
                    kept.append(item)
            branch[field] = (kept[0] if kept else None) if field == 'san_delta' else kept

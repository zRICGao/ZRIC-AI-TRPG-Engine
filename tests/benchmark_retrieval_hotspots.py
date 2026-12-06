"""Read-only microbenchmarks; verify equivalent lexical scoring before timing it."""
import argparse
from contextlib import closing
import hashlib
import json
from pathlib import Path
import sqlite3
import statistics
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from knowledge import page_allowed, entity_page, terms
from world import state_token, encode


def repeated(fn, runs):
    times = []
    for _ in range(runs):
        start = time.perf_counter()
        fn()
        times.append((time.perf_counter() - start) * 1000)
    return {'n': runs, 'median_ms': statistics.median(times), 'min_ms': min(times), 'max_ms': max(times)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--db', type=Path, default=ROOT / 'rpg_game.db')
    parser.add_argument('--runs', type=int, default=9)
    parser.add_argument('--output', type=Path, default=ROOT / 'Tech_report/inference_benchmark/hotspots.json')
    args = parser.parse_args()
    if not 1 <= args.runs <= 100:
        parser.error('--runs must be 1..100')
    with closing(sqlite3.connect(args.db.resolve().as_uri() + '?mode=ro', uri=True)) as conn:
        conn.row_factory = sqlite3.Row
        conn.execute('BEGIN')
        node_id = int(conn.execute("SELECT value FROM system_state WHERE key='player_current_scene_id'").fetchone()[0])
        node = conn.execute('SELECT * FROM nodes WHERE id=?', (node_id,)).fetchone()
        action = '仔细观察周围环境，与在场同伴商量下一步行动。'
        query = ' '.join((node['name'], node['expanded_content'] or node['content'] or '', action))
        query_terms = terms(query)
        inputs = []
        for row in conn.execute('SELECT page_key FROM wiki_pages'):
            page = page_allowed(conn, row[0], 'gm', None, True)
            if not page or page['kind'] not in {'lore', 'history', 'entities', 'map'}:
                continue
            if page['entity_uid'] and entity_page(conn, page['entity_uid'], 'gm', None, True)['page_key'] != row[0]:
                continue
            for block in conn.execute('SELECT b.* FROM evidence_blocks b JOIN wiki_page_evidence d USING(evidence_uid) WHERE d.page_key=?', (row[0],)):
                inputs.append((page['title'], block['content']))

        def baseline():
            return [sum(t in (title + ' ' + content).lower() for t in query_terms) / max(1, len(query_terms))
                    for title, content in inputs]

        def hoisted():
            result = []
            for title, content in inputs:
                text = (title + ' ' + content).lower()
                result.append(sum(t in text for t in query_terms) / max(1, len(query_terms)))
            return result

        old, new = baseline(), hoisted()
        assert old == new, 'Candidate scoring changed'
        # Alternate order to reduce order/temperature effects.
        before, after = [], []
        for i in range(args.runs):
            for fn, target in ((baseline, before), (hoisted, after)) if i % 2 == 0 else ((hoisted, after), (baseline, before)):
                start = time.perf_counter()
                fn()
                target.append((time.perf_counter()-start)*1000)
        tables = ('characters', 'world_entities', 'timelines', 'map_rooms', 'map_edges', 'game_flags',
                  'entity_states', 'state_definitions', 'entity_relations', 'entity_memories', 'lorebook',
                  'rag_documents', 'rag_chunks', 'wiki_sources', 'triggers', 'scene_locations')
        payload_bytes = {table: len(encode([dict(r) for r in conn.execute('SELECT * FROM "' + table + '"')]).encode()) for table in tables}
        token = state_token(conn)
        result = {'node_id': node_id, 'query_chars': len(query), 'unique_query_terms': len(query_terms),
                  'evidence_page_pairs': len(inputs), 'total_evidence_chars_with_duplicates': sum(len(t)+len(c)+1 for t,c in inputs),
                  'lexical_scoring': {'runs': args.runs, 'equivalent_all_scores': old == new,
                      'score_sha256': hashlib.sha256(json.dumps(old).encode()).hexdigest(),
                      'baseline_median_ms': statistics.median(before), 'hoisted_median_ms': statistics.median(after),
                      'saved_median_ms': statistics.median(before)-statistics.median(after),
                      'speedup': statistics.median(before)/statistics.median(after)},
                  'state_token': {**repeated(lambda: state_token(conn), args.runs), 'stable': token == state_token(conn),
                                  'authoritative_table_json_bytes': payload_bytes},
                  'scope': 'Read-only current-save microbenchmarks. Lowercase-hoisting is benchmark-only; no production code modified. Hash timing excludes connection setup.'}
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8')
        print(json.dumps(result, ensure_ascii=True))


if __name__ == '__main__':
    main()

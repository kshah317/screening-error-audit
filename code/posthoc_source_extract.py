# post-hoc: pull dataset / referent / topic metadata for sampled pairs from the raw file
import gzip, json, sys
recs = {}
for l in open('sample/sample_records.jsonl'):
    r = json.loads(l); recs[r['line']] = r['pair_id']
out = open('results/v1_posthoc_source/source_meta.jsonl', 'w')
need = set(recs)
with gzip.open('data/pairs-20251209.json.gz', 'rt') as f:
    for i, l in enumerate(f):
        if i in need:
            d = json.loads(l)
            row = {'line': i, 'pair_id': recs[i]}
            for side in ('left', 'right'):
                e = d[side]
                row[side] = {'id': e['id'], 'datasets': e.get('datasets', []),
                             'referents': e.get('referents', []),
                             'topics': e['properties'].get('topics', []),
                             'n_props': len(e['properties'])}
            out.write(json.dumps(row) + '\n')
            need.discard(i)
            if not need: break
print('missing', len(need))

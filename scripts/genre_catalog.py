"""One row per document: title, series, length, both OpenAI genre labels (already received) and first-scoring values."""
import json, re
from pathlib import Path

KEYS = ['romance', 'family_conflict', 'war_heroics', 'supernatural', 'crime_centrality', 'enigma_driven', 'official_justice', 'disguise', 'coincidence']


def load():
    notes = {}
    for line in open('data/openai/results.jsonl', encoding='utf-8'):
        r = json.loads(line)
        if r['id'].startswith('annotate/') and r['status'] == 'completed' and r['model'] in ('gpt-6.3-astra', 'gpt-6.2-sol'):
            notes.setdefault(r['id'].split('/')[1], {})[r['model'][8:]] = json.loads(r['output'])
    out = []
    for line in open('data/processed/documents.jsonl', encoding='utf-8'):
        d = json.loads(line); m = d['metadata']; s = m.get('주제명', '')
        out.append(dict(id=d['record_id'], title=m['표제'], year=m.get('발행년', ''), author=m.get('저작자', ''), publisher=m.get('발행처', ''),
                        series='고대' if '고대소설' in s else '신' if '신소설' in s else '추리' if '추리' in s else '기타', subject=s,
                        text=d['text'], notes=notes.get(d['record_id'], {})))
    return sorted(out, key=lambda r: re.sub(r'\([^)]*\)', '', r['title']))


if __name__ == '__main__':
    for r in load():
        a, b = r['notes'].get('sol', {}), r['notes'].get('astra', {})
        print('|'.join(str(x) for x in (r['title'], r['id'][-5:], r['year'], r['series'], len(r['text']) // 1000, a.get('primary_genre'), b.get('primary_genre'),
                                         ''.join(str(a[k]['score']) for k in KEYS) if a else '-', r['author'][:8], a.get('summary', '')[:50].replace('\n', ' '))))

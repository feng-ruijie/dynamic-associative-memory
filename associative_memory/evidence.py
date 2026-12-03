"""Rank source-bearing notes by dense and lexical matches, then recover local dialogue."""
from collections import Counter, defaultdict
from dataclasses import replace
from datetime import datetime, timedelta
from math import log1p
import re

from .embedding import representation


def compact_config(old):
    return replace(old, evidence_layout='compact', direct_k=48, seed_k=10,
                   max_selected_nodes=40, beta_semantic=0.12)


def _terms(text):
    return re.findall(r"[a-z0-9]+|[\u3400-\u9fff]", text.casefold())


def _bm25(query, documents):
    counts = {mid: Counter(_terms(text)) for mid, text in documents.items()}
    lengths = {mid: sum(terms.values()) for mid, terms in counts.items()}
    size = len(counts)
    avg = sum(lengths.values()) / max(size, 1) or 1
    scores = dict.fromkeys(counts, 0.0)
    for term in sorted(set(_terms(query))):
        df = sum(term in bag for bag in counts.values())
        idf = log1p((size - df + 0.5) / (df + 0.5))
        for mid, bag in counts.items():
            freq = bag[term]
            scores[mid] += idf * freq * 2.2 / (freq + 1.2 * (0.25 + 0.75 * lengths[mid] / avg))
    return scores


def clean_source(raw):
    text = raw['content']
    prefix = 'Speaker ' + raw.get('speaker_id', '') + 'says : '
    return text.removeprefix(prefix)


def calendar_hint(text, stamp):
    """Resolve explicit deictic expressions using only the timestamp of this turn."""
    date = None
    for fmt in ('%I:%M %p on %d %B, %Y', '%Y-%m-%d'):
        try:
            date = datetime.strptime(stamp or '', fmt).date()
            break
        except ValueError:
            pass
    if date is None:
        return ''
    hints = []
    offsets = {'yesterday': -1, 'tomorrow': 1, 'today': 0,
               'the day before yesterday': -2, 'the day after tomorrow': 2}
    for match in re.finditer(r'\b(the day before yesterday|the day after tomorrow|yesterday|tomorrow|today)\b', text.lower()):
        term = match.group()
        hints.append(f'{term} = {(date + timedelta(days=offsets[term])):%d %B %Y}')
    return ' / '.join(dict.fromkeys(hints))


def source_context(selected, sources):
    ids = {sid for note in selected for sid in note['source_ids']}
    ordered = sorted(ids, key=lambda sid: (sources[sid].get('source_order', 0), sid))
    lines = []
    for sid in ordered:
        raw = sources[sid]
        text = clean_source(raw)
        stamp = raw.get('recorded_at') or ''
        hint = calendar_hint(text, stamp)
        lines.append(f"[{sid}] {stamp} | {raw.get('speaker_id', '')}: {text}" + (f' (calendar: {hint})' if hint else ''))
    return '\n'.join(lines), ordered


def hybrid_scores(query, notes, sources, encoder, note_cosines):
    keys = sorted(notes)
    texts = [' '.join(sources[s]['content'] for s in notes[k]['source_ids']) for k in keys]
    raw_sim = dict(zip(keys, encoder.encode_many(texts) @ encoder.encode(query))) if texts else {}
    lexical = _bm25(query, {k: representation(notes[k]) for k in keys})
    merged = dict.fromkeys(keys, 0.)
    for weight, values in [(0.50, note_cosines), (0.25, raw_sim), (0.25, lexical)]:
        for rank, k in enumerate(sorted(keys, key=lambda k: (-values[k], k)), 1):
            if values[k] > 0:
                merged[k] += weight * 15 / (14 + rank)
    return merged


def include_adjacent(ranked, notes, sources, seeds):
    """Neighboring turns resolve replies and pronouns. Never cross a session boundary."""
    by_source = defaultdict(list)
    for mid in sorted(notes):
        for sid in notes[mid]['source_ids']:
            by_source[sid].append(mid)
    sessions = defaultdict(list)
    for sid in sorted(sources, key=lambda sid: (sources[sid].get('source_order', 0), sid)):
        sessions[sources[sid]['session_id']].append(sid)
    position = {sid: (group, i) for group in sessions.values() for i, sid in enumerate(group)}
    by_id = {r['memory_id']: r for r in ranked}
    for seed in seeds:
        strength = by_id[seed]['semantic_score']
        for sid in notes[seed]['source_ids']:
            group, i = position[sid]
            for j in (i-1, i+1):
                if not 0 <= j < len(group):
                    continue
                for mid in by_source[group[j]]:
                    if mid == seed:
                        continue
                    row = by_id.setdefault(mid, dict(memory_id=mid, score=0., semantic_score=0.,
                        association_score=0., usage_score=0., direct=False, paths=[]))
                    score = 0.56 * strength
                    row['score'] = max(row['score'], score)
                    row['paths'].append(dict(kind='adjacent_turn', seed_id=seed, contribution=score))
    return sorted(by_id.values(), key=lambda row: (-row['score'], row['memory_id']))

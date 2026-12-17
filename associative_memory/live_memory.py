"""Append user facts, retain exact revisions, and recall evidence at a turn boundary."""
import argparse
import re
import sqlite3
from hashlib import sha256
from itertools import islice
from pathlib import Path

from .embedding import LexicalEncoder
from .local_model import LocalModelError
from .revision_write import active_candidates, compare_with_local_model, shortlist, validate_match
from .store import _text

VERSION_VIEWS = ('versions', 'timeline', 'indexed_versions', 'linked_history')
RECALL_VIEWS = ('current', 'history', *VERSION_VIEWS)
FACT_VIEWS = ('atom','linked_atom','fusion')


CORRECTION = re.compile(r'\b(?:correction|correcting|reschedul\w*|supersed\w*|revis\w*|change\b.{0,60}\bto)\b|更正|纠正|改到|改为|换成', re.I)
TENTATIVE = re.compile(r'\b(?:what if|hypothetical|maybe|suggestion|could we|should we)\b|如果|假如|要不要|也许|建议一下', re.I)
PREVIOUS = re.compile(r'\b(?:last plan|previous plan|previous message|last thing)\b|上一条|刚才说的|上个计划', re.I)
HYPOTHETICAL_START = re.compile(r'^\s*(?:what if\b|suppose\b|hypothetically\b|假如|如果|要不要)', re.I)
HISTORICAL_REQUEST = re.compile(
    r'\b(?:previous|original|prior)\s+(?:\w+\s+){0,3}(?:goal|plan|name|value|choice|version|record|schedule|date|time|limit|status|count|amount|location|address|owner)\b'
    r'|\b(?:before (?:i|we|you|they|he|she)\s+\w+|used to|prior to)\b'
    r'|更正前|更新前|改之前|最初|起初|原始|原来的|原来.{0,20}(?:谁|哪|什么|多少|几|何时)|之前.{0,20}(?:谁|哪|什么|多少|几|何时)',
    re.I)


ORIGINAL_REQUEST = re.compile(r'\b(?:original|initial|at first)\b|最初|起初|原始', re.I)
CLAUSE_BOUNDARY = re.compile(r'[.!?;,。！？；，\n]+|\b(?:and|but)\b', re.I)
REVISION_STOP = frozenset((
    'a an the what which when where who how was were is are did do does have had has i my me it its '
    'you your their they he she before after earlier previous original initially initial prior updated update '
    'changed change detail information same current now this that to in on of for with about instead '
    'use used tell say record from can could'
).split())


def requested_view(question):
    """Recognize explicit requests for the earlier version of a fact."""
    return 'history' if HISTORICAL_REQUEST.search(question) else 'current'


def can_compare_update(message):
    return (not TENTATIVE.search(message) and not HYPOTHETICAL_START.match(message)
            and not message.rstrip().endswith(('?', '？')))


def quote_start(content, quote):
    start = content.find(quote)
    if start == -1 or content.find(quote, start+1) != -1:
        raise ValueError('The old quote must occur exactly once in the correction target')
    return start


def revision_terms(text):
    return [t for t in re.findall(r'[a-z0-9_]+|[\u3400-\u9fff]+', text.casefold()) if t not in REVISION_STOP]


def select_update_boundary(timeline, question):
    """Find a clearly matching revision scope, or leave the history uncut."""
    turns, roots, scopes = {}, {}, {}
    for row in timeline:
        if 'review' in row:
            continue
        identity, parent = row['turn_id'], row['replaces']
        turns[identity] = row
        roots[identity] = roots[parent] if parent else identity
        if parent is None:
            continue
        prior = turns[parent]
        if 'old_text' in row:
            text, quote = prior['content'], row['old_text']
            start = quote_start(text, quote)
            end = start + len(quote)
            boundaries = list(CLAUSE_BOUNDARY.finditer(text))
            left = max((b.end() for b in boundaries if b.end() <= start), default=0)
            right = min((b.start() for b in boundaries if b.start() >= end), default=len(text))
            clue = text[left:start] + ' ' + text[end:right]
            identity_key = tuple(revision_terms(clue))
            evidence = ' '.join((clue, quote, row['replacement_text'], row['topic']))
        else:
            identity_key = None
            evidence = ' '.join((prior['topic'], prior['content'], row['content']))
        scope = scopes.setdefault((roots[identity], identity_key), dict(evidence=set(), revisions=[]))
        scope['evidence'].update(revision_terms(evidence))
        scope['revisions'].append(row)

    if not scopes:
        return None
    docs = [' '.join(sorted(s['evidence'])) for s in scopes.values()]
    encoder = LexicalEncoder(docs)
    scores = encoder.encode_many(docs) @ encoder.encode(' '.join(revision_terms(question)))
    ranked = sorted(zip(scopes.values(), scores), key=lambda pair:-pair[1])
    best, score = ranked[0]
    alternative = ranked[1][1] if len(ranked)>1 else 0.0
    if score < 0.24 or score - alternative < 0.08:
        return None
    return best['revisions'][0 if ORIGINAL_REQUEST.search(question) else -1]


def subtract_span(spans, start, end):
    remaining = []
    for left, right in spans:
        if left < start:
            remaining.append((left, min(right, start)))
        if right > end:
            remaining.append((max(left, end), right))
    return remaining


def merge_spans(spans):
    merged = []
    for left, right in sorted(spans):
        if merged and left <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(right, merged[-1][1]))
        else:
            merged.append((left, right))
    return merged


def review_spans(events):
    """Replay flag events and carry unresolved spans through fragment edits."""
    pending = {}
    facts = {}
    for row in events:
        if 'review' in row:
            mark = row['review']
            target, start, end = mark['target'], mark['start'], mark['end']
            spans = pending.get(target, [])
            pending[target] = (merge_spans([*spans, (start, end)]) if mark['state'] == 'uncertain'
                               else subtract_span(spans, start, end))
            continue
        identity = row['turn_id']
        facts[identity] = row
        parent = row['replaces']
        if 'old_text' in row and pending.get(parent):
            start = quote_start(facts[parent]['content'], row['old_text'])
            end = start + len(row['old_text'])
            shift = len(row['replacement_text']) - len(row['old_text'])
            spans = subtract_span(pending[parent], start, end)
            pending[identity] = [(a+shift, b+shift) if a >= end else (a,b) for a,b in spans]
    return pending


class LiveMemory:
    def __init__(self, path):
        if str(path) != ':memory:':
            Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(path, timeout=30)
        self.conn.row_factory = sqlite3.Row
        self.conn.execute('PRAGMA foreign_keys = ON')
        self.conn.executescript('''
            CREATE TABLE IF NOT EXISTS live_turns (
                seq INTEGER PRIMARY KEY AUTOINCREMENT,
                namespace TEXT NOT NULL,
                turn_id TEXT NOT NULL,
                topic TEXT NOT NULL,
                content TEXT NOT NULL,
                replaces TEXT,
                UNIQUE (namespace, turn_id),
                UNIQUE (namespace, replaces),
                FOREIGN KEY (namespace, replaces) REFERENCES live_turns(namespace, turn_id)
            );
            CREATE INDEX IF NOT EXISTS live_namespace_seq ON live_turns(namespace, seq);
            CREATE TABLE IF NOT EXISTS live_fragment_edits (
                seq INTEGER PRIMARY KEY REFERENCES live_turns(seq),
                old_text TEXT NOT NULL,
                replacement_text TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS live_received_messages (
                seq INTEGER PRIMARY KEY REFERENCES live_turns(seq),
                message TEXT NOT NULL,
                input_topic TEXT NOT NULL,
                status TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS live_candidate_links (
                seq INTEGER PRIMARY KEY REFERENCES live_turns(seq),
                target_seq INTEGER NOT NULL REFERENCES live_turns(seq),
                old_text TEXT NOT NULL,
                new_text TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS live_search_keys (
                seq INTEGER PRIMARY KEY REFERENCES live_turns(seq),
                content TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS live_fact_writes (
                seq INTEGER PRIMARY KEY REFERENCES live_turns(seq),
                status TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS live_atomic_facts (
                seq INTEGER NOT NULL REFERENCES live_fact_writes(seq),
                key TEXT NOT NULL,
                attribute TEXT NOT NULL,
                value TEXT NOT NULL,
                quote TEXT NOT NULL,
                PRIMARY KEY (seq, key)
            );
            CREATE TABLE IF NOT EXISTS live_reviews (
                seq INTEGER PRIMARY KEY REFERENCES live_turns(seq),
                namespace TEXT NOT NULL,
                target_turn TEXT NOT NULL,
                start_pos INTEGER NOT NULL CHECK(start_pos >= 0),
                end_pos INTEGER NOT NULL CHECK(end_pos > start_pos),
                state TEXT NOT NULL CHECK(state IN ('uncertain','confirmed')),
                FOREIGN KEY (namespace, target_turn) REFERENCES live_turns(namespace, turn_id)
            );
        ''')

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.conn.close()

    def append(self, namespace, turn_id, content, *, topic='', replaces=None, old_text=None, search_key=''):
        """Commit a turn or replace one exact fragment of an active turn."""
        for field, value in (('namespace', namespace), ('turn_id', turn_id), ('content', content)):
            _text(value, field)
        _text(topic, 'topic', nonempty=False)
        _text(search_key, 'search_key', nonempty=False)
        if old_text is not None:
            _text(old_text, 'old_text')
            if replaces is None:
                raise ValueError('A fragment edit needs a correction target')
        if replaces is not None:
            _text(replaces, 'replaces')
            if replaces == turn_id:
                raise ValueError('A turn cannot replace itself')
        self.conn.execute('BEGIN IMMEDIATE')
        with self.conn:
            return self._append_turn(namespace, turn_id, content, topic, replaces, old_text, search_key)

    def _fact_receipt(self, namespace, turn_id, message, topic):
        row = self.conn.execute(
            'SELECT t.seq,t.content,t.topic,w.status,'
            '(SELECT count(*) FROM live_atomic_facts f WHERE f.seq=t.seq) AS fact_count '
            'FROM live_turns t LEFT JOIN live_fact_writes w ON w.seq=t.seq '
            'WHERE t.namespace=? AND t.turn_id=?', (namespace,turn_id),
        ).fetchone()
        if row is None:
            return None
        if (row['content'],row['topic'])!=(message,topic):
            raise ValueError('Turn ID already has different contents')
        if row['status'] is None:
            raise ValueError('This turn was previously stored without atomic facts')
        return dict(turn_id=turn_id,sequence=row['seq'],status=row['status'],fact_count=row['fact_count'])

    def capture_facts(self, namespace, turn_id, message, *, topic='', extract=None):
        """Save a turn and its grounded facts together at a single visible sequence."""
        from .fact_extraction import EXTRACT_PROMPT, parse_facts

        for field,value in (('namespace',namespace),('turn_id',turn_id),('message',message)):
            _text(value,field)
        _text(topic,'topic',nonempty=False)
        prior = self._fact_receipt(namespace,turn_id,message,topic)
        if prior is not None:
            return prior
        try:
            if extract is None:
                from .model_cache import ModelCache

                schema = {'type':'object','required':['facts'],'additionalProperties':False,
                          'properties':{'facts':{'type':'array',
                                                 'items':{'type':'array','items':{'type':'string'},
                                                          'minItems':2,'maxItems':2}}}}
                messages = [dict(role='system',content=EXTRACT_PROMPT),dict(role='user',content=message)]
                reply = ModelCache().chat(messages,schema,'live_atomic_capture',160)['message']['content']
            else:
                reply = extract(message)
            status,facts = parse_facts(reply,message)
        except (LocalModelError,ValueError):
            status,facts = 'extractor_unavailable',[]
        self.conn.execute('BEGIN IMMEDIATE')
        with self.conn:
            prior = self._fact_receipt(namespace,turn_id,message,topic)
            if prior is not None:
                return prior
            seq = self._append_turn(namespace,turn_id,message,topic,None,None)
            self.conn.execute('INSERT INTO live_fact_writes(seq,status) VALUES (?,?)',(seq,status))
            self.conn.executemany('INSERT INTO live_atomic_facts(seq,key,attribute,value,quote) VALUES (?,?,?,?,?)',
                                  [(seq,f['key'],f['attribute'],f['value'],f['quote']) for f in facts])
            return dict(turn_id=turn_id,sequence=seq,status=status,fact_count=len(facts))

    def recall_facts(self, namespace, question, *, as_of=None, before_update=None, linked=False, view=None, encoder=None,
                     budget_bytes=6000, candidate_limit=128):
        """Read archived turns and atomic facts visible at a turn boundary."""
        from .fact_retrieval import FactIndex

        _text(question,'question')
        if type(budget_bytes) is not int or budget_bytes<1:
            raise ValueError('budget_bytes must be a positive integer')
        timeline = self.turns(namespace,as_of=self._resolve_cutoff(namespace,as_of,before_update))
        boundary = timeline[-1]['seq'] if timeline else 0
        pending = review_spans(timeline)
        turns = [dict(row,uncertain_spans=pending[row['turn_id']]) if row['turn_id'] in pending else row
                 for row in timeline if 'review' not in row]
        extracted = {}
        for row in self.conn.execute(
            'SELECT t.turn_id,f.key,f.attribute,f.value,f.quote FROM live_atomic_facts f '
            'JOIN live_turns t ON t.seq=f.seq WHERE t.namespace=? AND t.seq<=? ORDER BY f.seq,f.key',
            (namespace,boundary),
        ):
            if row['turn_id'] not in pending:
                extracted.setdefault(row['turn_id'],[]).append({k:row[k] for k in ('key','attribute','value','quote')})
        if encoder is None:
            documents = [row['topic']+'\n'+row['content'] for row in turns]
            field_text = [value for facts in extracted.values() for f in facts for value in (f['attribute'],f['quote'])]
            encoder = LexicalEncoder(documents+field_text)
        index = FactIndex(turns,extracted,encoder)
        if view is None:
            view = 'linked_atom' if linked else 'atom'
        result = index.recall(question,boundary=boundary,policy=view,
                              candidate_limit=candidate_limit,context_fits=lambda c:len(c.encode('utf-8'))<=budget_bytes)
        sources = result['sources']
        result = dict(context=result['context'],source_ids=sources,as_of=boundary,
                      context_hash=sha256(result['context'].encode('utf-8')).hexdigest(),
                      records=[index.by_id[source] for source in sources])
        if before_update is not None:
            result['before_update'] = before_update
        return result

    def _append_turn(self, namespace, turn_id, content, topic, replaces, old_text, search_key=''):
        replacement_text = content if old_text is not None else None
        if replaces is not None:
            target = self.conn.execute('SELECT t.topic, t.content FROM live_turns t '
                                       'LEFT JOIN live_reviews r ON t.seq=r.seq '
                                       'WHERE t.namespace=? AND t.turn_id=? AND r.seq IS NULL',
                                       (namespace, replaces)).fetchone()
            if target is None:
                raise ValueError('Correction target is absent from this conversation')
            topic = topic or target['topic']
            if old_text is not None:
                original = target['content']
                start = quote_start(original, old_text)
                content = original[:start] + content + original[start + len(old_text):]
        existing = self.conn.execute('SELECT t.seq, t.content, t.topic, t.replaces, e.old_text, e.replacement_text, r.state, '
                                     's.content AS search_key '
                                     'FROM live_turns t LEFT JOIN live_fragment_edits e ON t.seq=e.seq '
                                     'LEFT JOIN live_reviews r ON t.seq=r.seq '
                                     'LEFT JOIN live_search_keys s ON t.seq=s.seq '
                                     'WHERE t.namespace=? AND t.turn_id=?', (namespace, turn_id)).fetchone()
        if existing is not None:
            saved = tuple(existing[field] for field in ('content', 'topic', 'replaces', 'old_text', 'replacement_text'))
            if (existing['state'] is not None or saved != (content, topic, replaces, old_text, replacement_text)
                    or (existing['search_key'] or '') != search_key):
                raise ValueError('Turn ID already has different contents')
            return existing['seq']
        if replaces is not None and self.conn.execute(
                'SELECT 1 FROM live_turns WHERE namespace=? AND replaces=?', (namespace, replaces)).fetchone():
            raise ValueError('Correction target already has a newer version')
        cursor = self.conn.execute('INSERT INTO live_turns(namespace,turn_id,topic,content,replaces) '
                                   'VALUES (?,?,?,?,?)', (namespace, turn_id, topic, content, replaces))
        if old_text is not None:
            self.conn.execute('INSERT INTO live_fragment_edits(seq,old_text,replacement_text) VALUES (?,?,?)',
                              (cursor.lastrowid, old_text, replacement_text))
        if search_key:
            self.conn.execute('INSERT INTO live_search_keys(seq,content) VALUES (?,?)', (cursor.lastrowid, search_key))
        return cursor.lastrowid

    def _receipt(self, namespace, turn_id, message, topic):
        row = self.conn.execute('SELECT t.seq, t.replaces, m.message, m.input_topic, m.status, '
                                'older.turn_id AS candidate_target, p.old_text AS candidate_old, p.new_text AS candidate_new '
                                'FROM live_turns t LEFT JOIN live_received_messages m ON m.seq=t.seq '
                                'LEFT JOIN live_candidate_links p ON p.seq=t.seq '
                                'LEFT JOIN live_turns older ON older.seq=p.target_seq '
                                'WHERE t.namespace=? AND t.turn_id=?', (namespace, turn_id)).fetchone()
        if row is None:
            return None
        if (row['message'], row['input_topic']) != (message, topic):
            raise ValueError('Turn ID already has different contents')
        result = dict(sequence=row['seq'], turn_id=turn_id, replaces=row['replaces'], status=row['status'])
        if row['candidate_target'] is not None:
            result['possible_change'] = dict(target=row['candidate_target'], old=row['candidate_old'], new=row['candidate_new'])
        return result

    def receive(self, namespace, turn_id, message, *, encoder=None, judge=None, topic='', candidate_ids=None):
        """Save a natural message and record a possible link without changing previous facts."""
        for field, value in (('namespace', namespace), ('turn_id', turn_id), ('message', message)):
            _text(value, field)
        _text(topic, 'topic', nonempty=False)
        if candidate_ids is None and (encoder is None) != (judge is None):
            raise ValueError('Provide both the encoder and the comparison model')
        previous = self._receipt(namespace, turn_id, message, topic)
        if previous is not None:
            return previous
        timeline = self.turns(namespace)
        candidates = None
        if candidate_ids is not None:
            if isinstance(candidate_ids, str):
                raise ValueError('Provide a sequence of candidate IDs')
            ids = tuple(candidate_ids)
            for identity in ids:
                _text('candidate ID', identity)
            active = {row['turn_id']: row for row in active_candidates(timeline)}
            if len(set(ids)) != len(ids) or any(identity not in active for identity in ids):
                raise ValueError('Candidates must be distinct active turns from this conversation')
            candidates = [active[identity] for identity in ids]
        match, status = None, 'appended'
        if timeline and candidates != [] and can_compare_update(message):
            try:
                if judge is None:
                    from .model_cache import ModelCache, SemanticEncoder

                    cache = ModelCache(context_length=8192)
                    if candidates is None:
                        encoder = SemanticEncoder(cache)
                    judge = lambda candidates, message: compare_with_local_model(cache, candidates, message)
                if candidates is None:
                    candidates = shortlist(timeline, (topic + '\n' + message).strip(), encoder)
                if candidates:
                    status, match = validate_match(judge(candidates, message), candidates, message)
            except (LocalModelError, ValueError):
                status, match = 'matcher_unavailable', None
        self.conn.execute('BEGIN IMMEDIATE')
        with self.conn:
            previous = self._receipt(namespace, turn_id, message, topic)
            if previous is not None:
                return previous
            current = self.conn.execute('SELECT max(seq) FROM live_turns WHERE namespace=?', (namespace,)).fetchone()[0]
            if match is not None and current != timeline[-1]['seq']:
                status, match = 'stale_candidates', None
            sequence = self._append_turn(namespace, turn_id, message, topic, None, None)
            self.conn.execute('INSERT INTO live_received_messages(seq,message,input_topic,status) VALUES (?,?,?,?)',
                              (sequence, message, topic, status))
            if match is not None:
                self.conn.execute('INSERT INTO live_candidate_links(seq,target_seq,old_text,new_text) '
                                  'SELECT ?,t.seq,?,? FROM live_turns t WHERE t.namespace=? AND t.turn_id=?',
                                  (sequence, match['old'], match['new'], namespace, match['target']))
            return self._receipt(namespace, turn_id, message, topic)

    def mark(self, namespace, turn_id, target, quote, *, state='uncertain'):
        """Mark or clear a unique source fragment without changing the stored statement."""
        for field, value in (('namespace',namespace), ('turn_id',turn_id), ('target',target), ('quote',quote)):
            _text(value, field)
        if state not in ('uncertain', 'confirmed'):
            raise ValueError('state must be uncertain or confirmed')
        self.conn.execute('BEGIN IMMEDIATE')
        with self.conn:
            existing = self.conn.execute('SELECT t.seq, t.content, r.target_turn, r.state FROM live_turns t '
                'LEFT JOIN live_reviews r ON r.seq=t.seq WHERE t.namespace=? AND t.turn_id=?',
                (namespace, turn_id)).fetchone()
            if existing is not None:
                if (existing['content'], existing['target_turn'], existing['state']) != (quote, target, state):
                    raise ValueError('Turn ID already has different contents')
                return existing['seq']
            row = self.conn.execute('SELECT t.content FROM live_turns t LEFT JOIN live_reviews r ON r.seq=t.seq '
                'WHERE t.namespace=? AND t.turn_id=? AND r.seq IS NULL AND NOT EXISTS(SELECT 1 FROM live_turns s '
                'WHERE s.namespace=t.namespace AND s.replaces=t.turn_id)', (namespace, target)).fetchone()
            if row is None:
                raise ValueError('Review target must be a current statement in this conversation')
            start = quote_start(row['content'], quote)
            cursor = self.conn.execute('INSERT INTO live_turns(namespace,turn_id,topic,content) VALUES (?,?,?,?)',
                                        (namespace, turn_id, '', quote))
            self.conn.execute('INSERT INTO live_reviews(seq,namespace,target_turn,start_pos,end_pos,state) '
                'VALUES (?,?,?,?,?,?)', (cursor.lastrowid, namespace, target, start, start+len(quote), state))
            return cursor.lastrowid

    def turns(self, namespace, *, as_of=None):
        _text(namespace, 'namespace')
        if as_of is not None and (type(as_of) is not int or as_of < 0):
            raise ValueError('as_of must be a nonnegative turn sequence')
        rows = self.conn.execute('SELECT t.seq, t.turn_id, t.topic, t.content, t.replaces, '
                                 'e.old_text, e.replacement_text, r.target_turn, r.start_pos, r.end_pos, r.state, m.message, '
                                 'older.turn_id AS candidate_target, p.old_text AS candidate_old, p.new_text AS candidate_new, '
                                 's.content AS search_key '
                                 'FROM live_turns t '
                                 'LEFT JOIN live_fragment_edits e ON t.seq=e.seq '
                                 'LEFT JOIN live_reviews r ON t.seq=r.seq '
                                 'LEFT JOIN live_received_messages m ON m.seq=t.seq '
                                 'LEFT JOIN live_candidate_links p ON p.seq=t.seq '
                                 'LEFT JOIN live_turns older ON older.seq=p.target_seq '
                                 'LEFT JOIN live_search_keys s ON t.seq=s.seq '
                                 'WHERE t.namespace=? AND (? IS NULL OR t.seq<=?) ORDER BY t.seq',
                                 (namespace, as_of, as_of))
        result = []
        for row in rows:
            data = {k:row[k] for k in ('seq','turn_id','topic','content','replaces')}
            if row['old_text'] is not None:
                data.update(old_text=row['old_text'], replacement_text=row['replacement_text'])
            if row['message'] is not None and row['message'] != row['content']:
                data['source_message'] = row['message']
            if row['search_key'] is not None:
                data['search_key'] = row['search_key']
            if row['candidate_target'] is not None:
                data['possible_change'] = dict(target=row['candidate_target'], old=row['candidate_old'], new=row['candidate_new'])
            if row['state'] is not None:
                data['review'] = dict(target=row['target_turn'], start=row['start_pos'], end=row['end_pos'], state=row['state'])
            result.append(data)
        return result

    def suggest_replacement(self, namespace, message, *, topic=''):
        """Suggest a unique active target for an explicit correction, without writing it."""
        _text(message, 'message')
        _text(topic, 'topic', nonempty=False)
        if not CORRECTION.search(message) or TENTATIVE.search(message) or message.rstrip().endswith(('?', '？')):
            return None
        rows = self.turns(namespace)
        replaced = {turn['replaces'] for turn in rows}
        active = [turn for turn in rows if turn['turn_id'] not in replaced and turn['topic']]
        if topic:
            key = ' '.join(topic.casefold().split())
            matches = [turn for turn in active if ' '.join(turn['topic'].casefold().split()) == key]
        else:
            words = set(re.findall(r'\w+', message.casefold()))
            matches = [turn for turn in active if set(re.findall(r'\w+', turn['topic'].casefold())) <= words]
            if not matches and active and PREVIOUS.search(message):
                matches = active[-1:]
        return matches[0] if len(matches) == 1 else None

    def _resolve_cutoff(self, namespace, as_of, before_update):
        if before_update is None:
            return as_of
        _text(before_update,'before_update')
        if as_of is not None:
            raise ValueError('Specify either as_of or before_update')
        anchor = self.conn.execute('SELECT seq FROM live_turns WHERE namespace=? AND turn_id=? '
                                   'AND replaces IS NOT NULL',(namespace,before_update)).fetchone()
        if anchor is None:
            raise ValueError('before_update must name a confirmed revision in this conversation')
        return anchor['seq']-1

    def recall(self, namespace, question, *, view='current', as_of=None, before_update=None, limit=6,
               budget_bytes=6000, encoder=None, follow_revisions=True, uncertainty='mask',
               infer_boundary=True, follow_possible=True, candidate_limit=None, context_fits=None,
               possible_rank_limit=None):
        """Rank visible turns and pack evidence under the supplied context constraints.

        Linked history selects related versions together and presents the original turns in time order.
        A context predicate can account for reader overhead and skip turns that would exceed it.
        """
        _text(question, 'question')
        as_of = self._resolve_cutoff(namespace,as_of,before_update)
        auto = view == 'auto'
        if auto:
            view = requested_view(question) if before_update is None else 'current'
        if view not in RECALL_VIEWS:
            raise ValueError(f"view must be one of {', '.join(RECALL_VIEWS)} or auto")
        if uncertainty not in ('mask', 'annotate', 'ignore'):
            raise ValueError('uncertainty must be mask, annotate or ignore')
        if type(limit) is not int or type(budget_bytes) is not int or min(limit, budget_bytes) < 1:
            raise ValueError('limit and budget_bytes must be positive integers')
        if candidate_limit is not None and (type(candidate_limit) is not int or candidate_limit < 1):
            raise ValueError('candidate_limit must be a positive integer')
        if possible_rank_limit is not None and (type(possible_rank_limit) is not int or possible_rank_limit < 1):
            raise ValueError('possible_rank_limit must be a positive integer')
        timeline = self.turns(namespace, as_of=as_of)
        if auto and view == 'history' and as_of is None and infer_boundary:
            anchor = select_update_boundary(timeline, question)
            if anchor is not None:
                before_update = anchor['turn_id']
                timeline = [row for row in timeline if row['seq'] < anchor['seq']]
                view = 'current'
        turns = [r for r in timeline if 'review' not in r]
        sequence = timeline[-1]['seq'] if timeline else 0
        version_view = view in VERSION_VIEWS
        chronological = not version_view or view == 'linked_history'
        pending = review_spans(timeline) if (view == 'current' or version_view) and uncertainty != 'ignore' else {}
        replacements = {r['replaces']: r['turn_id'] for r in turns if r['replaces'] is not None}
        latest = {}
        for row in reversed(turns):
            identity = row['turn_id']
            successor = replacements.get(identity)
            latest[identity] = latest[successor] if successor is not None else row
        paired = {}
        if follow_possible:
            for row in reversed(turns):
                change = row.get('possible_change')
                if change is not None:
                    identity, target = row['turn_id'], change['target']
                    paired.setdefault(identity, target)
                    paired.setdefault(target, identity)
        documents = [r['topic'] + '\n' + r['content'] for r in turns]
        if not turns:
            return dict(context='', source_ids=[], context_hash=sha256(b'').hexdigest(), as_of=sequence, records=[])
        keys = [(i, r['search_key']) for i, r in enumerate(turns) if 'search_key' in r] if view == 'indexed_versions' else []
        key_texts = [key for _, key in keys]
        encoder = encoder if encoder is not None else LexicalEncoder(documents + key_texts)
        query = encoder.encode(question)
        scores = encoder.encode_many(documents) @ query
        if key_texts:
            for (i, _), score in zip(keys, encoder.encode_many(key_texts) @ query, strict=True):
                scores[i] = max(scores[i], score)
        ranked = sorted(zip(turns, scores), key=lambda pair: (-pair[1], -pair[0]['seq']))
        if paired and possible_rank_limit is not None:
            nearby = {row['turn_id'] for row, score in ranked[:possible_rank_limit] if score > 0}
            paired = {left: right for left, right in paired.items() if left in nearby and right in nearby}
        by_id = {row['turn_id']: row for row in turns}
        chosen = []
        included = set()
        context = ''
        for hit, score in islice(ranked, candidate_limit):
            if score <= 0 or len(chosen) == limit:
                break
            opposite = by_id.get(paired.get(hit['turn_id']))
            group = (hit, opposite) if opposite is not None else (hit,)
            if version_view:
                head = latest[hit['turn_id']]
                previous = by_id.get(head['replaces'])
                group = tuple(r for r in (head, previous, hit, opposite) if r is not None)
            for row in group:
                if len(chosen) == limit:
                    break
                if view == 'current':
                    if not follow_revisions and row['turn_id'] in replacements:
                        break
                    row = latest[row['turn_id']]
                    if HYPOTHETICAL_START.match(row['content']):
                        break
                if row['turn_id'] in included:
                    continue
                if version_view and not chronological and (row['replaces'] is not None or row['turn_id'] in replacements):
                    effective = latest[row['turn_id']]['turn_id']
                    row = dict(row, revision_status='current' if effective == row['turn_id'] else 'previous',
                               effective_turn=effective)
                if pending.get(row['turn_id']):
                    row = dict(row, uncertain_spans=pending[row['turn_id']])
                proposal = [*chosen, row]
                if chronological:
                    proposal.sort(key=lambda item: item['seq'])
                text = '\n'.join(render_turn(item, uncertainty=uncertainty) for item in proposal)
                if len(text.encode('utf-8')) > budget_bytes:
                    break
                if context_fits is not None:
                    reader_text = render_version_groups(proposal, uncertainty=uncertainty)[0] if view == 'timeline' else text
                    if not context_fits(reader_text):
                        continue
                context = text
                chosen = proposal
                included.add(row['turn_id'])
        if view == 'timeline':
            context, chosen = render_version_groups(chosen, uncertainty=uncertainty)
        result = dict(context=context, source_ids=[row['turn_id'] for row in chosen],
                      context_hash=sha256(context.encode('utf-8')).hexdigest(), as_of=sequence, records=chosen)
        if before_update is not None:
            result['before_update'] = before_update
        return result


def render_turn(turn, *, uncertainty='mask'):
    label = f" | {turn['topic']}" if turn['topic'] else ''
    if turn.get('revision_status') == 'current':
        label += ' | latest in chain'
    elif turn.get('revision_status') == 'previous':
        label += f" | earlier in chain, latest [{turn['effective_turn']}]"
    elif turn.get('revision_status') == 'immediately_previous':
        label += ' | immediately previous'
    elif turn.get('revision_status') == 'older':
        label += ' | older in chain'
    content = turn['content']
    if uncertainty != 'ignore':
        for start, end in reversed(turn.get('uncertain_spans', [])):
            marker = '[unverified]' if uncertainty == 'mask' else f'[unverified: {content[start:end]}]'
            content = content[:start] + marker + content[end:]
    return f"[{turn['turn_id']}] turn {turn['seq']}{label} | {content}"


def render_version_groups(records, *, uncertainty='mask', distinguish_previous=True):
    """Keep ranked chain groups together and read each group in turn order."""
    groups = {}
    for row in records:
        groups.setdefault(row.get('effective_turn', row['turn_id']), []).append(row)
    ordered = []
    for rows in groups.values():
        head = next((r for r in rows if r.get('revision_status') == 'current'), None)
        previous = head['replaces'] if head is not None else None
        for row in sorted(rows, key=lambda r: r['seq']):
            if distinguish_previous and row.get('revision_status') == 'previous':
                role = 'immediately_previous' if row['turn_id'] == previous else 'older'
                row = dict(row, revision_status=role)
            ordered.append(row)
    return '\n'.join(render_turn(row, uncertainty=uncertainty) for row in ordered), ordered


def main():
    import json

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--db', type=Path, required=True)
    parser.add_argument('--namespace', required=True)
    commands = parser.add_subparsers(dest='action', required=True)
    append = commands.add_parser('append')
    append.add_argument('--turn-id', required=True)
    append.add_argument('--text', required=True)
    append.add_argument('--topic', default='')
    append.add_argument('--replaces')
    append.add_argument('--old-text', help='Exact quoted fragment replaced by --text')
    append.add_argument('--search-key', default='', help='Optional retrieval text for indexed_versions')
    receive = commands.add_parser('receive', help='Save a message and look for a related earlier statement')
    receive.add_argument('--turn-id', required=True)
    receive.add_argument('--text', required=True)
    receive.add_argument('--topic', default='')
    receive.add_argument('--facts', action='store_true', help='Extract independently verified facts from this turn')
    mark = commands.add_parser('mark')
    mark.add_argument('--turn-id', required=True)
    mark.add_argument('--target', required=True)
    mark.add_argument('--quote', required=True)
    mark.add_argument('--state', choices=('uncertain','confirmed'), default='uncertain')
    suggest = commands.add_parser('suggest')
    suggest.add_argument('--text', required=True)
    suggest.add_argument('--topic', default='')
    for action in ('recall', 'ask'):
        cmd = commands.add_parser(action)
        cmd.add_argument('--text', required=True)
        cmd.add_argument('--view', choices=(*RECALL_VIEWS,*FACT_VIEWS,'auto'), default='current')
        cutoff = cmd.add_mutually_exclusive_group()
        cutoff.add_argument('--as-of', type=int)
        cutoff.add_argument('--before-update', help='Turn ID of a confirmed revision')
    args = parser.parse_args()
    answer_cache = None
    with LiveMemory(args.db) as memory:
        if args.action == 'append':
            seq = memory.append(args.namespace, args.turn_id, args.text, topic=args.topic, replaces=args.replaces,
                                old_text=args.old_text, search_key=args.search_key)
            result = dict(sequence=seq, turn_id=args.turn_id)
        elif args.action == 'receive':
            write = memory.capture_facts if args.facts else memory.receive
            result = write(args.namespace,args.turn_id,args.text,topic=args.topic)
        elif args.action == 'mark':
            seq = memory.mark(args.namespace, args.turn_id, args.target, args.quote, state=args.state)
            result = dict(sequence=seq, turn_id=args.turn_id)
        elif args.action == 'suggest':
            result = dict(proposed_replacement=memory.suggest_replacement(args.namespace, args.text, topic=args.topic))
        elif args.view in FACT_VIEWS:
            encoder = None
            if args.action == 'ask':
                from .model_cache import ModelCache, SemanticEncoder

                answer_cache = ModelCache()
                encoder = SemanticEncoder(answer_cache)
            result = memory.recall_facts(args.namespace,args.text,view=args.view,
                                         as_of=args.as_of,before_update=args.before_update,encoder=encoder)
        else:
            result = memory.recall(args.namespace, args.text, view=args.view, as_of=args.as_of,
                                   before_update=args.before_update)
    if args.action == 'ask':
        from .model_cache import ModelCache
        from .reader import SHORT_READER, read_evidence

        prompt = SHORT_READER
        if args.view in ('versions', 'timeline', 'indexed_versions'):
            prompt += (' For a confirmed version chain, use the version valid at the requested time. '
                       'The current version is valid at the retrieval boundary. Older versions can answer history questions. '
                       'A change to one attribute leaves other supported details available.')
        elif args.view in ('linked_history',*FACT_VIEWS):
            prompt += (' Higher turn numbers are later messages. If a fact changed, use the version valid at '
                       'the requested time. A change to one attribute leaves other supported details available.')
        if any(r.get('uncertain_spans') for r in result['records']):
            prompt += ' An [unverified] placeholder is unavailable for current answers. Use other supported facts.'
        result['answer'], _ = read_evidence(answer_cache or ModelCache(),result,args.text,prompt=prompt)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()

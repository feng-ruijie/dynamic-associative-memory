"""SQLite storage and transactional simulated co-retrieval feedback.

The evidence namespace is immutable once a run is created. Usage weights are
run-local; reads calculate decay without modifying the database. No evaluator
labels or answers are required by this module.
"""

from contextlib import contextmanager
from hashlib import sha256
from itertools import combinations
import json
import math
from pathlib import Path
import sqlite3

from .config import Config


def _json(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True,
                      separators=(",", ":"), allow_nan=False)


def _digest(value):
    return sha256(_json(value).encode("utf-8")).hexdigest()


def _text(value, field, *, nonempty=True):
    if not isinstance(value, str) or (nonempty and not value.strip()):
        raise ValueError(f"{field} must be {'nonempty ' if nonempty else ''}text")
    return value


def _ids(value, field, *, nonempty=False):
    if not isinstance(value, list):
        raise ValueError(f"{field} must be a list")
    result = list(dict.fromkeys(_text(v, field) for v in value))
    if nonempty and not result:
        raise ValueError(f"{field} must not be empty")
    return result


def _payload(record, required, defaults, optional=()):
    if not isinstance(record, dict):
        raise ValueError("record must be an object")
    missing = set(required) - record.keys()
    unknown = record.keys() - set(required) - defaults.keys() - set(optional)
    if missing or unknown:
        raise ValueError(f"invalid fields; missing={sorted(missing)}, unknown={sorted(unknown)}")
    # JSON round-trip both detaches mutable inputs and rejects non-JSON values.
    result = json.loads(_json({**defaults, **record}))
    _text(result["namespace_id"], "namespace_id")
    return result


class Store:
    def __init__(self, path):
        self.path = str(path)
        if self.path != ":memory:":
            Path(self.path).parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(self.path, timeout=30, isolation_level=None)
        self.conn.row_factory = sqlite3.Row
        self.conn.execute("PRAGMA foreign_keys=ON")
        self.conn.executescript("""
        CREATE TABLE IF NOT EXISTS schema_meta (
            version INTEGER PRIMARY KEY CHECK (version = 1)
        );
        INSERT OR IGNORE INTO schema_meta VALUES (1);
        CREATE TABLE IF NOT EXISTS raw_interactions (
            namespace_id TEXT NOT NULL,
            interaction_id TEXT NOT NULL,
            payload TEXT NOT NULL,
            PRIMARY KEY (namespace_id, interaction_id)
        );
        CREATE TABLE IF NOT EXISTS nodes (
            namespace_id TEXT NOT NULL,
            memory_id TEXT NOT NULL,
            payload TEXT NOT NULL,
            PRIMARY KEY (namespace_id, memory_id)
        );
        CREATE TABLE IF NOT EXISTS node_sources (
            namespace_id TEXT NOT NULL,
            memory_id TEXT NOT NULL,
            interaction_id TEXT NOT NULL,
            PRIMARY KEY (namespace_id, memory_id, interaction_id),
            FOREIGN KEY (namespace_id,memory_id) REFERENCES nodes(namespace_id,memory_id),
            FOREIGN KEY (namespace_id,interaction_id) REFERENCES raw_interactions(namespace_id,interaction_id)
        );
        CREATE TABLE IF NOT EXISTS semantic_edges (
            namespace_id TEXT NOT NULL,
            node_lo TEXT NOT NULL,
            node_hi TEXT NOT NULL,
            relation_type TEXT NOT NULL CHECK (relation_type IN ('same_entity','same_event')),
            payload TEXT NOT NULL,
            PRIMARY KEY (namespace_id,node_lo,node_hi,relation_type),
            CHECK (node_lo < node_hi),
            FOREIGN KEY (namespace_id,node_lo) REFERENCES nodes(namespace_id,memory_id),
            FOREIGN KEY (namespace_id,node_hi) REFERENCES nodes(namespace_id,memory_id)
        );
        CREATE TABLE IF NOT EXISTS runs (
            run_id TEXT PRIMARY KEY,
            namespace_id TEXT NOT NULL,
            mode TEXT NOT NULL CHECK (mode IN ('raw','vector','static','dynamic')),
            config TEXT NOT NULL,
            base_snapshot_id TEXT NOT NULL,
            support_step INTEGER NOT NULL DEFAULT 0 CHECK (support_step >= 0),
            UNIQUE (run_id, namespace_id)
        );
        CREATE TABLE IF NOT EXISTS usage_edges (
            run_id TEXT NOT NULL,
            namespace_id TEXT NOT NULL,
            node_lo TEXT NOT NULL,
            node_hi TEXT NOT NULL,
            weight REAL NOT NULL CHECK (weight >= 0),
            coactivation_count INTEGER NOT NULL CHECK (coactivation_count >= 1),
            last_update_step INTEGER NOT NULL CHECK (last_update_step >= 1),
            last_activated_step INTEGER NOT NULL CHECK (last_activated_step >= 1),
            PRIMARY KEY (run_id,node_lo,node_hi),
            CHECK (node_lo < node_hi),
            FOREIGN KEY (run_id,namespace_id) REFERENCES runs(run_id,namespace_id),
            FOREIGN KEY (namespace_id,node_lo) REFERENCES nodes(namespace_id,memory_id),
            FOREIGN KEY (namespace_id,node_hi) REFERENCES nodes(namespace_id,memory_id)
        );
        CREATE TABLE IF NOT EXISTS retrieval_events (
            sequence INTEGER PRIMARY KEY AUTOINCREMENT,
            run_id TEXT NOT NULL REFERENCES runs(run_id),
            event_id TEXT NOT NULL,
            request_hash TEXT NOT NULL,
            payload TEXT NOT NULL,
            UNIQUE (run_id,event_id)
        );
        """)

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.close()

    def close(self):
        self.conn.close()

    @contextmanager
    def read_snapshot(self):
        """Read a consistent SQLite snapshot across several SELECT statements.

        Existing transactions are reused, including the write transaction used
        to validate feedback. Otherwise this context opens a read-only deferred
        transaction, with SQLite pinning its snapshot at the first SELECT.
        Nested contexts never commit or roll back their caller's transaction.
        """
        if self.conn.in_transaction:
            yield self
            return
        prior_query_only = self.conn.execute("PRAGMA query_only").fetchone()[0]
        self.conn.execute("PRAGMA query_only=ON")
        try:
            self.conn.execute("BEGIN")
            try:
                yield self
                self.conn.commit()
            except BaseException:
                self.conn.rollback()
                raise
        finally:
            self.conn.execute(f"PRAGMA query_only={int(prior_query_only)}")

    @contextmanager
    def _transaction(self):
        self.conn.execute("BEGIN IMMEDIATE")
        try:
            yield
            self.conn.commit()
        except BaseException:
            self.conn.rollback()
            raise

    def _writable(self, namespace_id):
        if self.conn.execute("SELECT 1 FROM runs WHERE namespace_id=? LIMIT 1", (namespace_id,)).fetchone():
            raise ValueError("namespace is frozen after creating a run")

    def _existing(self, table, where, params, payload):
        # table/where are internal constants, not user-supplied SQL fragments.
        row = self.conn.execute(f"SELECT payload FROM {table} WHERE {where}", params).fetchone()
        if row is None:
            return False
        if row["payload"] != _json(payload):
            raise ValueError("immutable record already exists with different contents")
        return True

    def add_raw(self, record):
        data = _payload(record, ("namespace_id", "interaction_id", "content"), {
            "session_id": "", "turn_id": "", "speaker_id": "", "speaker_role": "person",
            "recorded_at": None, "source_order": 0, "metadata": {},
        })
        for key in ("interaction_id", "content"):
            _text(data[key], key)
        for key in ("session_id", "turn_id", "speaker_id"):
            _text(data[key], key, nonempty=False)
        if data["speaker_role"] not in {"person", "user", "assistant", "tool"}:
            raise ValueError("invalid speaker_role")
        if type(data["source_order"]) is not int or data["source_order"] < 0:
            raise ValueError("source_order must be a nonnegative integer")
        if not isinstance(data["metadata"], dict):
            raise ValueError("metadata must be an object")
        if data["recorded_at"] is not None:
            _text(data["recorded_at"], "recorded_at")
        ns = data["namespace_id"]
        with self._transaction():
            if self._existing("raw_interactions", "namespace_id=? AND interaction_id=?",
                              (ns, data["interaction_id"]), data):
                return
            self._writable(ns)
            self.conn.execute("INSERT INTO raw_interactions VALUES (?,?,?)",
                              (ns, data["interaction_id"], _json(data)))

    def add_node(self, record):
        data = _payload(record, ("namespace_id", "memory_id", "content", "source_ids"), {
            "context": "", "entity_keys": [], "keywords": [], "memory_type": "fact",
            "index_status": "active", "recorded_at": None, "event_time_text": None,
        }, ("source_quotes", "event_time_start", "event_time_end", "extraction_score",
            "representation_version", "metadata"))
        for key in ("memory_id", "content"):
            _text(data[key], key)
        _text(data["context"], "context", nonempty=False)
        data["source_ids"] = _ids(data["source_ids"], "source_ids", nonempty=True)
        data["entity_keys"] = _ids(data["entity_keys"], "entity_keys")
        data["keywords"] = _ids(data["keywords"], "keywords")
        if data["memory_type"] not in {"fact", "event", "decision", "preference", "experience"}:
            raise ValueError("invalid memory_type")
        if data["index_status"] not in {"active", "uncertain", "rejected"}:
            raise ValueError("invalid index_status")
        for key in ("recorded_at", "event_time_text", "event_time_start", "event_time_end"):
            if data.get(key) is not None:
                _text(data[key], key)
        if "extraction_score" in data:
            self._score(data["extraction_score"], "extraction_score")
        ns = data["namespace_id"]
        with self._transaction():
            if self._existing("nodes", "namespace_id=? AND memory_id=?", (ns, data["memory_id"]), data):
                return
            self._writable(ns)
            sources = [self.get_raw(ns, source) for source in data["source_ids"]]
            if "source_quotes" in data:
                quotes = _ids(data["source_quotes"], "source_quotes", nonempty=True)
                if any(not any(quote in source["content"] for source in sources) for quote in quotes):
                    raise ValueError("source quote is not present in the cited raw records")
            self.conn.execute("INSERT INTO nodes VALUES (?,?,?)", (ns, data["memory_id"], _json(data)))
            self.conn.executemany("INSERT INTO node_sources VALUES (?,?,?)",
                                 ((ns, data["memory_id"], source) for source in data["source_ids"]))

    @staticmethod
    def _score(value, name):
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or not 0 <= value <= 1:
            raise ValueError(f"{name} must be a finite number in [0, 1]")

    def add_semantic_edge(self, record):
        data = _payload(record, ("namespace_id", "node_lo", "node_hi", "relation_type",
                                "semantic_score", "evidence_ids"),
                        {"status": "active", "rationale": ""}, ("edge_id", "builder_version"))
        lo, hi = sorted((_text(data["node_lo"], "node_lo"), _text(data["node_hi"], "node_hi")))
        if lo == hi:
            raise ValueError("self edges are not permitted")
        data["node_lo"], data["node_hi"] = lo, hi
        if data["relation_type"] not in {"same_entity", "same_event"}:
            raise ValueError("unsupported semantic relation")
        if data["status"] not in {"active", "uncertain", "rejected"}:
            raise ValueError("invalid semantic status")
        self._score(data["semantic_score"], "semantic_score")
        _text(data["rationale"], "rationale", nonempty=False)
        data["evidence_ids"] = _ids(data["evidence_ids"], "evidence_ids", nonempty=True)
        ns = data["namespace_id"]
        with self._transaction():
            key = (ns, lo, hi, data["relation_type"])
            if self._existing("semantic_edges", "namespace_id=? AND node_lo=? AND node_hi=? AND relation_type=?", key, data):
                return
            self._writable(ns)
            left, right = self.get_node(ns, lo), self.get_node(ns, hi)
            allowed = set(left["source_ids"]) | set(right["source_ids"])
            if not set(data["evidence_ids"]) <= allowed:
                raise ValueError("edge evidence must belong to its endpoints' sources")
            self.conn.execute("INSERT INTO semantic_edges VALUES (?,?,?,?,?)", (*key, _json(data)))

    def get_raw(self, namespace_id, interaction_id):
        return self._get("raw_interactions", "interaction_id", namespace_id, interaction_id)

    def get_node(self, namespace_id, memory_id):
        return self._get("nodes", "memory_id", namespace_id, memory_id)

    def _get(self, table, key, ns, identity):
        row = self.conn.execute(f"SELECT payload FROM {table} WHERE namespace_id=? AND {key}=?", (ns, identity)).fetchone()
        if row is None:
            raise KeyError(f"unknown {table} ID {identity!r} in namespace {ns!r}")
        return json.loads(row["payload"])

    def list_raw(self, namespace_id):
        return self._list("raw_interactions", namespace_id, "interaction_id")

    def list_nodes(self, namespace_id):
        return self._list("nodes", namespace_id, "memory_id")

    def list_semantic_edges(self, namespace_id):
        return self._list("semantic_edges", namespace_id, "node_lo,node_hi,relation_type")

    def _list(self, table, ns, ordering):
        return [json.loads(row["payload"]) for row in self.conn.execute(
            f"SELECT payload FROM {table} WHERE namespace_id=? ORDER BY {ordering}", (ns,))]

    def create_run(self, run_id, namespace_id, mode, config):
        _text(run_id, "run_id")
        _text(namespace_id, "namespace_id")
        if mode not in {"raw", "vector", "static", "dynamic"}:
            raise ValueError("unsupported run mode")
        cfg = Config(**config).to_dict()
        with self._transaction():
            existing = self.conn.execute("SELECT * FROM runs WHERE run_id=?", (run_id,)).fetchone()
            if existing is not None:
                # Older saved runs predate optional config fields. Their missing
                # fields have the same defaults as a new legacy run.
                old_cfg = Config(**json.loads(existing["config"])).to_dict()
                if (existing["namespace_id"], existing["mode"], old_cfg) != (namespace_id, mode, cfg):
                    raise ValueError("run ID already exists with different namespace, mode or configuration")
                return
            base = self.state_hash(namespace_id)
            self.conn.execute("INSERT INTO runs VALUES (?,?,?,?,?,0)",
                              (run_id, namespace_id, mode, _json(cfg), base))

    def get_run(self, run_id):
        row = self.conn.execute("SELECT * FROM runs WHERE run_id=?", (run_id,)).fetchone()
        if row is None:
            raise KeyError(f"unknown run {run_id!r}")
        result = dict(row)
        result["config"] = json.loads(result["config"])
        return result

    def list_usage_edges(self, run_id, effective=True):
        with self.read_snapshot():
            run = self.get_run(run_id)
            rows = [dict(row) for row in self.conn.execute(
                "SELECT * FROM usage_edges WHERE run_id=? ORDER BY node_lo,node_hi", (run_id,))]
            if effective:
                for row in rows:
                    row["weight"] *= run["config"]["retention"] ** (run["support_step"] - row["last_update_step"])
            return rows

    def record_event(self, run_id, event):
        """Log one retrieval; only dynamic support commits simulated feedback.

        Validation, idempotency, event insertion, clock advancement and all pair
        updates share a single write transaction. Frozen queries write logs only.
        """
        if not isinstance(event, dict):
            raise ValueError("event must be an object")
        data = json.loads(_json(event))
        required = {"event_id", "phase", "query", "selected_ids", "candidate_ids", "context", "source_ids"}
        if required - data.keys():
            raise ValueError(f"missing event fields: {sorted(required - data.keys())}")
        _text(data["event_id"], "event_id")
        _text(data["query"], "query", nonempty=False)
        _text(data["context"], "context", nonempty=False)
        if data["phase"] not in {"support", "query", "public_test", "debug"}:
            raise ValueError("unsupported event phase")
        for key in ("selected_ids", "candidate_ids", "source_ids"):
            data[key] = _ids(data[key], key)
        if not set(data["selected_ids"]) <= set(data["candidate_ids"]):
            raise ValueError("selected nodes must be retrieved candidates")
        for key in ("injected_ids", "cited_ids"):
            if data.get(key, []) != []:
                raise ValueError("this prototype supports simulated feedback only")
            data[key] = []
        if data.get("feedback_policy", "selected_simulated") != "selected_simulated":
            raise ValueError("unsupported feedback policy")
        if data.get("feedback_origin", "retrieval_simulation") != "retrieval_simulation":
            raise ValueError("unsupported feedback origin")
        data["feedback_policy"] = "selected_simulated"
        data["feedback_origin"] = "retrieval_simulation"
        if "run_id" in data and data["run_id"] != run_id:
            raise ValueError("event belongs to a different run")
        # Server bookkeeping is excluded so retrying a persisted event is safe.
        server_fields = {"run_id", "pre_step", "post_step", "update_applied", "activated_ids"}
        request_hash = _digest({key: value for key, value in data.items() if key not in server_fields})
        with self._transaction():
            old = self.conn.execute("SELECT request_hash,payload FROM retrieval_events WHERE run_id=? AND event_id=?",
                                    (run_id, data["event_id"])).fetchone()
            if old is not None:
                if old["request_hash"] != request_hash:
                    raise ValueError("event ID reused for different contents")
                return json.loads(old["payload"])
            run = self.get_run(run_id)
            ns, step, cfg = run["namespace_id"], run["support_step"], run["config"]
            if "pre_step" in data and (type(data["pre_step"]) is not int or data["pre_step"] != step):
                raise ValueError("stale retrieval event: pre_step differs from current run")
            raw_mode = run["mode"] == "raw"
            getter = self.get_raw if raw_mode else self.get_node
            records = {identity: getter(ns, identity) for identity in data["candidate_ids"]}
            if not raw_mode and any(record["index_status"] == "rejected" for record in records.values()):
                raise ValueError("rejected nodes are not eligible candidates")
            if len(data["selected_ids"]) > cfg["max_selected_nodes"]:
                raise ValueError("selection exceeds node limit")
            selected = [records[identity] for identity in data["selected_ids"]]
            # A pure formatter is shared with retrieval: full evidence must
            # really occur in the context, rather than merely claiming IDs.
            from .retrieval import build_context
            sources = {r["interaction_id"]: r for r in self.list_raw(ns)}
            context, source_ids = build_context(selected, sources, raw_mode=raw_mode, layout=cfg.get('evidence_layout','legacy'))
            if context != data["context"] or source_ids != data["source_ids"]:
                raise ValueError("event context/sources differ from the selected memory evidence")
            used = len(context.encode("utf-8"))
            if used > cfg["budget_bytes"]:
                raise ValueError("context exceeds the UTF-8 byte budget")
            if cfg.get('budget_tokens') is not None:
                from .budget import count_tokens
                token_count = count_tokens(context, cfg['tokenizer_sha256'])
                if token_count > cfg['budget_tokens']:
                    raise ValueError('context exceeds token budget')
                if data.get('context_tokens') != token_count:
                    raise ValueError('incorrect context_tokens')
            if "budget_used" in data and data["budget_used"] != used:
                raise ValueError("incorrect budget_used")
            if "budget_unit" in data and data["budget_unit"] != "utf8_bytes":
                raise ValueError("incorrect budget unit")
            context_hash = sha256(context.encode("utf-8")).hexdigest()
            if "context_hash" in data and data["context_hash"] != context_hash:
                raise ValueError("incorrect context_hash")
            apply = run["mode"] == "dynamic" and data["phase"] == "support"
            activated = data["selected_ids"] if apply else []
            if "activated_ids" in data and data["activated_ids"] != activated:
                raise ValueError("invalid activated_ids")
            next_step = step + 1 if apply else step
            if apply:
                for lo, hi in combinations(sorted(activated), 2):
                    row = self.conn.execute("SELECT * FROM usage_edges WHERE run_id=? AND node_lo=? AND node_hi=?",
                                            (run_id, lo, hi)).fetchone()
                    previous = 0.0 if row is None else row["weight"] * cfg["retention"] ** (next_step - row["last_update_step"])
                    weight = min(cfg["max_weight"], previous + cfg["learning_rate"])
                    count = 1 if row is None else row["coactivation_count"] + 1
                    self.conn.execute("""INSERT INTO usage_edges VALUES (?,?,?,?,?,?,?,?)
                        ON CONFLICT(run_id,node_lo,node_hi) DO UPDATE SET
                        weight=excluded.weight,coactivation_count=excluded.coactivation_count,
                        last_update_step=excluded.last_update_step,last_activated_step=excluded.last_activated_step""",
                        (run_id, ns, lo, hi, weight, count, next_step, next_step))
                self.conn.execute("UPDATE runs SET support_step=? WHERE run_id=?", (next_step, run_id))
            data.update(run_id=run_id, pre_step=step, post_step=next_step,
                        update_applied=apply, activated_ids=activated)
            self.conn.execute("INSERT INTO retrieval_events(run_id,event_id,request_hash,payload) VALUES (?,?,?,?)",
                              (run_id, data["event_id"], request_hash, _json(data)))
            return json.loads(_json(data))

    def get_event(self, run_id, event_id):
        self.get_run(run_id)
        row = self.conn.execute("SELECT payload FROM retrieval_events WHERE run_id=? AND event_id=?", (run_id, event_id)).fetchone()
        return None if row is None else json.loads(row["payload"])

    def list_events(self, run_id):
        self.get_run(run_id)
        return [json.loads(row["payload"]) for row in self.conn.execute(
            "SELECT payload FROM retrieval_events WHERE run_id=? ORDER BY sequence", (run_id,))]

    def support_selections(self, run_id):
        """Project only committed history into the ranker, never test or debug events."""
        with self.read_snapshot():
            run = self.get_run(run_id)
            rows = self.conn.execute("""
                SELECT event_id, json_extract(payload,'$.query') AS query,
                       json_extract(payload,'$.activated_ids') AS nodes,
                       json_extract(payload,'$.post_step') AS step
                FROM retrieval_events WHERE run_id=?
                    AND json_extract(payload,'$.phase')='support'
                    AND json_extract(payload,'$.update_applied')=1
                ORDER BY sequence
            """, (run_id,))
            history = [(r['event_id'], r['query'], tuple(json.loads(r['nodes'])), r['step'])
                       for r in rows]
            if len(history) != run['support_step'] or any(
                    step != i for i, (_, _, _, step) in enumerate(history, 1)):
                raise ValueError('Inconsistent support history')
            return history

    def export_state(self, namespace_id, run_id=None):
        with self.read_snapshot():
            result = {"schema_version": 1, "namespace_id": namespace_id,
                      "raw_interactions": self.list_raw(namespace_id),
                      "nodes": self.list_nodes(namespace_id),
                      "semantic_edges": self.list_semantic_edges(namespace_id)}
            if run_id is not None:
                run = self.get_run(run_id)
                if run["namespace_id"] != namespace_id:
                    raise ValueError("run belongs to a different namespace")
                result["run"] = run
                result["usage_edges"] = self.list_usage_edges(run_id, effective=False)
            return result

    def state_hash(self, namespace_id, run_id=None):
        with self.read_snapshot():
            return _digest(self.export_state(namespace_id, run_id))

    def backup(self, destination):
        """Create a consistent SQLite snapshot without overwriting a file."""
        path = Path(destination)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("xb"):
            pass
        try:
            target = sqlite3.connect(path)
            try:
                self.conn.backup(target)
            finally:
                target.close()
        except BaseException:
            path.unlink(missing_ok=True)
            raise
        return str(path)

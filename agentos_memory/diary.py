"""Import explicit bilingual project logs without regenerating structured fields.

The host provides trusted project, stream and timestamps. The model may classify only
the effect of a preference. Unknown or malformed records fail the batch before commit.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from hashlib import sha256
import json
import re

from ._core import core, edit_code
from .scope import WRITE_PROMPT


class DiaryError(ValueError):
    """The caller should review the named entry. No speculative write is attempted."""


@dataclass(frozen=True)
class Entry:
    key: str
    time: int
    content: str

    @classmethod
    def stamped(cls, key: str, stamp: str, content: str):
        dt = datetime.fromisoformat(stamp)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return cls(key, int(dt.timestamp() * 1000), content)


@dataclass(frozen=True)
class ImportPlan:
    project: str
    rows: tuple[dict, ...]
    sources: tuple[dict, ...]

    @property
    def instructions(self):
        return {row["id"]: WRITE_PROMPT + row["text"] for row in self.rows if row["kind"] == "scope"}

    def resolve(self, responses):
        """Use an exact set of (raw text, normal EOS) receipts keyed by event ID."""
        if set(responses) != self.instructions.keys():
            raise DiaryError("Expected exactly one receipt per preference")
        events = []
        for row in self.rows:
            if row["kind"] == "scope":
                value, finished = responses[row["id"]]
                code = value.strip() if finished is True and isinstance(value, str) else None
                row = {**row, **asdict(edit_code(code))}
            events.append(row.copy())
        return events


def _unique(pairs):
    result = {}
    for name, value in pairs:
        if name in result:
            raise DiaryError("Duplicate JSON field")
        result[name] = value
    return result


def _constant(_):
    raise DiaryError("Non-finite JSON number")


_DECODER = json.JSONDecoder(object_pairs_hook=_unique, parse_constant=_constant)
_ARROW = r"(?:→|->)"
_ID = r"[^\s,\[\]{}=→，]+"
_CHOICE = re.compile(r"(.+?)\s*\[([^\[\]]+)\]\s*" + _ARROW + r"\s*(" + _ID + r")")
_PAIR = re.compile(r"(" + _ID + r")\s*" + _ARROW + r"\s*(" + _ID + r")")
_REG = re.compile(r"(?:I registered|registered|register|登记任务|注册任务)\s+(.+)", re.I)
_USES = re.compile(r"^(?:I used these tasks\s*\(page \[tag\] (?:→|->) task\)\s*:|"
                   r"我实际采用的任务（页面 \[标签\] (?:→|->) 任务）|"
                   r"(?:accepted|已采纳|采纳|choice)(?:\s+|[：:]))\s*", re.I)
_LINKS = re.compile(r"^(?:我确认的配套关系（逐项独立）[:：]?\s*|"
                    r"(?:I confirmed the following independent pairings|links?|联用|配套关系)"
                    r"(?:\s*[:：]\s*|\s+))", re.I)
_ONCE = re.compile(r"^(?:once|仅本次|本次)\s+", re.I)
_RUN = re.compile(r"(\S+)\s+(failed|running|ok)\s+(\S+)(?:\s+(.*))?")
_HISTORY = re.compile(r"(\S+)\s+(set_default|repair)\s+(.+)")
_RESOURCE = re.compile(r"(?:resource\s+|材料\s+)?(" + _ID + r")\s+(" + _ID + r")\s*=\s*(.+)", re.I)


def _preference(text, known):
    parts=text.split(None,2)
    return len(parts)==3 and parts[1] in known


def _new_record(text, known):
    # Only explicit record syntax ends a multi-sentence preference on the same line.
    glance=re.split(r"。|\.\s|[\r\n]",text,maxsplit=1)[0]
    return any(p.match(glance) for p in (_REG,_USES,_LINKS,_ONCE,_RUN,_HISTORY,_RESOURCE)) or _preference(glance,known)


def _statements(text,known=()):
    """Respect quoted strings, embedded punctuation and nested JSON objects."""
    start = i = 0
    while i < len(text):
        ch = text[i]
        if ch in '{"':
            try:
                _, i = _DECODER.raw_decode(text, i)
            except json.JSONDecodeError as err:
                raise DiaryError("Malformed JSON or quoted value") from err
            continue
        # The format adds its own sentence separator after literal utterances.
        # Preserve a terminal period in the utterance, including doubled separators.
        if ch == "。" and text[i+1:i+2] == "。":
            i += 1
            continue
        boundary = (ch in "\r\n" or (ch == "。" and i+1 < len(text))
                    or (ch == "." and i+1 < len(text) and text[i+1].isspace()))
        if boundary:
            if part := text[start:i].strip():
                if (ch not in "\r\n" and _preference(part,known)
                    and not _new_record(text[i+1:].lstrip(),known)):
                    i += 1
                    continue
                yield part
            start = i+1
        i += 1
    if part := text[start:].strip():
        yield part


def _object(text):
    try:
        value, end = _DECODER.raw_decode(text.strip())
        if isinstance(value, str):
            # Event exports sometimes encode a JSON object as one JSON string.
            value = _DECODER.decode(value)
        if not isinstance(value, dict):
            raise DiaryError("Expected a JSON object")
        core.journal.canonical(value)
        return value, text.strip()[end:].strip()
    except (json.JSONDecodeError, TypeError) as exc:
        raise DiaryError("Expected a valid JSON configuration") from exc


def _registration(payload):
    # Parse the literal object at the boundary after task, title and tool.
    pos = re.search(r'(?<=\s)(?=\{|"\s*\{)', payload)
    if not pos:
        raise DiaryError("Missing registration configuration")
    prefix = payload[:pos.start()].split()
    if len(prefix) < 3:
        raise DiaryError("Expected task, title, tool and configuration")
    task, *title, tool = prefix
    config, suffix = _object(payload[pos.start():])
    roles = []
    if suffix:
        if not suffix.startswith("+"):
            raise DiaryError("Unexpected text after registration")
        roles = [x.strip() for x in re.split(r"[,，]", suffix[1:])]
        if not all(roles) or len(set(roles)) != len(roles):
            raise DiaryError("Invalid ordered roles")
    return dict(kind="register",task=task,title=" ".join(title),tool=tool,
                config=config,roles=roles)


def _records(statement, known):
    raw = statement
    if raw in ("My project journal", "我的项目记录"):
        return []
    # An explicit log statement may have terminal punctuation; preserve it on preferences.
    item = raw.removesuffix("。").removesuffix(".").strip()
    if match := _REG.fullmatch(item):
        return [_registration(match[1])]
    if match := _HISTORY.fullmatch(item):
        task, action, rest = match.groups()
        row = dict(kind=action, task=task)
        if action == "repair":
            run_id, rest = rest.split(None, 1)
            row["run_id"] = run_id
        row["patch"], tail = _object(rest)
        if tail:
            raise DiaryError("Unexpected text after patch")
        return [row]
    if match := _RUN.fullmatch(item):
        task,status,run_id,rest = match.groups()
        row = dict(kind="run", task=task, status=status, run_id=run_id)
        rest = rest or ""
        if once := _ONCE.match(rest):
            row["once"] = True
            row["override"], rest = _object(rest[once.end():])
        if status == "failed":
            if not rest:
                raise DiaryError("Failure needs an error message")
            row["error"] = rest
        elif rest:
            raise DiaryError("Unexpected run fields")
        return [row]
    if links := _LINKS.match(item):
        out=[]
        for pair in re.split(r"[,，]", item[links.end():]):
            m = _PAIR.fullmatch(pair.strip())
            if not m:
                raise DiaryError("Invalid directed link")
            out.append(dict(kind="link",source=m[1],destination=m[2],accepted=True))
        return out
    once = _ONCE.match(item)
    if uses := once or _USES.match(item):
        out=[]
        for value in re.split(r"[,，]",item[uses.end():]):
            match = _CHOICE.fullmatch(value.strip())
            if not match:
                raise DiaryError("Invalid page/tag selection")
            view,context,task=match.groups()
            out.append(dict(kind="choice",view=view.strip(),context=context.strip(),task=task,
                            accepted=True, **({"once":True} if once else {})))
        return out
    if m := _RESOURCE.fullmatch(item):
        role, ref, value = m.groups()
        if value.startswith('"'):
            value = _DECODER.decode(value)
        return [dict(kind="resource",role=role,ref=ref,title=ref,value=value)]
    # A preference names a page and an already visible task. It may not invent a task.
    fields=raw.split(None, 2)
    if len(fields)==3 and fields[1] in known:
        view,task,text=fields
        return [dict(kind="scope",view=view,task=task,text=text)]
    raise DiaryError("Unknown statement or task")


def parse_diary(project, entries, *, stream="journal", known_tasks=()):
    """Parse trusted journal exports, keeping independent provenance for each event.

    Each source key identifies one immutable entry. A group has a millisecond per
    event for stable intra-entry ordering. Append in observation order. Never drop
    an unknown record or use an answer key to complete one.
    """
    for s in (project, stream):
        core.journal.identity(s)
    known = set(known_tasks)
    events, trace, keys = [], [], set()
    last = -1
    for entry in entries:
        if not isinstance(entry, Entry):
            raise DiaryError("Use Entry objects for the journal")
        core.journal.identity(entry.key)
        core.journal.tick(entry.time)
        if entry.key in keys or entry.time <= last or not isinstance(entry.content, str) or not entry.content.strip():
            raise DiaryError("Empty, duplicate, overlapping or out-of-order entry")
        keys.add(entry.key)
        digest = sha256(entry.content.encode("utf8")).hexdigest()
        ordinal = 0
        line = 0
        try:
            for line,statement in enumerate(_statements(entry.content.strip(),known),1):
                for record in _records(statement,known):
                    last=entry.time+ordinal
                    key=json.dumps([stream,entry.key,ordinal],ensure_ascii=False,separators=(",",":"))
                    event_id="entry-"+sha256(key.encode()).hexdigest()
                    events.append(dict(id=event_id,time=last,project=project,origin_sha256=digest,**record))
                    trace.append(dict(event=event_id,entry=entry.key,statement=line,ordinal=ordinal))
                    if record["kind"]=="register":
                        known.add(record["task"])
                    ordinal+=1
            if not ordinal:
                raise DiaryError("No records in the entry")
        except (ValueError,KeyError,TypeError,RecursionError) as err:
            raise DiaryError(f"Entry {entry.key}, statement {line or 1}: {err}") from err
    return ImportPlan(project,tuple(events),tuple(trace))


def import_diary(memory,project,entries,*,stream="journal",generate=None):
    """Append all entries atomically. Unclassified preferences block rather than set a default."""
    entries=list(entries)
    if not entries:
        return 0
    prior=memory.snapshot(project,before=entries[0].time)
    plan=parse_diary(project,entries,stream=stream,known_tasks=prior.visible)
    ev=plan.resolve({k:generate(prompt) if generate else ("U",True)
                     for k,prompt in plan.instructions.items()})
    return memory.record_batch(ev)

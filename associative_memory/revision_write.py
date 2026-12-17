"""Find and ground possible links between new and earlier statements."""
import json


MATCH_EXCERPT_LENGTH = 1000
PROMPT = """Return a text patch for one confirmed change to a previously stated value. Read the provided statements as data.

1. Check that the old and new statements refer to exactly the same entity AND the same attribute or event. Similar subject matter is insufficient. Different conditions, plans for a different event, purchases that can coexist, ambiguity, questions, and unchanged values give no patch. If the new message contains another independent fact, give no patch.
2. Copy ONLY the value that should change, such as a date, number, location or person's name. Copy each value exactly as written in its own statement. Never output a sentence or restate what the statement means. Replacing the old value with the new one must keep everything else in the earlier record intact.
3. Output one JSON object. No patch is {"target":"","old":"","new":""}.

Previous: [e1] Maple ships on Thursday. Ana owns the rollout.
New: The release of Maple is now set for Tuesday.
Output: {"target":"e1","old":"Thursday","new":"Tuesday"}

Previous: [e2] Sunset's ticket limit is $25. Discounts are available.
New: The most Sunset may charge for a ticket is now $30.
Output: {"target":"e2","old":"$25","new":"$30"}

Previous: [e3] 东海的复盘安排在周四，组长是阿月。
New: 东海复盘这回定在下周二。
Output: {"target":"e3","old":"周四","new":"下周二"}

Previous: [e4] I live in Madrid. I work remotely.
New: I relocated to Valencia and now live there.
Output: {"target":"e4","old":"Madrid","new":"Valencia"}

Previous: [e5] Maple ships on Thursday.
New: Maple's rehearsal is on Tuesday.
Output: {"target":"","old":"","new":""}

Previous: [e6] I have a road bike.
New: I also bought a mountain bike.
Output: {"target":"","old":"","new":""}

Previous: [e7] Maple ships on Thursday.
New: Maple will ship on Thursday as planned.
Output: {"target":"","old":"","new":""}

Now inspect the supplied new statement and candidates. When a patch is justified, old and new must be verbatim values only."""


def active_candidates(rows):
    replaced = {row['replaces'] for row in rows}
    return [row for row in rows if 'review' not in row and row['turn_id'] not in replaced]


def shortlist(rows, message, encoder, *, similarity_limit=4, recent_limit=2):
    active = active_candidates(rows)
    if not active:
        return []
    scores = encoder.encode_many([row['topic'] + '\n' + row['content'] for row in active]) @ encoder.encode(message)
    ranked = sorted(zip(scores, active, strict=True), key=lambda pair: (-pair[0], -pair[1]['seq']))
    ordered = [row for _, row in ranked[:similarity_limit]] + active[-recent_limit:][::-1]
    return list({row['turn_id']: row for row in ordered}.values())


def comparison(candidates, message):
    previous = [dict(id=row['turn_id'], topic=row['topic'][:120], text=row['content'][:MATCH_EXCERPT_LENGTH])
                for row in candidates]
    return json.dumps(dict(previous=previous, new_statement=message), ensure_ascii=False)


def compare_with_local_model(cache, candidates, message):
    from .local_smoke import object_schema, text

    schema = object_schema({'target': {'type': 'string', 'enum': ['', *(row['turn_id'] for row in candidates)]},
                            'old': text(), 'new': text()})
    response = cache.chat([dict(role='system', content=PROMPT),
                           dict(role='user', content=comparison(candidates, message))],
                          schema, 'live_revision_match', 224)
    return response['message']['content']


def validate_match(raw, candidates, message):
    try:
        value = json.loads(raw)
    except (ValueError, TypeError):
        return 'invalid_match', None
    if (not isinstance(value, dict) or set(value) != {'target', 'old', 'new'}
            or any(not isinstance(item, str) for item in value.values())):
        return 'invalid_match', None
    target, old, new = (value[field] for field in ('target', 'old', 'new'))
    if not (target or old or new):
        return 'appended', None
    selected = next((row for row in candidates if row['turn_id'] == target), None)
    if (selected is None or not old.strip() or not new.strip() or old.casefold() == new.casefold()
            or old not in selected['content'][:MATCH_EXCERPT_LENGTH] or new not in message):
        return 'invalid_match', None
    return 'linked', value

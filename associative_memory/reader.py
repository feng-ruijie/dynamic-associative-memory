"""Evidence-grounded short answers for both interactive use and paired evaluation."""
import json
import re
from .local_smoke import object_schema, text

SHORT_READER = (
    "Use the cited conversation turns to answer in the language of the question. "
    "Write just the shortest sufficient answer, usually a name, date or short phrase. "
    "For a list, give all supported items separated by commas. Resolve speakers and pronouns from nearby turns. "
    "Use the timestamp on the relevant turn to resolve relative dates. For 'when', give the most precise "
    "date or approximate month/year warranted by the text. A timestamp alone does not establish an event. "
    "A supported paraphrase or simple inference is acceptable. Cite the original source IDs supporting "
    "your answer. If the requested detail is absent or incompatible, answer Unknown (不知道 in Chinese) "
    "with empty citations. Never invent a name, date or number."
)


def read_evidence(cache, retrieved, question, prompt=SHORT_READER):
    ids = retrieved['source_ids']
    schema = object_schema({'answer': text(), 'source_ids': {
        'type': 'array', 'items': {'type':'string', 'enum':ids} if ids else text()}})
    response = cache.chat([{'role':'system','content':prompt},
                           {'role':'user','content':retrieved['context']+'\nQuestion: '+question}],
                          schema, 'evidence_reader', 384)
    result = json.loads(response['message']['content'])
    if (not isinstance(result.get('answer'), str) or not result['answer'].strip()
            or not isinstance(result.get('source_ids'), list) or not set(result['source_ids']) <= set(ids)):
        raise ValueError('Answer text or cited sources invalid')
    return result, response


def is_refusal(answer):
    # Explicit and common paraphrased abstentions. Keep "No" as a substantive
    # yes/no answer, and retain texts in the case report for manual inspection.
    pattern = (r"\bunknown\b|\bnot (?:explicitly |specifically |directly )?(?:stated|mentioned|provided|specified|given|disclosed|available|known|indicated)\b|"
               r"\b(?:cannot|can.t|unable to) (?:be determined|determine|tell|answer)|\b(?:no|insufficient|not enough) (?:mention|information|evidence)\b|"
               r"\b(?:does not|doesn.t|did not|didn.t) (?:mention|specify|say|state|provide|indicate)\b|"
               r"\b(?:do not|don.t) know\b|不知道|不清楚|未提及|未提供|无法确定|没有提到|信息不足")
    return bool(re.search(pattern, answer, re.I))

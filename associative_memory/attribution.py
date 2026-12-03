"""Check a proposed factual answer against turns, including who the event concerns."""
from .local_smoke import object_schema, text
import json

VERIFY = (
    'Decide whether the proposed answer to the question is supported by the conversation excerpts. '
    'First identify whom the question is about. A speaker can address a friend or discuss someone else. '
    'Check the person, event and requested detail together. A true fact about a different person does not '
    'answer this question. Use dates and adjacent turns to resolve pronouns. Accept short paraphrases and '
    'straightforward inference when the evidence supports them. If the association is contradicted or '
    'missing, return supported=false. Give a brief reason and the IDs of the relevant excerpts.'
)


def verify_claim(cache, question, proposed, retrieved):
    ids = retrieved['source_ids']
    schema=object_schema({'supported':{'type':'boolean'},'reason':text(),
                          'source_ids':{'type':'array','items':{'type':'string','enum':ids} if ids else text()}})
    messages=[{'role':'system','content':VERIFY},
              {'role':'user','content':retrieved['context']+'\nQuestion: '+question+'\nProposed answer: '+proposed}]
    response=cache.chat(messages,schema,'attribution_check',384)
    result=json.loads(response['message']['content'])
    if type(result.get('supported')) is not bool or not isinstance(result.get('source_ids'),list) or not set(result['source_ids'])<=set(ids):
        raise ValueError('Invalid attribution check')
    # A positive decision needs an identifiable source in the actual context.
    result['accepted']=result['supported'] and bool(result['source_ids'])
    return result

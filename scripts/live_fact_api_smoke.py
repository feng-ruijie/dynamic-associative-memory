"""Exercise the persistent fact API with the pinned local models."""
import argparse
from pathlib import Path

from associative_memory.cli import write_json
from associative_memory.fact_extraction import EXTRACT_PROMPT
from associative_memory.live_memory import LiveMemory
from scripts.confirmed_history_trial import get_encoder
from scripts.live_atomic_fact_write import OUTPUT_TOKENS
from scripts.live_automatic_links_trial import get_reader
from scripts.live_memory_trial import MODEL_REVISION,SHARD_HASHES,file_hash


PROMPT = (
    '根据对话证据回答指定时点的问题。轮次越大越晚，遵守消息边界。'
    '如果明确问旧值，给更改前的值。只输出简短答案。不知道时说不知道。'
)
MESSAGES = (
    ('initial','青桐项目的演示安排在周二，负责人是阿晴。'),
    ('correction','青桐项目的演示改到周五，负责人依然是阿晴。'),
)
QUESTIONS = (
    ('initial','在给定轮次，青桐项目的演示安排在周几？','周二'),
    ('correction','现在青桐项目的演示安排在周几？','周五'),
    ('correction','演示日期更改后，青桐项目的负责人是谁？','阿晴'),
)


def trial(args):
    args.output.mkdir(parents=True,exist_ok=True)
    reader = get_reader(args)
    encoder = get_encoder(args.encoder)
    db = args.output/'memory.sqlite'
    receipts, answers = {},[]
    with LiveMemory(db) as memory:
        for identity,message in MESSAGES:
            receipt = memory.capture_facts(
                'demo',identity,message,extract=lambda text:reader.generate(EXTRACT_PROMPT,text,OUTPUT_TOKENS),
            )
            receipts[identity] = receipt
    with LiveMemory(db) as memory:
        positions = {row['turn_id']:row['seq'] for row in memory.turns('demo')}
        for key,question,wanted in QUESTIONS:
            cutoff = receipts[key]['sequence']
            retrieved = memory.recall_facts('demo',question,as_of=cutoff,linked=True,encoder=encoder)
            if any(positions[source]>cutoff for source in retrieved['source_ids']):
                raise ValueError('The persisted API exposed a future turn')
            message = f"{retrieved['context']}\n轮次边界：{cutoff}\n问题：{question}"
            answer = reader.generate(PROMPT,message,48)
            answers.append(dict(as_of=cutoff,question=question,expected=wanted,answer=answer,
                                exact=answer.strip().strip('。.!！')==wanted,
                                source_ids=retrieved['source_ids'],context=retrieved['context']))
    result = dict(model_revision=MODEL_REVISION,model_weights=list(SHARD_HASHES),
                  code_sha256=file_hash(Path(__file__)),writes=receipts,answers=answers)
    write_json(args.output/'smoke.json',result)
    print(answers,flush=True)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model-dir',type=Path,required=True)
    parser.add_argument('--encoder',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    trial(parser.parse_args())

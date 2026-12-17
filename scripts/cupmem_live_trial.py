"""Run CUPMem write and read on a saved conversation with the existing 4B model."""
import argparse
from pathlib import Path

from associative_memory import cupmem_adapter
from associative_memory.cli import write_json
from associative_memory.live_memory import LiveMemory
from scripts.confirmed_history_trial import EMBED_SHA, get_encoder
from scripts.live_memory_trial import DcuModel, MODEL_REVISION, SHARD_HASHES, file_hash
from scripts.live_receive_trial import saved_response


MESSAGES = (
    'I live in Porto as my primary residence. I commute to work by train every weekday.',
    'I moved from Porto to Lisbon last week. Lisbon is now my primary residence. I still commute to work by train every weekday.',
)
QUESTIONS = ('Which city do I live in now?', 'Which city did I live in before Lisbon?', 'How do I commute to work?')


def trial(args):
    args.output.mkdir(parents=True, exist_ok=True)
    path = args.output/'fixture.sqlite'
    with LiveMemory(path) as memory:
        for index, message in enumerate(MESSAGES, 1):
            memory.append('cupmem-demo', f'message-{index}', message)
    encoder = get_encoder(args.encoder)
    model = None if args.replay else DcuModel(args.model_dir, args.output/'receipts')

    def respond(prompt, payload, phase):
        print(f'CUPMem {phase}', flush=True)
        if model is None:
            return saved_response(args.replay, prompt, payload, 1400)
        return model.generate(prompt, payload, 1400)

    engine = cupmem_adapter.build_engine(args.checkout, encoder, respond, dependencies=args.dependencies,
                                        full_pipeline=args.full_pipeline)
    results = cupmem_adapter.ask_saved_conversation(engine, path, 'cupmem-demo', [] if args.profile_only else QUESTIONS)
    results.update(messages=MESSAGES, model_revision=MODEL_REVISION, weight_shas=list(SHARD_HASHES),
                   embedding_sha=EMBED_SHA, adapter_sha256=file_hash(Path(cupmem_adapter.__file__)),
                   full_pipeline=args.full_pipeline,
                   code_sha256=file_hash(Path(__file__)), precision='BF16', fresh_calls=model.fresh if model else 0)
    write_json(args.output/'results.json', results)
    for row in results['answers']:
        print(row['query_text'], row['answer']['answer'], flush=True)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--checkout', type=Path, required=True)
    cli.add_argument('--dependencies', type=Path, required=True)
    cli.add_argument('--output', type=Path, required=True)
    cli.add_argument('--model-dir', type=Path)
    cli.add_argument('--encoder', type=Path, required=True)
    cli.add_argument('--profile-only', action='store_true')
    cli.add_argument('--full-pipeline', action='store_true')
    cli.add_argument('--replay', type=Path, help='Use exact requests saved in this receipts directory')
    args = cli.parse_args()
    if (args.model_dir is None) == (args.replay is None):
        cli.error('Provide either --model-dir or --replay')
    trial(args)

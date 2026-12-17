from .worlds import OUT, sha, save, now, read, Path


def seal(folder, batch=12):
    setup = read(folder/'setup.json')
    assert setup['hashes']['jobs.json'] == sha(folder/'jobs.json')
    spec = dict(registered=now(), jobs=sha(folder/'jobs.json'), reader=sha(Path(__file__).with_name('reader.py')),
                setup=sha(folder/'setup.json'), model='Qwen3.5-4B', dtype='bf16', do_sample=False,
                enable_thinking=False, max_new_tokens=2048, context=16384, truncation=False, batch=batch,
                n=setup['calls'], retries='None for returned outputs. Split only on OOM before any receipt.')
    save(folder/'lock.json',spec)
    print(sha(folder/'lock.json'))


if __name__ == '__main__':
    seal(OUT)

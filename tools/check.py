"""Compare cached batched greedy decoding to full-prefix PyTorch on CPU."""
from pathlib import Path
from tempfile import TemporaryDirectory
import argparse
import subprocess
import numpy as np
import torch
from model import Model

parser = argparse.ArgumentParser()
parser.add_argument('exe')
parser.add_argument('model')
parser.add_argument('--cuda', action='store_true')
parser.add_argument('--tp', type=int, default=1)
parser.add_argument('--external-trace')
args = parser.parse_args()
prompts = Path(__file__).with_name('prompts.txt').read_text().splitlines()
torch.set_num_threads(1)
m = Model().eval()
m.checkpoint(args.model, load=True)
record = np.dtype([('id', '<u4'), ('step', '<u4'), ('logits', '<f4', (256,))])


@torch.inference_mode()
def verify(path, requests, limit):
    records = np.fromfile(path, dtype=record)
    values = {(r['id'], r['step']): r['logits'] for r in records}
    assert len(values) == len(records)
    err = 0
    for i, prompt in enumerate(requests):
        ids = [1, *prompt.encode()]
        result = []
        for j in range(limit):
            ref = m(torch.tensor([ids]))[0, -1].numpy()
            actual = values.pop((i, j))
            err = max(err, np.max(np.abs(ref - actual)))
            np.testing.assert_allclose(actual, ref, atol=1e-4, rtol=1e-5, equal_nan=False)
            assert actual.argmax() == ref.argmax()
            if ref.argmax() == 0:
                break
            result.append(int(ref.argmax()))
            ids.append(result[-1])
        if requests == prompts:
            op, word = prompt[:-1].split()
            expected = dict(copy=word, upper=word.upper(), reverse=word[::-1])[op]
            assert bytes(result) == expected.encode(), (prompt, result)
    assert not values
    print('steps', len(records), 'max_abs', err)


def run(commands, lines):
    return subprocess.run([args.exe, *commands], text=True, capture_output=True,
                          input=''.join(x+'\n' for x in lines), timeout=60)


with TemporaryDirectory() as tmp:
    trace = Path(tmp)/'logits'
    if args.external_trace:
        verify(args.external_trace, prompts, 16)
    for batch, page, pages, requests, limit in [
            (3, 4, 24, prompts, 16), (1, 1, 64, prompts, 16),
            (6, 7, 5, prompts, 16), (2, 8, 17, ['a'*127, ''], 1)]:
        cmd = [args.model, '--batch', str(batch), '--page', str(page), '--pages', str(pages),
               '--new', str(limit), '--tp', str(args.tp), '--trace', str(trace)]
        if batch == 3:
            cmd.append('--warmup')
        res = run(cmd + (['--cuda'] if args.cuda else []), requests)
        assert res.returncode == 0, res.stderr
        summary = dict(x.split('=') for x in res.stdout.splitlines()[-1].split())
        assert int(summary['free_pages']) == pages
        if batch == 3:
            assert int(summary['refills']) > 0 and int(summary['peak_batch']) == 3
        if batch == 6:
            assert int(summary['peak_batch']) == 1
        verify(trace, requests, limit)
    bad = Path(tmp)/'short'
    bad.write_bytes(Path(args.model).read_bytes()[:128])
    for cmd, msg in [([bad], 'checkpoint length'), ([args.model, '--page','1','--pages','1'], 'insufficient'),
                     ([args.model, '--new','128'], 'context'), ([args.model,'--tp','3'], 'TP')]:
        res = run(cmd, prompts)
        assert res.returncode == 1 and msg in res.stderr, res.stderr
print('OK', args.exe, 'tp', args.tp)

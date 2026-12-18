"""Run the same workload in fresh processes. Report median over seven runs."""
import statistics
import subprocess
import argparse
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument('exe')
parser.add_argument('checkpoint')
parser.add_argument('--cuda', action='store_true')
parser.add_argument('--batch', type=int, default=3)
parser.add_argument('--warmup', action='store_true')
args = parser.parse_args()
prompts = Path(__file__).with_name('prompts.txt').read_text().strip() + '\n'
cmd = [args.exe, args.checkpoint, '--batch', str(args.batch), '--page', '4', '--pages', '64']
if args.cuda:
    cmd.append('--cuda')
if args.warmup:
    cmd.append('--warmup')
rows = []
for _ in range(7):
    lines = subprocess.check_output(cmd, input=prompts, text=True, timeout=90).splitlines()
    records = [dict(t.split('=', 1) for t in line.split()) for line in lines]
    summary = records.pop()
    if [r['text'] for r in records] != ['qwen', 'pihckcor', 'LINUX', 'llama', 'cba', 'TENSOR']:
        raise ValueError(lines)
    if int(summary['free_pages']) != 64 or sum(int(r['tokens']) for r in records) != 37:
        raise ValueError(summary)
    rows.append([statistics.median(float(r[k]) for r in records) for k in ('ttft_ms', 'tpot_ms')]
                + [float(summary[k]) for k in ('output_tok_s', 'rss_peak_kib', 'total_ms')])
print(summary['backend'], args.batch, 'warm' if args.warmup else 'first', 'ttft_ms tpot_ms output_tok_s rss_peak_kib total_ms',
      *[round(statistics.median(col), 4) for col in zip(*rows)])

"""Run the same workload in fresh processes. Report median over seven runs."""
import statistics
import subprocess
import sys
from pathlib import Path

prompts = Path(__file__).with_name('prompts.txt').read_text().strip() + '\n'
rows = []
for _ in range(7):
    cmd = sys.argv[1:] + ['--batch', '3', '--page', '4', '--pages', '24']
    lines = subprocess.check_output(cmd, input=prompts, text=True, timeout=90).splitlines()
    records = [dict(t.split('=', 1) for t in line.split()) for line in lines]
    summary = records.pop()
    if [r['text'] for r in records] != ['qwen', 'pihckcor', 'LINUX', 'llama', 'cba', 'TENSOR']:
        raise ValueError(lines)
    rows.append([statistics.median(float(r[k]) for r in records) for k in ('ttft_ms', 'tpot_ms')]
                + [float(summary[k]) for k in ('output_tok_s', 'rss_peak_kib', 'total_ms')])
print(summary['backend'], 'ttft_ms tpot_ms output_tok_s rss_peak_kib total_ms',
      *[round(statistics.median(col), 4) for col in zip(*rows)])

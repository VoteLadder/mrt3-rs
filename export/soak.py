"""Run the native paced WAV loop, record resource use outside audio callbacks."""
import argparse
import csv
import json
import os
from pathlib import Path
import re
import subprocess as sp
import time
import psutil


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--engine', default='engines/hybrid')
    ap.add_argument('--seconds', type=int, default=600)
    ap.add_argument('--rotate', type=int, default=60)
    ap.add_argument('--out', required=True, type=Path)
    args = ap.parse_args()
    path = args.out
    path.mkdir(exist_ok=False, parents=True)
    gpu = os.environ['CUDA_VISIBLE_DEVICES']
    assert gpu and ',' not in gpu
    argv = ['target/release/mrt3', '--engine', args.engine, '--loopback', 'tests/fixtures/input_10s.wav', '--benchmark', '--seconds', str(args.seconds), '--rotate', str(args.rotate), '--trace', str(path/'frames.csv')]
    start = time.monotonic()
    with (path/'stdout.txt').open('x') as log, (path/'resources.csv').open('x') as f:
        rows = csv.writer(f)
        rows.writerow(['elapsed_s','rss_mib','vram_process_mib'])
        with sp.Popen(argv, stdin=sp.DEVNULL, stdout=log, stderr=sp.STDOUT) as proc:
            monitor = psutil.Process(proc.pid)
            try:
                while proc.poll() is None:
                    try:
                        rss = monitor.memory_info().rss/2**20
                        data = sp.check_output(['nvidia-smi','-i', gpu, '--query-compute-apps=pid,used_memory','--format=csv,noheader,nounits'], text=True, timeout=4)
                        usage = {int(a):int(b) for a,b in csv.reader(data.splitlines()) if a.strip().isdigit() and b.strip().isdigit()}
                        rows.writerow([round(time.monotonic()-start,3),round(rss,2),usage.get(proc.pid,'')]);f.flush()
                        proc.wait(timeout=5)
                    except sp.TimeoutExpired:
                        continue
                    except psutil.NoSuchProcess:
                        break
            finally:
                if proc.poll() is None: proc.terminate()
                proc.wait(timeout=20)
    text = (path/'stdout.txt').read_text();print(text[-750:])
    if proc.returncode: raise SystemExit(proc.returncode)
    metrics: dict = {k:float(v) for k,v in re.findall(r'\b([\w]+)=([0-9.]+)', text)}
    with (path/'resources.csv').open() as f:
        samples=[r for r in csv.DictReader(f) if float(r['elapsed_s'])>=30 and r['vram_process_mib']]
    for field in ['rss_mib','vram_process_mib']:
        values=[float(r[field]) for r in samples]
        if values: metrics[field]={'first':values[0],'last':values[-1],'min':min(values),'max':max(values)}
    metrics.update(argv=argv,monitor_samples_after_30s=len(samples))
    print(json.dumps(metrics,indent=2));(path/'summary.json').write_text(json.dumps(metrics,indent=2)+'\n')
    if metrics['dropped_frames'] or metrics['underruns'] or metrics['device_errors'] or metrics['RTF']>=1 or metrics['frames']<args.seconds*25-3 or metrics['prompt_updates']<(args.seconds-1)//args.rotate: raise SystemExit('streaming check failed')

if __name__=='__main__':main()

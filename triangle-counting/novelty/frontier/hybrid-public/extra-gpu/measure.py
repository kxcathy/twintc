"""Collect and audit three host-CSR ToT configurations including failures."""
import argparse
import csv
import io
import os
from pathlib import Path
import random
import re
import statistics
import subprocess
import tarfile


def parse_native(output):
    return [(int(r), int(a), float(ms)) for r,a,ms in re.findall(
        r'^QUERY (\d+) (\d+) ([\d.]+)$', output, re.M)]


def rows(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def measure(args, inputs):
    env = {**os.environ,'OMP_NUM_THREADS':'8','OMP_DYNAMIC':'false','OMP_PROC_BIND':'close',
           'OMP_PLACES':'{0},{2},{4},{6},{8},{10},{12},{14}'}
    with tarfile.open(args.out/'stdout.tar.gz','w:gz') as archive, (args.out/'trials.csv').open('w') as f, \
         (args.out/'processes.csv').open('w') as p:
        trials = csv.writer(f)
        trials.writerow(['graph','mode','process','round','triangles','ms'])
        procs = csv.writer(p)
        procs.writerow(['graph','mode','process','exit','complete_exact'])
        for proc in range(3):
            jobs = [(r,m) for r in inputs for m in args.modes]
            random.Random(37023 + proc).shuffle(jobs)
            for row, mode in jobs:
                g = row['graph']
                gold = int(row['triangles'])
                cmd = ['flock','/tmp/tc-novel-timing.lock','taskset','-c','0,2,4,6,8,10,12,14',
                       args.exe,args.data/(g+'.bin'),mode,str(gold),'3']
                run = subprocess.run(cmd,env=env,stdout=subprocess.PIPE,stderr=subprocess.STDOUT)
                entry = tarfile.TarInfo(f'{g}-{mode}-{proc}.txt')
                entry.size = len(run.stdout)
                archive.addfile(entry,io.BytesIO(run.stdout))
                samples = parse_native(run.stdout.decode())
                good = run.returncode == 0 and [r for r,_,_ in samples] == list(range(4)) and \
                       all(a==gold and ms>0 for _,a,ms in samples)
                for r,a,ms in samples:
                    trials.writerow([g,mode,proc,r,a,ms])
                procs.writerow([g,mode,proc,run.returncode,int(good)])
                f.flush()
                p.flush()


def audit(args, inputs):
    gold = {r['graph']:int(r['triangles']) for r in inputs}
    modes = args.modes
    stored = {}
    for row in rows(args.out/'trials.csv'):
        key = (row['graph'],row['mode'],int(row['process']))
        stored.setdefault(key,[]).append((int(row['round']),int(row['triangles']),float(row['ms'])))
    calls = rows(args.out/'processes.csv')
    assert len(calls) == len(gold)*len(modes)*3
    expected = {(g,m,p) for g in gold for m in modes for p in range(3)}
    process_medians = {}
    with tarfile.open(args.out/'stdout.tar.gz') as logs:
        for row in calls:
            g,m,p = row['graph'],row['mode'],int(row['process'])
            expected.remove((g,m,p))
            data = parse_native(logs.extractfile(f'{g}-{m}-{p}.txt').read().decode())
            assert data == stored.get((g,m,p),[])
            valid = int(row['exit'])==0 and [r for r,_,_ in data]==list(range(4)) and \
                    all(a==gold[g] and ms>0 for _,a,ms in data)
            assert valid == bool(int(row['complete_exact']))
            if valid:
                process_medians.setdefault((g,m),[]).append(statistics.median(ms for r,_,ms in data if r))
    assert not expected
    headers = ['graph','mode','median_ms','min_ms','max_ms','p0_ms','p1_ms','p2_ms']
    exact = [[g,m,statistics.median(times),min(times),max(times),*times]
             for (g,m),times in sorted(process_medians.items()) if len(times)==3]
    for fname,records in [('configs',exact),('envelope',[min((r for r in exact if r[0]==g),key=lambda r:r[2])
                    for g in sorted({r[0] for r in exact})])]:
        with (args.out/(fname+'.csv')).open('w') as f:
            writer = csv.writer(f)
            writer.writerow(headers)
            writer.writerows(records)
    print(f'{len(calls)} native stdout records audited. {len(exact)} configurations exact in all processes.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--exe',default='/tmp/tc-hybrid-tot')
    parser.add_argument('--modes',nargs='+',default=['full','upper','host_upper'])
    parser.add_argument('--data',type=Path,required=True)
    parser.add_argument('--manifest',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--audit-only',action='store_true')
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True,parents=True)
    inputs = rows(args.manifest)
    if not args.audit_only:
        measure(args,inputs)
    audit(args,inputs)

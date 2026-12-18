"""Run the three frozen BTC-TC variants, preserving counts and original output."""
import argparse
import csv
import gzip
import os
from pathlib import Path
import random
import re
import subprocess

def main():
    p = argparse.ArgumentParser()
    p.add_argument("manifest", type=Path)
    p.add_argument("graphs", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--btc", default="/tmp/hyb-btc-build/btc")
    args = p.parse_args()
    inputs = list(csv.DictReader(args.manifest.open()))
    args.output.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, OMP_NUM_THREADS="8", OMP_PROC_BIND="close",
               OMP_PLACES="{0},{2},{4},{6},{8},{10},{12},{14}")
    with (args.output/"btc.csv").open("w") as f, gzip.open(args.output/"btc.log.gz","wt") as log:
        w=csv.writer(f)
        w.writerow(["graph","variant","process","round","triangles","ms"])
        for block in range(3):
            jobs=[(r,mode) for r in inputs for mode in ("lower","auto","off")]
            random.Random(8712+block).shuffle(jobs)
            for r,mode in jobs:
                name=r["graph"]
                run=subprocess.run(["flock","/tmp/tc-novel-timing.lock","taskset","-c",
                    "0,2,4,6,8,10,12,14",args.btc,args.graphs/(name+".bin"),mode],
                    stdout=subprocess.PIPE, stderr=subprocess.STDOUT,text=True,env=env)
                log.write(f"\n{name} {mode} block {block}\n"+run.stdout)
                log.flush()
                run.check_returncode()
                rows=re.findall(r"^RESULT,([a-z]+),(-?\d+),(\d+),([.\d]+)$",run.stdout,re.M)
                if [int(a[1]) for a in rows]!=[-1,0,1,2] or not all(
                        m==mode and int(count)==int(r["triangles"]) and float(ms)>0
                        for m,_,count,ms in rows):
                    raise RuntimeError(f"invalid output: {name}/{mode}/{block}")
                for m,i,count,ms in rows: w.writerow([name,m,block,i,count,ms])
                f.flush()
if __name__=="__main__": main()

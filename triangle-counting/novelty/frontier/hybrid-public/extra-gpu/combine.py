"""Collate only eligible, fully replicated public GPU configurations for the paper."""
import csv
from pathlib import Path

here=Path(__file__).resolve().parent
fields=['graph','method','median_ms','min_ms','max_ms','p0_ms','p1_ms','p2_ms']
with (here/'configs.csv').open('w') as out:
    writer=csv.DictWriter(out,fieldnames=fields)
    writer.writeheader()
    for family in ('tot','tribit'):
        with (here/(family+'-results')/'configs.csv').open() as f:
            for row in csv.DictReader(f):
                mode=row.pop('mode')
                row['method']=('tot_'+mode if family=='tot' else mode)
                writer.writerow(row)

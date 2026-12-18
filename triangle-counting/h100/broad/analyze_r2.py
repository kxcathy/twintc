"""Verify a desktop rerun of P15 and compare placement rules.

Run analyze_gpubuild.py and placement_rule.py on the desktop session first.
Usage: analyze_r2.py DESKTOP_SESSION H100_P15_SESSION
"""
import csv
import itertools
import math
import statistics
import sys
from collections import defaultdict
from pathlib import Path

session, p15 = map(Path, sys.argv[1:])
arms = (
    "native", "fast_quotient_cpu", "fast_quotient_gpu", "raw_gpu",
    "raw_gpu_pinned", "gpu_build", "gpu_build_pinned",
)


def manifest(directory):
    with (directory / "manifest.csv").open() as stream:
        rows = list(csv.reader(stream))
    gold = {graph: int(count) for graph, _, count in rows}
    assert len(rows) == len(gold) == 99
    return gold


def read(path):
    with path.open() as stream:
        return list(csv.DictReader(stream))


def median_of_blocks(blocks, value):
    return statistics.median(
        statistics.median(value(row) for row in block) for block in blocks.values()
    )


def geomean(values):
    return math.exp(statistics.mean(map(math.log, values)))


gold = manifest(session)
assert gold == manifest(p15)
failures = session / "failures.txt"
assert not failures.exists() or not failures.stat().st_size
expected = set(itertools.product(gold, arms, range(1, 8), range(3)))
groups = defaultdict(lambda: defaultdict(list))
for row in read(session / "raw.csv"):
    graph, arm = row["graph"], row["arm"]
    block, rep = int(row["block"]), int(row["rep"])
    expected.remove((graph, arm, block, rep))
    assert int(row["triangles"]) == gold[graph] and int(row["threads"]) == 8
    assert math.isfinite(float(row["ms"])) and float(row["ms"]) > 0
    groups[graph, arm][block].append(row)
assert not expected
print("Verified all 14553 rows, including reference count 0 for Spielman_k200.")

shape = {r["graph"]: r for r in read(session / "analysis/per_graph.csv")}
assert set(shape) == set(gold)

def f(row, key):
    return float(row[key])


def med(graph, arm, key, trials=groups):
    return median_of_blocks(trials[graph, arm], lambda row: f(row, key))


def calibrated_rates(graph, trials):
    host, device = "fast_quotient_gpu", "gpu_build_pinned"
    csr = med(graph, device, "bytes", trials)
    packed = med(graph, host, "bytes", trials)
    ratio = f(shape[graph], "e_q/m")
    return (
        csr / med(graph, host, "build_ms", trials) / 1e6,
        csr / med(graph, device, "build_ms", trials) / 1e6,
        csr / med(graph, device, "upload_ms", trials) / 1e6,
        packed / med(graph, host, "upload_ms", trials) / 1e6,
        packed / csr / ratio,
    )


cohort = [g for g, r in shape.items() if r["set"] == "cohort"]
holdout = [g for g, r in shape.items() if r["set"] == "A"]
assert len(cohort) == 10 and len(holdout) == 70
reference_groups = defaultdict(lambda: defaultdict(list))
for row in read(p15 / "main/raw.csv"):
    reference_groups[row["graph"], row["arm"]][int(row["block"])].append(row)
rates = {
    platform: {g: calibrated_rates(g, trials) for g in cohort}
    for platform, trials in (("desktop", groups), ("H100", reference_groups))
}
host_build, device_build, scalar_upload, quotient_upload, payload_factor = (
    statistics.median(values) for values in zip(*rates["desktop"].values())
)
# Host preprocessing cost per input byte is 1/host_build plus the packed
# payload ratio / quotient_upload. Device preprocessing reads the entire
# input across the link, then builds. Convert the payload crossover to e_q/m.
phase_threshold = (
    1 / device_build + 1 / scalar_upload - 1 / host_build
) * quotient_upload / payload_factor

print(f"Training median effective rates (GB/s): host build {host_build:.2f}, "
      f"device build {device_build:.2f}, scalar upload {scalar_upload:.2f}, "
      f"quotient upload stage {quotient_upload:.2f}")
print(f"Training median payload/CSR to e_q/m factor: {payload_factor:.3f}")
with (session / "analysis/calibration.csv").open("w") as stream:
    writer = csv.writer(stream)
    writer.writerow(["platform", "graph", "host_build_input_gb_s", "device_build_input_gb_s",
                     "scalar_upload_gb_s", "quotient_upload_stage_gb_s", "payload_ratio_factor"])
    for platform, rows in rates.items():
        for graph, values in rows.items():
            writer.writerow([platform, graph, *values])

def measure(graphs, threshold, phase_only=False):
    hits = 0
    ratios = []
    device_faster = 0
    for g in graphs:
        if phase_only:
            host = med(g, "fast_quotient_gpu", "build_ms") + med(g, "fast_quotient_gpu", "upload_ms")
            device = med(g, "gpu_build_pinned", "build_ms") + med(g, "gpu_build_pinned", "upload_ms")
        else:
            host = min(med(g, a, "ms") for a in ("fast_quotient_cpu", "fast_quotient_gpu"))
            device = med(g, "gpu_build_pinned", "ms")
        best = min(host, device)
        chosen = device if f(shape[g], "e_q/m") >= threshold else host
        hits += chosen == best
        device_faster += device < host
        ratios.append(chosen / best)
    return hits, geomean(ratios), device_faster


placement = dict((r["quantity"], r["value"]) for r in read(session / "analysis/placement_rule.csv"))
fit = float(placement["fitted threshold"])
rules = (
    ("published H100", 0.08),
    ("desktop refit", fit),
    ("calibration phase model", phase_threshold),
    ("always host", math.inf),
    ("always device", -math.inf),
)
with (session / "analysis/portability.csv").open("w") as stream:
    writer = csv.writer(stream)
    writer.writerow(["metric", "rule", "threshold", "heldout_right", "heldout_total",
                     "geomean_regret", "device_faster"])
    for name, threshold in rules:
        for metric in ("placement end to end", "build plus upload stages"):
            hits, regret, device_faster = measure(holdout, threshold, metric != "placement end to end")
            writer.writerow([metric, name, threshold, hits, 70, f"{regret:.5f}", device_faster])
            print(f"{metric} | {name} ({threshold:.5g}): {hits}/70, {regret:.3f}x regret")

with (session / "analysis/block_drift.csv").open("w") as stream:
    writer = csv.writer(stream)
    writer.writerow(["arm", "block", "geomean_over_graph_session_medians"])
    for arm in arms:
        for block in range(1, 8):
            ratios = [
                statistics.median(f(row, "ms") for row in groups[g, arm][block]) / med(g, arm, "ms")
                for g in gold
            ]
            writer.writerow([arm, block, f"{geomean(ratios):.4f}"])

#!/usr/bin/env bash
# Login node, not billed: download the 91 broad-set matrices (A + B) into $TC_WORK/p18-broad for P18.
# Archives already under p17-large or $inputs are linked, not downloaded again (about 1-2 GB new).
# The ten cohort matrices are reused from $TC_WORK/p17-cohort (P17). Run from nano5/: bash p18-prep.sh
source "$(dirname "$0")/env.sh"
dir=$TC_WORK/p18-broad; mkdir -p "$dir"
for n in $(grep -v '^#' "$h100_dir/broad/matrices.txt" | sed 's@.*/@@'); do
  for src in "$TC_WORK/p17-large" "$inputs"; do
    for ext in tar.gz sg; do
      [[ -e $dir/$n.$ext || ! -s $src/$n.$ext ]] || ln -s "$(readlink -f "$src/$n.$ext")" "$dir/$n.$ext"
    done
  done
done
TC_REF=broad/inputs.csv TC_LIST=broad/matrices.txt python3 "$nano5_dir/inputs.py" fetch "$dir" | tail -1
echo "$dir: $(ls "$dir"/*.tar.gz | wc -l) archives (expect 91), $(du -shL "$dir" | cut -f1)"
[[ -s $TC_WORK/p17-cohort/manifest.csv ]] && echo "cohort: $(wc -l < "$TC_WORK/p17-cohort/manifest.csv") graphs (expect 10)" \
  || echo "p17-cohort/manifest.csv missing: run p17-prep.sh first"
df -h "$TC_WORK" | tail -1
echo "P18 inputs ready: sbatch -A \"\$TC_ACCOUNT\" -p normal2 p18-h200.sbatch"

#!/usr/bin/env bash
# Login node, not billed: download the P17 inputs into two dedicated directories and check them.
#   p17-cohort: the ten compressible evaluation matrices (baselines/cohort10.txt, gold from inputs.csv)
#   p17-large:  the 30 other set-A matrices with m >= 4M (broad/matrices-A-large.txt)
# Archives or .sg files already under $inputs are linked, not downloaded again. Conversion to .sg
# runs inside the P17 job (Nano5 forbids compute on login nodes). Run from nano5/: bash p17-prep.sh
source "$(dirname "$0")/env.sh"
fetch() {  # fetch DIR TC_REF TC_LIST
  local dir=$1; mkdir -p "$dir"
  for n in $(grep -v '^#' "$h100_dir/$3" | sed 's@.*/@@'); do
    for ext in tar.gz sg; do
      [[ -e $dir/$n.$ext || ! -s $inputs/$n.$ext ]] || ln -s "$inputs/$n.$ext" "$dir/$n.$ext"
    done
  done
  TC_REF=$2 TC_LIST=$3 python3 "$nano5_dir/inputs.py" fetch "$dir" | tail -1
  echo "$dir: $(ls "$dir"/*.tar.gz | wc -l) archives, $(du -shL "$dir" | cut -f1)"
}
fetch "$TC_WORK/p17-cohort" inputs.csv baselines/cohort10.txt
fetch "$TC_WORK/p17-large" broad/inputs.csv broad/matrices-A-large.txt
df -h "$TC_WORK" | tail -1
echo "P17 inputs ready: submit p17-followup.sbatch"

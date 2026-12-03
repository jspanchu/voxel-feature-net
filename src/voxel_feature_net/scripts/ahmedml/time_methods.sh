#!/usr/bin/env bash
# Times the net, the baseline and the native-mesh labels with
# voxel-feature-net-infer on every scored test run of the AhmedML split.
#
# Each run's mesh is downloaded from Hugging Face (jspanchu/ahmedml) into DATA
# while the previous run computes, then deleted. Writes one
# run<N>_<method>.log per run and method into LOGS, and renders the rear view
# there; the runs in SHOW render all views into out/ for
# `results.py views`. Summarize the logs with `results.py timing`.
#
# Usage, from the repository root:
#   src/voxel_feature_net/scripts/ahmedml/time_methods.sh \
#       [checkpoint] [data dir] [log dir]
set -u
CKPT=${1:-runs/hp_b8_w1_s250/best.pt}
DATA=${2:-/data2/voxel-feature-net-data/ahmedML/timing}
LOGS=${3:-out/timing}
SHOW=${SHOW:-"492 463 186 318"}
mkdir -p "$DATA" "$LOGS"
RUNS=$(awk -F, '($5=="test_interp"||$5=="test_extrap") && $6=="True"{print $1}' \
    configs/splits/ahmedml_v1.csv)
fetch() {
    [ -f "$DATA/run_$1/volume_$1.vtu" ] && return
    .venv/bin/hf download jspanchu/ahmedml run_$1/volume_$1.vtu \
        run_$1/ahmed_$1.stl --repo-type dataset --local-dir "$DATA" \
        > /dev/null 2>&1
}
arr=($RUNS)
n=${#arr[@]}
fetch "${arr[0]}"
for i in "${!arr[@]}"; do
    r=${arr[$i]}
    pf=
    if [ $((i + 1)) -lt "$n" ]; then
        fetch "${arr[$((i + 1))]}" &
        pf=$!
    fi
    views="rear"
    dst=$LOGS
    if [[ " $SHOW " == *" $r "* ]]; then
        views="side top rear"
        dst=out
    fi
    for m in net baseline labels; do
        extra=""
        [ "$m" = net ] && extra="--checkpoint $CKPT"
        # /usr/bin/time -v adds wall time and peak memory to the log
        /usr/bin/time -v .venv/bin/voxel-feature-net-infer \
            "$DATA/run_$r/volume_$r.vtu" --body "$DATA/run_$r/ahmed_$r.stl" \
            --dataset configs/datasets/ahmedml.yaml \
            --contract configs/contract_v1.yaml \
            --rules configs/label_rules_v1.yaml \
            --views $views --method $m $extra \
            --out "$dst/run${r}_$m" > "$LOGS/run${r}_$m.log" 2>&1
    done
    echo "$(date +%T) $((i + 1))/$n run $r done"
    [ -n "$pf" ] && wait "$pf"
    rm -rf "${DATA:?}/run_$r"
done
echo "all $n runs done"

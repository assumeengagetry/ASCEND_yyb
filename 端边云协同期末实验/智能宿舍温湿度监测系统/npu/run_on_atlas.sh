#!/usr/bin/env bash
set -euo pipefail
if [ "$#" -lt 2 ] || [ "$#" -gt 4 ]; then
    echo "Usage: run_on_atlas.sh READINGS.csv OUTPUT_DIR [1|256] [REPEATS]" >&2
    exit 2
fi
script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
input_csv=$1
output_dir=$2
batch=${3:-1}
repeats=${4:-1}
case $batch in
    1|256) ;;
    *) echo "Supported batches are 1 and 256" >&2; exit 2 ;;
esac

cann_dir=${CANN:-/usr/local/Ascend/ascend-toolkit/latest}
export LD_LIBRARY_PATH="$cann_dir/runtime/lib64:$cann_dir/lib64:/usr/local/Ascend/driver/lib64/common:/usr/local/Ascend/driver/lib64/driver${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export PYTHONDONTWRITEBYTECODE=1
make -C "$script_dir"
python3 "$script_dir/model_and_data.py" "$input_csv" "$output_dir" \
    --input-only --batch-size "$batch" --max-gap-seconds "${MAX_GAP_SECONDS:-30}"
"$script_dir/acl_filter" "$script_dir/models/dorm_filter_b$batch.om" \
    "$output_dir/input.bin" "$output_dir/reference.bin" "$output_dir/measurements.csv" \
    "$repeats" "$output_dir/npu_output.bin" | tee "$output_dir/summary.txt"
python3 "$script_dir/export_features.py" "$input_csv" "$output_dir/manifest.json" \
    "$output_dir/npu_output.bin" "$output_dir/features.csv"

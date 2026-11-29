#!/usr/bin/env bash
set -euo pipefail
if [ "$#" -ne 2 ]; then
    echo "Usage: atc_compile.sh MODEL.onnx OM_OUTPUT_PREFIX" >&2
    exit 2
fi
cann_dir=${CANN:-/usr/local/Ascend/ascend-toolkit/latest}
cann_python=${CANN_PYTHON:-/usr/local/python3.7.5}
export PATH="$cann_python/bin:$cann_dir/bin:$cann_dir/compiler/ccec_compiler/bin:$cann_dir/compiler/tikcc_compiler/bin:$PATH"
export LD_LIBRARY_PATH="$cann_python/lib:$cann_dir/lib64:$cann_dir/runtime/lib64:/usr/local/Ascend/driver/lib64/common:/usr/local/Ascend/driver/lib64/driver${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export PYTHONPATH="$cann_dir/python/site-packages:$cann_dir/opp/op_impl/built-in/ai_core/tbe${PYTHONPATH:+:$PYTHONPATH}"
export ASCEND_OPP_PATH="$cann_dir/opp" ASCEND_AICPU_PATH="$cann_dir"
exec atc --framework=5 --model="$1" --output="$2" --soc_version=Ascend310 --input_format=NCHW

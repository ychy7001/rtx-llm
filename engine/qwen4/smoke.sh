#!/usr/bin/env bash
set -euo pipefail
cd /app
python /inputs/verify.py
python qwen3.8/xgrammar/check.py
for check in json_response_backend spec_adapt add_vision lm_head_screen_tp host_alloc \
    unique_items per_group_offload head_block marlin_moe_scales; do
    python "qwen4/bench/test_${check}.py"
done
nvcc --help | grep -- --compress-mode
if message=$(MODE=mtp K=abc MODEL=/none bash qwen4/serve.sh 2>&1); then
    echo "bad K was accepted" >&2
    exit 1
else
    status=$?
    printf '%s\n' "$message"
    [[ $status == 2 && $message == *"K=abc: K is"* ]]
fi
bash qwen4/bench/test_docker_entrypoint.sh

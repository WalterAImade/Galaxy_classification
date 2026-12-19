#!/bin/bash
# Uses the GPUs freed by the finished variants to train the last folds of the variants still running (run_folds8.sh).
# GPU 2, after 'color': fold 5 of dinov3_all_data, then of pe_core_all_data, then of eva02_all_data;
# GPU 1, after the notebook of dinov3_all_data: fold 4 of eva02_all_data.
cd "$(dirname "$0")/.."   # the project root
running() { pgrep -f "nbconvert.*WalterNet8_$1_executed" > /dev/null; }
gpu2() {
    while running color; do sleep 30; done
    bash scripts/run_folds8.sh dinov3_all_data 2 5
    bash scripts/run_folds8.sh pe_core_all_data 2 5
    bash scripts/run_folds8.sh eva02_all_data 2 5
}
gpu1() {
    sleep 120
    while running dinov3_all_data; do sleep 30; done
    bash scripts/run_folds8.sh eva02_all_data 1 4
}
gpu2 &
gpu1 &
wait

#!/bin/bash
# After WalterNet 9 (DINOv3-L), trains the two variants without the teacher, dinov3_nopl and convnext_nopl: their 10 folds
# form a queue, from which each GPU takes the next fold as soon as it is free (run_folds9.sh); then the whole notebook
# of each variant runs once, loads its 5 folds and writes the submissions.
# Usage (inside tmux):   bash scripts/run_nopl9.sh
set -uo pipefail
cd "$(dirname "$0")/.."   # the project root
GPUS=$(nvidia-smi -L | wc -l)
export THREADS=${THREADS:-8}

echo "$(date +%H:%M) waiting for WalterNet 9 to finish" >> console_w9.txt
until grep -q -E "notebook (done|FAILED)" console_w9.txt; do sleep 30; done
python -c "
import timm
for name in ('vit_base_patch16_dinov3.lvd1689m', 'convnext_small.fb_in22k_ft_in1k_384'):
    timm.create_model(name, pretrained=True)
print('weights ready')"

# The queue, one 'variant fold' per line, the two variants alternated
: > queue_nopl.txt
for fold in 1 2 3 4 5; do printf '%s %s\n' dinov3_nopl $fold convnext_nopl $fold >> queue_nopl.txt; done
next_job() { flock queue_nopl.lock bash -c 'j=$(head -n 1 queue_nopl.txt); [ -n "$j" ] && sed -i 1d queue_nopl.txt; echo "$j"'; }
for ((g = 0; g < GPUS; g++)); do
    ( while j=$(next_job) && [ -n "$j" ]; do set -- $j; bash scripts/run_folds9.sh "$1" "$g" "$2" || true; done ) &
    sleep 20
done
wait
echo "$(date +%H:%M) no-teacher folds trained" >> console_w9.txt

# The whole notebook of each variant, in parallel on GPUs 0 and 1
run_notebook() {
    local variant=$1 gpu=$2
    python - "$variant" <<'EOF'
import json, sys
variant = sys.argv[1]
nb = json.load(open('notebooks/WalterNet9.ipynb'))
for cell in nb['cells']:
    source = ''.join(cell['source'])
    if cell['cell_type'] == 'code' and "VARIANT = 'dinov3_large_all_data'\n" in source:
        cell['source'] = source.replace("VARIANT = 'dinov3_large_all_data'\n", f"VARIANT = '{variant}'\n", 1)
        break
json.dump(nb, open(f'notebooks/WalterNet9_{variant}.ipynb', 'w'), indent=1)
EOF
    (cd notebooks && CUDA_VISIBLE_DEVICES=$gpu OMP_NUM_THREADS=$THREADS MKL_NUM_THREADS=$THREADS jupyter nbconvert --to notebook \
        --execute "WalterNet9_${variant}.ipynb" --output "WalterNet9_${variant}_executed.ipynb" --ExecutePreprocessor.timeout=-1 \
        --ExecutePreprocessor.kernel_name=python3 > "../run_WalterNet9_${variant}.log" 2>&1) \
        && echo "$(date +%H:%M) $variant notebook done" >> console_w9.txt \
        || echo "$(date +%H:%M) $variant notebook FAILED" >> console_w9.txt
}
run_notebook dinov3_nopl 0 &
sleep 20
run_notebook convnext_nopl 1 &
wait
echo "$(date +%H:%M) no-teacher variants finished" >> console_w9.txt

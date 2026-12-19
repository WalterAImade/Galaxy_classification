#!/bin/bash
# Trains dinov3_large_nopl (DINOv3 ViT-L on the labelled images only, without the teacher): its 4 networks in parallel,
# one per GPU (run_folds9.sh), then the whole notebook once on GPU 0, which loads them and writes the submissions.
# Usage (inside tmux):   bash scripts/run_lnopl9.sh
set -uo pipefail
cd "$(dirname "$0")/.."   # the project root
VARIANT=dinov3_large_nopl
export THREADS=${THREADS:-8}
for n in 1 2 3 4; do
    ( bash scripts/run_folds9.sh "$VARIANT" "$((n - 1))" "$n" || true ) &
    sleep 30
done
wait
python - "$VARIANT" <<'EOF'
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
(cd notebooks && CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=$THREADS MKL_NUM_THREADS=$THREADS jupyter nbconvert --to notebook \
    --execute "WalterNet9_${VARIANT}.ipynb" --output "WalterNet9_${VARIANT}_executed.ipynb" --ExecutePreprocessor.timeout=-1 \
    --ExecutePreprocessor.kernel_name=python3 > "../run_WalterNet9_${VARIANT}.log" 2>&1) \
    && echo "$(date +%H:%M) $VARIANT notebook done" >> console_w9.txt \
    || echo "$(date +%H:%M) $VARIANT notebook FAILED" >> console_w9.txt

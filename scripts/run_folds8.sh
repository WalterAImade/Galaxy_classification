#!/bin/bash
# Trains some folds of a variant of WalterNet 8 on one GPU, beside the notebook of that variant that is already running:
# each fold is saved as soon as it is trained, and the running notebook loads the saved folds instead of training them.
# Choose folds that the running notebook will not reach before they are saved, or the fold is trained twice.
# Usage (inside tmux):   bash scripts/run_folds8.sh <variant> <gpu> <fold> [<fold> ...]      (folds counted from 1)
set -euo pipefail
cd "$(dirname "$0")/.."   # the project root
VARIANT=$1 GPU=$2; shift 2
FOLDS="$*"
python - "$VARIANT" "$FOLDS" <<'EOF'
import json, sys
variant, folds = sys.argv[1], [int(f) - 1 for f in sys.argv[2].split()]
nb = json.load(open(f'notebooks/WalterNet8_{variant}.ipynb'))
for i, cell in enumerate(nb['cells']):
    source = ''.join(cell['source'])
    if cell['cell_type'] == 'code' and 'for fold in range(K):' in source and 'train_on_fold(fold)' in source:
        cell['source'] = (f"# Only the folds {[f + 1 for f in folds]}, trained beside the running notebook of this variant\n"
                          f"for fold in {folds}:\n"
                          f"    print(f'Fold {{fold + 1}}/{{K}}')\n"
                          f"    train_on_fold(fold)\n")
        nb['cells'] = nb['cells'][:i + 1]
        break
else:
    raise SystemExit('the loop over the folds was not found')
json.dump(nb, open(f'notebooks/WalterNet8_{variant}_folds.ipynb', 'w'), indent=1)
EOF
echo "$(date +%H:%M) GPU $GPU: $VARIANT folds $FOLDS started" >> console_w8.txt
cd notebooks
if CUDA_VISIBLE_DEVICES=$GPU OMP_NUM_THREADS=7 MKL_NUM_THREADS=7 jupyter nbconvert --to notebook --execute \
        "WalterNet8_${VARIANT}_folds.ipynb" --output "WalterNet8_${VARIANT}_folds_executed.ipynb" \
        --ExecutePreprocessor.timeout=-1 --ExecutePreprocessor.kernel_name=python3 \
        > "../run_WalterNet8_${VARIANT}_folds.log" 2>&1; then
    echo "$(date +%H:%M) GPU $GPU: $VARIANT folds $FOLDS done" >> ../console_w8.txt
else
    echo "$(date +%H:%M) GPU $GPU: $VARIANT folds $FOLDS FAILED, see run_WalterNet8_${VARIANT}_folds.log" >> ../console_w8.txt
fi

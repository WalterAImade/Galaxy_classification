#!/bin/bash
# Trains some folds (networks) of a variant of WalterNet 9 on one GPU; each fold is saved as soon as it is trained,
# and the whole notebook, run afterwards, loads the saved folds instead of training them.
# An EVA-02 or DINOv3 kernel sometimes dies right at startup: the folds are then tried once more.
# Usage (inside tmux):   bash scripts/run_folds9.sh <variant> <gpu> <fold> [<fold> ...]      (folds counted from 1)
set -euo pipefail
cd "$(dirname "$0")/.."   # the project root
VARIANT=$1 GPU=$2; shift 2
FOLDS="$*"
TAG="${VARIANT}_folds_${FOLDS// /_}"
python - "$VARIANT" "$FOLDS" "$TAG" <<'EOF'
import json, sys
variant, folds, tag = sys.argv[1], [int(f) - 1 for f in sys.argv[2].split()], sys.argv[3]
nb = json.load(open('notebooks/WalterNet9.ipynb'))
for i, cell in enumerate(nb['cells']):
    source = ''.join(cell['source'])
    if cell['cell_type'] == 'code' and "VARIANT = 'dinov3_large_all_data'\n" in source:
        cell['source'] = source.replace("VARIANT = 'dinov3_large_all_data'\n", f"VARIANT = '{variant}'\n", 1)
    if cell['cell_type'] == 'code' and 'train_on_fold(fold)' in source and 'for fold in range(N_NETWORKS):' in source:
        cell['source'] = (f"# Only the folds {[f + 1 for f in folds]}, trained beside the other GPUs\n"
                          f"for fold in {folds}:\n"
                          f"    print(f'Fold {{fold + 1}}/{{K}}')\n"
                          f"    train_on_fold(fold)\n")
        nb['cells'] = nb['cells'][:i + 1]
        break
else:
    raise SystemExit('the loop over the networks was not found')
json.dump(nb, open(f'notebooks/WalterNet9_{tag}.ipynb', 'w'), indent=1)
EOF
THREADS=${THREADS:-6}
for attempt in 1 2; do
    echo "$(date +%H:%M) GPU $GPU: $VARIANT folds $FOLDS started (attempt $attempt)" >> console_w9.txt
    if (cd notebooks && CUDA_VISIBLE_DEVICES=$GPU OMP_NUM_THREADS=$THREADS MKL_NUM_THREADS=$THREADS jupyter nbconvert \
            --to notebook --execute "WalterNet9_${TAG}.ipynb" --output "WalterNet9_${TAG}_executed.ipynb" \
            --ExecutePreprocessor.timeout=-1 --ExecutePreprocessor.kernel_name=python3 \
            > "../run_WalterNet9_${TAG}.log" 2>&1); then
        echo "$(date +%H:%M) GPU $GPU: $VARIANT folds $FOLDS done" >> console_w9.txt
        exit 0
    fi
    echo "$(date +%H:%M) GPU $GPU: $VARIANT folds $FOLDS FAILED (attempt $attempt), see run_WalterNet9_${TAG}.log" >> console_w9.txt
    cp "run_WalterNet9_${TAG}.log" "run_WalterNet9_${TAG}_failed${attempt}.log"
done
exit 1

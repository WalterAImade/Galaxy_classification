#!/bin/bash
# Runs one variant of WalterNet8.ipynb on one GPU, outside the queue of run_walternet8.sh.
# Usage (inside tmux):   bash scripts/run_one8.sh <variant> <gpu>
set -euo pipefail
cd "$(dirname "$0")/.."   # the project root
VARIANT=$1 GPU=$2
python - "$VARIANT" <<'EOF'
import json, sys
variant = sys.argv[1]
nb = json.load(open('notebooks/WalterNet8.ipynb'))
for cell in nb['cells']:
    source = ''.join(cell['source'])
    if cell['cell_type'] == 'code' and "VARIANT = 'base'\n" in source:
        assert f"'{variant}': dict(" in source, f'{variant} is not a variant of the notebook'
        cell['source'] = source.replace("VARIANT = 'base'\n", f"VARIANT = '{variant}'\n", 1)
        break
json.dump(nb, open(f'notebooks/WalterNet8_{variant}.ipynb', 'w'), indent=1)
EOF
echo "$(date +%H:%M) GPU $GPU: $VARIANT started" >> console_w8.txt
cd notebooks
if CUDA_VISIBLE_DEVICES=$GPU OMP_NUM_THREADS=7 MKL_NUM_THREADS=7 jupyter nbconvert --to notebook --execute \
        "WalterNet8_${VARIANT}.ipynb" --output "WalterNet8_${VARIANT}_executed.ipynb" --ExecutePreprocessor.timeout=-1 \
        --ExecutePreprocessor.kernel_name=python3 > "../run_WalterNet8_${VARIANT}.log" 2>&1; then
    echo "$(date +%H:%M) GPU $GPU: $VARIANT done" >> ../console_w8.txt
else
    echo "$(date +%H:%M) GPU $GPU: $VARIANT FAILED, see run_WalterNet8_${VARIANT}.log" >> ../console_w8.txt
fi

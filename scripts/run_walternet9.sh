#!/bin/bash
# Runs WalterNet9.ipynb (DINOv3 ViT-L trained on all the labelled images) on a rented machine with 4 GPUs (vast.ai):
# each GPU trains one network (one fold of the notebook, run_folds9.sh), then the whole notebook runs once on GPU 0,
# loads the 4 saved networks and writes the submissions.
# The Kaggle API token is read from standard input, used from memory to download the two datasets, and never written
# to disk; the outputs of the teacher (results_WalterNet8_ensemble/, or results_WalterNet9_Lnopl_teacher/ for
# dinov3_large_selftrain) are uploaded beforehand with the notebook.
# Usage (inside tmux):   printf '%s\n' "$KAGGLE_TOKEN" | bash scripts/run_walternet9.sh
#                        printf '%s\n' "$KAGGLE_TOKEN" | VARIANT=dinov3_large_selftrain bash scripts/run_walternet9.sh
set -euo pipefail
cd "$(dirname "$0")/.."   # the project root
VARIANT=${VARIANT:-dinov3_large_all_data}
NETWORKS=4
read -r KAGGLE_API_TOKEN; export KAGGLE_API_TOKEN

GPUS=$(nvidia-smi -L | wc -l)
echo "== $GPUS GPUs, $(nproc) processors visible, $(free -g | awk '/Mem:/ {print $2}') GB of memory, $(df -h . | awk 'NR==2 {print $4}') free disk"
python -c "import torch; torch.ones(1).cuda(); print('GPU OK:', torch.cuda.get_device_name(0), torch.__version__)"

echo "== Libraries and pre-trained weights"
pip install -q timm torchinfo nbconvert ipykernel scikit-learn pandas seaborn matplotlib kaggle 2>&1 | grep -v "Running pip as" || true
python -c "import timm; timm.create_model('vit_large_patch16_dinov3.lvd1689m', pretrained=True); print('weights ready')"

echo "== Data from Kaggle"
mkdir -p dl datasets csv_files
[ -d datasets/test ] || kaggle datasets download -d giulianolivi1/spaghetti-test -p dl --unzip -q
[ -d datasets/train_final ] || kaggle datasets download -d giulianolivi1/train-final -p dl --unzip -q
unset KAGGLE_API_TOKEN
[ -d dl/datasets/test ] && mv dl/datasets/test datasets/
[ -d dl/datasets/train_final ] && mv dl/datasets/train_final datasets/
for f in train_final.csv sample_submission.csv; do [ -f csv_files/$f ] || cp dl/csv_files/$f csv_files/; done
rm -rf dl
echo "train $(ls datasets/train_final | wc -l), test $(ls datasets/test | wc -l), teacher packages: $(ls -d results_*_ensemble results_*_teacher 2>/dev/null | tr '\n' ' ')"

# The container may use far fewer processors than it sees: a few threads per network, or they stall each other
QUOTA=$(awk '{ if ($1 != "max") print int($1 / $2) }' /sys/fs/cgroup/cpu.max 2>/dev/null || true)
[ -z "$QUOTA" ] && QUOTA=$(python -c "import os; print(len(os.sched_getaffinity(0)))")
export THREADS=$(( QUOTA / (GPUS * 2) )); [ "$THREADS" -lt 2 ] && THREADS=2; [ "$THREADS" -gt 8 ] && THREADS=8
echo "== $THREADS threads per network"

echo "== $NETWORKS networks, one per GPU"
for ((n = 1; n <= NETWORKS; n++)); do
    gpu=$(( (n - 1) % GPUS ))
    ( bash scripts/run_folds9.sh "$VARIANT" "$gpu" "$n" || true ) &
    sleep 30   # the networks do not load the data all at the same moment
done
wait
echo "$(date +%H:%M) all networks trained" >> console_w9.txt

echo "== The whole notebook on GPU 0: loads the networks, writes the submissions"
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
cd notebooks
CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=$THREADS MKL_NUM_THREADS=$THREADS jupyter nbconvert --to notebook --execute \
    "WalterNet9_${VARIANT}.ipynb" --output "WalterNet9_${VARIANT}_executed.ipynb" --ExecutePreprocessor.timeout=-1 \
    --ExecutePreprocessor.kernel_name=python3 > "../run_WalterNet9_${VARIANT}.log" 2>&1 \
    && echo "$(date +%H:%M) notebook done" >> ../console_w9.txt || echo "$(date +%H:%M) notebook FAILED" >> ../console_w9.txt
cd ..
ls -la submission_WalterNet9_*.csv test_probabilities_WalterNet9_*.npy models/WalterNet9_${VARIANT}/

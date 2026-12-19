#!/bin/bash
# Runs the variants of WalterNet8.ipynb in parallel on a rented multi-GPU machine (vast.ai): a queue, the longest
# first, from which each GPU takes the next variant as soon as it is free.
# The Kaggle API token is read from standard input, used from memory to download the two datasets, and never written
# to disk; the outputs of the teacher (results_WalterNet7_1_ensemble/) are uploaded beforehand with the notebook.
# Usage (inside tmux):   printf '%s\n' "$KAGGLE_TOKEN" | bash scripts/run_walternet8.sh            -> all 7 variants
#                        printf '%s\n' "$KAGGLE_TOKEN" | bash scripts/run_walternet8.sh base effnet -> only these, in this order
# Each variant writes its own log, run_WalterNet8_<variant>.log; every fold is saved as soon as it is trained, so a
# variant started again resumes.
set -euo pipefail
cd "$(dirname "$0")/.."   # the project root
VARIANTS=("$@"); [ ${#VARIANTS[@]} -eq 0 ] && VARIANTS=(base dinov3 full_image all_data effnet color resnet)
read -r KAGGLE_API_TOKEN; export KAGGLE_API_TOKEN

GPUS=$(nvidia-smi -L | wc -l)
echo "== $GPUS GPUs, $(nproc) processors visible, $(free -g | awk '/Mem:/ {print $2}') GB of memory; variants: ${VARIANTS[*]}"
python -c "import torch; torch.ones(1).cuda(); print('GPU OK:', torch.cuda.get_device_name(0), torch.__version__)"

echo "== Libraries and pre-trained weights, once for all the variants"
pip install -q timm torchinfo nbconvert ipykernel scikit-learn pandas seaborn matplotlib kaggle 2>&1 | grep -v "Running pip as" || true
python -c "
import timm
for name in ('convnext_base.fb_in22k_ft_in1k_384', 'tf_efficientnetv2_s.in21k_ft_in1k', 'convnext_small.fb_in22k_ft_in1k_384',
             'vit_base_patch16_dinov3.lvd1689m', 'resnet50.a1_in1k'):
    timm.create_model(name, pretrained=True)
print('weights ready')"

echo "== Data from Kaggle"
mkdir -p dl datasets csv_files
[ -d datasets/test ] || kaggle datasets download -d giulianolivi1/spaghetti-test -p dl --unzip -q
[ -d datasets/train_final ] || kaggle datasets download -d giulianolivi1/train-final -p dl --unzip -q
unset KAGGLE_API_TOKEN
[ -d dl/datasets/test ] && mv dl/datasets/test datasets/
[ -d dl/datasets/train_final ] && mv dl/datasets/train_final datasets/
for f in train_final.csv sample_submission.csv; do [ -f csv_files/$f ] || cp dl/csv_files/$f csv_files/; done
rm -rf dl
echo "train $(ls datasets/train_final | wc -l), test $(ls datasets/test | wc -l), teacher $(ls results_WalterNet7_1_ensemble/models/WalterNet7_1_ensemble | wc -l) folds"

# The container may use far fewer processors than it sees: a few threads per variant, or they stall each other
THREADS=$(( $(python -c "import os; print(len(os.sched_getaffinity(0)))") / (GPUS * 2) ))   # half the processors for the loaders
QUOTA=$(awk '{ if ($1 != "max") print int($1 / $2) }' /sys/fs/cgroup/cpu.max 2>/dev/null || true)
[ -n "$QUOTA" ] && THREADS=$(( QUOTA / (GPUS * 2) ))
[ "$THREADS" -lt 2 ] && THREADS=2; [ "$THREADS" -gt 8 ] && THREADS=8
echo "== $THREADS threads per variant"

run_variant() {
    local variant=$1 gpu=$2
    python - "$variant" <<'EOF'
import json, sys
variant = sys.argv[1]
nb = json.load(open('notebooks/WalterNet8.ipynb'))
for cell in nb['cells']:
    source = ''.join(cell['source'])
    if cell['cell_type'] == 'code' and "VARIANT = 'base'\n" in source:
        cell['source'] = source.replace("VARIANT = 'base'\n", f"VARIANT = '{variant}'\n", 1)
        break
else:
    raise SystemExit("VARIANT = 'base' not found in the notebook")
json.dump(nb, open(f'notebooks/WalterNet8_{variant}.ipynb', 'w'), indent=1)
EOF
    cd notebooks
    CUDA_VISIBLE_DEVICES=$gpu OMP_NUM_THREADS=$THREADS MKL_NUM_THREADS=$THREADS \
        jupyter nbconvert --to notebook --execute "WalterNet8_${variant}.ipynb" \
        --output "WalterNet8_${variant}_executed.ipynb" --ExecutePreprocessor.timeout=-1 \
        --ExecutePreprocessor.kernel_name=python3 > "../run_WalterNet8_${variant}.log" 2>&1
    cd ..
}

# The queue: one variant per line; each GPU takes the first line under a lock, until the queue is empty
printf '%s\n' "${VARIANTS[@]}" > queue8.txt
next_variant() {
    flock queue8.lock bash -c 'v=$(head -n 1 queue8.txt); [ -n "$v" ] && sed -i 1d queue8.txt; echo "$v"'
}
for ((g = 0; g < GPUS; g++)); do
    (
        while v=$(next_variant) && [ -n "$v" ]; do
            echo "$(date +%H:%M) GPU $g: $v started"
            run_variant "$v" "$g" && echo "$(date +%H:%M) GPU $g: $v done" || echo "$(date +%H:%M) GPU $g: $v FAILED, see run_WalterNet8_$v.log"
        done
    ) &
    sleep 20   # the variants do not load the data all at the same moment
done
echo "== Started; progress: python scripts/status8.py"
wait
echo "== All variants finished"
ls -la submission_WalterNet8_*_matched.csv test_probabilities_WalterNet8_*.npy

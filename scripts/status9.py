"""Progress of WalterNet 9 on the rented machine: networks trained, their epochs and minutes, and the GPUs."""
import glob
import json
import os
import subprocess

for folder in sorted(glob.glob('models/WalterNet9_*')):
    done = sorted(glob.glob(f'{folder}/fold_*_fine_tuning.json'))
    scores = []
    for path in done:
        history = json.load(open(path))
        scores.append(f"fold {path.split('fold_')[1][0]}: {len(history['train_loss'])} ep, {history['seconds'] / 60:.0f} min")
    warm = len(glob.glob(f'{folder}/fold_*_warm_up.json'))
    tta = len(glob.glob(f'{folder}/fold_*_probabilities.npz'))
    name = os.path.basename(folder).removeprefix('WalterNet9_')
    finished = os.path.exists(f'submission_WalterNet9_{name}_matched.csv')
    print(f"{name}: warm-up {warm}, fine-tuned {len(done)}, TTA {tta}{' FINISHED' if finished else ''}  " + ' | '.join(scores))
print(subprocess.run(['nvidia-smi', '--query-gpu=index,utilization.gpu,memory.used', '--format=csv,noheader'],
                     capture_output=True, text=True).stdout.strip())

"""Progress of the WalterNet 8 variants on the rented machine: folds trained, their best epoch and score."""
import glob
import json
import os
import subprocess

for variant in ('base', 'dinov3', 'full_image', 'all_data', 'effnet', 'color', 'resnet', 'dinov3_all_data', 'pe_core_all_data', 'eva02_all_data'):
    folder = f'models/WalterNet8_{variant}'
    done = sorted(glob.glob(f'{folder}/fold_*_fine_tuning.json'))
    scores = []
    for path in done:
        history = json.load(open(path))
        scores.append(f"{history['best_epoch']}/{len(history['train_loss'])} ep {max(history['val_f1_weighted']):.4f} "
                      f"{history['seconds'] / 60:.0f}min")
    probabilities = len(glob.glob(f'{folder}/fold_*_probabilities.npz'))
    finished = os.path.exists(f'submission_WalterNet8_{variant}_matched.csv')
    print(f"{variant:11s} folds {len(done)}/5, TTA {probabilities}/5{' FINISHED' if finished else ''}  " + ' | '.join(scores))
print(subprocess.run(['nvidia-smi', '--query-gpu=index,utilization.gpu,memory.used', '--format=csv,noheader'],
                     capture_output=True, text=True).stdout.strip())

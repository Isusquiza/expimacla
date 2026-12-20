# -*- coding: utf-8 -*-
"""
Recomputes Table 3 of the paper (top-1 accuracy of 18 pipelines on six datasets) from the frozen
test-set predictions in data/paper_snapshot/, and checks that every pipeline was evaluated on the
same test set (same labels, same order) as data/labels/.

    python data/reproduce_table3.py            # run from the repository root
"""
import csv
import os
import re

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
SNAP = os.path.join(HERE, 'paper_snapshot')
LABELS = os.path.join(HERE, 'labels')
DATASETS = {'UCM': 'ucm', 'SUN397': 'sun397', 'CIFAR100': 'cifar100', 'FOOD101': 'food101',
            'CALTECH256': 'caltech256', 'DTD': 'dtd'}
PIPELINES = ['ConvMixer-TC', 'ViT-FT', 'EfficientNet-FT', 'CLIP-ViT-FT-LP', 'ResNet-FT', 'Bamboo-FT',
             'MetaLearning', 'ViT-FE-LogReg', 'DinoV2-FE-LogReg', 'CLIP-ViT-FE-LogReg',
             'CLIP-JinaV1-FE-LogReg', 'Chameleon-LogReg', 'InstructBlip-LogReg', 'LLaMA32-LogReg',
             '+InstructBlip-ViT/BERT-DNN', '+LLaMA32-ViT/BERT-DNN', '+FusionLLaMA32/JinaV1',
             '+FusionLLaMA32/DinoV2']


def norm(name):
    return re.sub(r'[^a-z0-9]', '', name.lower())


def main():
    manifest = {(r['dataset'], r['model']): r for r in csv.DictReader(open(os.path.join(SNAP, 'manifest.csv')))}
    table, issues = {}, []
    for ds, prefix in DATASETS.items():
        ref = np.load(os.path.join(LABELS, ds, f'{prefix}_labels_test.npy'))
        files = {norm(os.path.splitext(f)[0]): os.path.join(SNAP, ds, f)
                 for f in os.listdir(os.path.join(SNAP, ds)) if f.endswith('.npz')}
        for p in PIPELINES:
            path = files.get(norm(p))
            if path is None:
                issues.append(f'{ds} / {p}: prediction file not found')
                continue
            with np.load(path) as z:
                y_true, y_pred = z['y_true'], z['y_pred']
            table[(ds, p)] = float(np.mean(y_true == y_pred))
            n_diff = int(np.sum(y_true != ref)) if len(y_true) == len(ref) else -1
            if n_diff:
                issues.append(f'{ds} / {p}: y_true differs from the reference test labels at '
                              f'{n_diff if n_diff > 0 else "all (length)"} position(s)')
            m = manifest.get((ds, p))
            if m and abs(float(m['accuracy']) - table[(ds, p)]) > 1e-9:
                issues.append(f'{ds} / {p}: accuracy {table[(ds, p)]:.4f} != manifest {float(m["accuracy"]):.4f}')

    width = max(len(p) for p in PIPELINES)
    print(f"{'Pipeline':<{width}}  " + '  '.join(f'{d:>10}' for d in DATASETS) + '        Mean')
    for p in PIPELINES:
        vals = [table.get((d, p)) for d in DATASETS]
        cells = '  '.join(f'{v:>10.3f}' if v is not None else f'{"—":>10}' for v in vals)
        mean = np.mean([v for v in vals if v is not None]) if any(v is not None for v in vals) else float('nan')
        print(f'{p:<{width}}  {cells}  {mean:10.3f}')
    print('\nChecks:', 'all 108 prediction files use the reference test labels and match the manifest.'
          if not issues else '')
    for i in issues:
        print('  -', i)


if __name__ == '__main__':
    main()

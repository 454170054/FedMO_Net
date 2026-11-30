"""Build the main survival table (CSV, Markdown, LaTeX) from per-cancer CV results."""

import os
import re
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SURVIVAL_DIR = str(PROJECT_ROOT / 'results' / 'survival_analysis')
MATRIX_CSV = os.path.join(SURVIVAL_DIR, 'survival_cv_matrix_foldmean.csv')
OUT_DIR = SURVIVAL_DIR

ROWS = [
    ('从头', 'From scratch'),
    ('mean', 'Local encoders (mean of 10)'),
    ('client best', 'Local encoders (best of 10)'),
    ('联邦', 'FedMO-Net'),
    ('全局', 'Centralized'),
]
CANCER_COL = 'cancer'


def read_table(path):
    for enc in ('utf-8-sig', 'gbk', 'utf-8'):
        try:
            return pd.read_csv(path, encoding=enc)
        except UnicodeDecodeError:
            continue
    raise RuntimeError(f'cannot decode {path}')


def main():
    df = read_table(MATRIX_CSV)
    df.columns = [c.strip() for c in df.columns]
    df = df[df[CANCER_COL] != 'C-Index'].copy()

    def to_num(x):
        if isinstance(x, str):
            m = re.match(r'\s*([-+0-9.]+)', x)
            return float(m.group(1)) if m else np.nan
        return float(x)

    for col, _ in ROWS:
        df[col] = df[col].map(to_num)

    n_cancer = len(df)
    best = df['client best'].values
    mean_local = df['mean'].values

    rows = []
    for col, label in ROWS:
        v = df[col].values
        rows.append(dict(
            condition=label,
            c_index=float(np.mean(v)),
            sd_across_cancers=float(np.std(v, ddof=1)),
            delta_vs_best=float(np.mean(v - best)),
            delta_vs_mean=float(np.mean(v - mean_local)),
            n_above_best=int(np.sum(v > best)),
            n_above_mean=int(np.sum(v > mean_local)),
        ))
    tbl = pd.DataFrame(rows)

    os.makedirs(OUT_DIR, exist_ok=True)
    csv_path = os.path.join(OUT_DIR, 'survival_main_table.csv')
    tbl.to_csv(csv_path, index=False)

    head = ('| Condition | C-index (mean ± s.d. across cancers) | Δ vs best local | '
            'Δ vs local mean | Higher than best local | Higher than local mean |')
    sep = '|---|---|---|---|---|---|'
    lines = [head, sep]
    for r in tbl.itertuples():
        lines.append(
            f'| {r.condition} | {r.c_index:.4f} ± {r.sd_across_cancers:.4f} | '
            f'{r.delta_vs_best:+.4f} | {r.delta_vs_mean:+.4f} | '
            f'{r.n_above_best}/{n_cancer} | {r.n_above_mean}/{n_cancer} |')
    md_path = os.path.join(OUT_DIR, 'survival_main_table.md')
    with open(md_path, 'w', encoding='utf-8') as fh:
        fh.write('\n'.join(lines) + '\n')

    tex = [
        r'\begin{tabular}{lccccc}',
        r'\hline',
        r'Condition & C-index & $\Delta$ vs best local & $\Delta$ vs local mean & '
        r'$>$ best local & $>$ local mean \\',
        r'\hline',
    ]
    for r in tbl.itertuples():
        tex.append(
            f'{r.condition} & {r.c_index:.4f} $\\pm$ {r.sd_across_cancers:.4f} & '
            f'{r.delta_vs_best:+.4f} & {r.delta_vs_mean:+.4f} & '
            f'{r.n_above_best}/{n_cancer} & {r.n_above_mean}/{n_cancer} \\\\')
    tex += [r'\hline', r'\end{tabular}']
    tex_path = os.path.join(OUT_DIR, 'survival_main_table.tex')
    with open(tex_path, 'w', encoding='utf-8') as fh:
        fh.write('\n'.join(tex) + '\n')

    print('\n'.join(lines))
    print(f'\ncancers = {n_cancer}')
    for p in (csv_path, md_path, tex_path):
        print('saved ->', p)


if __name__ == '__main__':
    main()

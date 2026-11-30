"""Summarise per-cancer survival CV runs in pooled and fold-wise conventions."""

import glob
import os
import sys

import numpy as np
import pandas as pd

_HERE = os.path.dirname(os.path.abspath(__file__))
_CODE_DIR = os.path.dirname(_HERE)
for _p in (_HERE, _CODE_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from survival_utils import c_index
from utils import RESULTS_DIR

SEARCH_DIRS = [
    os.path.join(RESULTS_DIR, 'fedavg_ae_only_restruct', 'global', 'tcga_survival_percancer_cv'),
    os.path.join(RESULTS_DIR, 'pretrain', 'tcga_survival_percancer_cv'),
    *[
        os.path.join(RESULTS_DIR, 'pretrain', f'client_{i}', 'tcga_survival_percancer_cv')
        for i in range(10)
    ],
    os.path.join(RESULTS_DIR, 'pretrain', 'scratch', 'tcga_survival_percancer_cv_ft'),
]
PATTERN = 'pc_oof_predictions_*.csv'

MIN_EVENTS = 50
MIN_FOLD_EVENTS = 5

OUT_DIR = os.path.join(RESULTS_DIR, 'survival_analysis')
OUT_SUMMARY = os.path.join(OUT_DIR, 'survival_cv_summary.csv')
OUT_PER_CANCER = os.path.join(OUT_DIR, 'survival_cv_per_cancer.csv')

COLSPEC = ([(f'client_{i}', f'client_{i}') for i in range(10)]
           + [('mean', None), ('client best', None),
              ('从头', 'scratch'), ('联邦', 'global'), ('全局', 'pretrain')])
OUT_MATRIX_POOLED = os.path.join(OUT_DIR, 'survival_cv_matrix.csv')
OUT_MATRIX_FOLD = os.path.join(OUT_DIR, 'survival_cv_matrix_foldmean.csv')
OUT_MATRIX_FOLD_NUMERIC = os.path.join(OUT_DIR, 'survival_cv_matrix_foldmean_numeric.csv')
OUT_MATRIX_SD = os.path.join(OUT_DIR, 'survival_cv_matrix_foldsd.csv')

PM_DECIMALS = 4
PM_SEP = ' ± '


def resolve_label(tag, labels):
    hits = [l for l in labels if tag in l]
    return min(hits, key=len) if hits else None


def client_macros(results, value_key, in_macro_cancers):
    out = {}
    for i in range(10):
        col = f'client_{i}'
        label = resolve_label(col, list(results))
        if label is None:
            continue
        s = results[label][value_key]
        vals = [s.loc[c] for c in in_macro_cancers if c in s.index]
        vals = [v for v in vals if np.isfinite(v)]
        if vals:
            out[col] = float(np.mean(vals))
    return out


def build_matrix(results, value_key, in_macro_cancers, best_col=None, row_order=None):
    cols = {}
    for col, tag in COLSPEC:
        if tag is None:
            continue
        label = resolve_label(tag, list(results))
        if label is not None:
            cols[col] = results[label][value_key]

    if not cols:
        return None
    cancers = sorted(set().union(*[set(s.index) for s in cols.values()]))
    mat = pd.DataFrame(index=cancers)
    for col, s in cols.items():
        mat[col] = s

    client_cols = [c for c in mat.columns if c.startswith('client_')]
    mat['mean'] = mat[client_cols].mean(axis=1) if client_cols else np.nan
    mat['client best'] = mat[best_col] if (best_col is not None and best_col in mat.columns) else np.nan
    mat = mat[[c for c, _ in COLSPEC if c in mat.columns]]

    keep = [c for c in mat.index if c in in_macro_cancers]
    macro = mat.loc[keep].mean(axis=0)
    if row_order is not None:
        body = mat.reindex([c for c in row_order if c in mat.index]).copy()
    else:
        body = mat.sort_values('mean', ascending=False)
    body.loc['C-Index'] = macro
    body.index.name = 'cancer'
    return body


def pm_table(mean_mat, sd_mat, bottom_sd=None, decimals=PM_DECIMALS, sep=PM_SEP):
    sd = sd_mat.reindex(index=mean_mat.index, columns=mean_mat.columns)
    out = pd.DataFrame(index=mean_mat.index, columns=mean_mat.columns, dtype=object)
    for i in mean_mat.index:
        for c in mean_mat.columns:
            m = mean_mat.loc[i, c]
            s = bottom_sd.get(c, np.nan) if (i == 'C-Index' and bottom_sd is not None) else sd.loc[i, c]
            if pd.notna(m) and pd.notna(s):
                out.loc[i, c] = f'{m:.{decimals}f}{sep}{s:.{decimals}f}'
            elif pd.notna(m):
                out.loc[i, c] = f'{m:.{decimals}f}'
            else:
                out.loc[i, c] = ''
    out.index.name = mean_mat.index.name
    return out


def per_cancer_pooled(df):
    rows = []
    for c, g in df.groupby('cancer'):
        rows.append(dict(
            cancer=c, n=len(g), events=int(g['event'].sum()),
            pooled=c_index(g['time'].values, g['event'].values, g['risk'].values),
        ))
    return pd.DataFrame(rows)


def per_cancer_folds(df):
    rows = []
    for c, g in df.groupby('cancer'):
        vals = []
        for _, gf in g.groupby('fold'):
            if int(gf['event'].sum()) < MIN_FOLD_EVENTS:
                continue
            vals.append(c_index(gf['time'].values, gf['event'].values, gf['risk'].values))
        vals = np.asarray(vals, dtype=np.float64)
        if vals.size == 0:
            mean, sd = np.nan, np.nan
        elif vals.size == 1:
            mean, sd = float(vals[0]), 0.0
        else:
            mean, sd = float(vals.mean()), float(vals.std(ddof=1))
        rows.append(dict(cancer=c, fold_mean=mean, fold_sd=sd, n_folds=int(vals.size)))
    return pd.DataFrame(rows)


def foldwise_macro(df, cancers):
    vals = []
    for _, g in df[df['cancer'].isin(cancers)].groupby('fold'):
        per = []
        for _, gc in g.groupby('cancer'):
            if int(gc['event'].sum()) < MIN_FOLD_EVENTS:
                continue
            per.append(c_index(gc['time'].values, gc['event'].values, gc['risk'].values))
        if per:
            vals.append(float(np.mean(per)))
    vals = np.asarray(vals, dtype=np.float64)
    if vals.size == 0:
        return float('nan'), float('nan'), 0
    sd = float(vals.std(ddof=1)) if vals.size > 1 else 0.0
    return float(vals.mean()), sd, int(vals.size)


def main():
    files = []
    for d in SEARCH_DIRS:
        files.extend(sorted(glob.glob(os.path.join(d, PATTERN))))
    if not files:
        raise SystemExit(f'no {PATTERN} under: ' + ', '.join(SEARCH_DIRS))

    summary_rows, per_cancer_rows = [], []
    results, in_macro_cancers = {}, set()

    for path in files:
        label = (os.path.basename(path)
                 .replace('pc_oof_predictions_', '').replace('.csv', ''))
        df = pd.read_csv(path)

        tbl = per_cancer_pooled(df).merge(per_cancer_folds(df), on='cancer')
        tbl = tbl.sort_values('pooled', ascending=False).reset_index(drop=True)
        keep = tbl['events'] >= MIN_EVENTS
        cancers = tbl.loc[keep, 'cancer'].tolist()

        pooled_macro = float(tbl.loc[keep, 'pooled'].mean())
        f_mean, f_sd, n_folds = foldwise_macro(df, cancers)
        cancer_mean = float(tbl.loc[keep, 'fold_mean'].mean())
        cancer_sd = float(tbl.loc[keep, 'fold_mean'].std(ddof=1))

        print('\n' + '=' * 78)
        print(label)
        print(f'  n={len(df)} events={int(df["event"].sum())} '
              f'cancers(>={MIN_EVENTS} events)={int(keep.sum())}')
        print(f'  pooled macro            = {pooled_macro:.4f}')
        print(f'  fold-wise macro         = {f_mean:.4f} +/- {f_sd:.4f} (over {n_folds} folds)')
        print(f'  macro of cancer means   = {cancer_mean:.4f} +/- {cancer_sd:.4f} '
              f'(across {int(keep.sum())} cancer types)')
        print(f'\n  {"cancer":10s} {"n":>5s} {"events":>7s} {"pooled":>8s} '
              f'{"fold mean":>10s} {"fold s.d.":>10s} {"folds":>6s}')
        for r in tbl.itertuples():
            flag = '' if r.events >= MIN_EVENTS else '  *'
            print(f'  {r.cancer:10s} {r.n:5d} {r.events:7d} {r.pooled:8.4f} '
                  f'{r.fold_mean:10.4f} {r.fold_sd:10.4f} {r.n_folds:6d}{flag}')
        print(f'  * excluded from the macro (fewer than {MIN_EVENTS} cohort events)')

        summary_rows.append(dict(
            label=label, n=len(df), events=int(df['event'].sum()),
            n_cancers=int(keep.sum()), pooled_macro=pooled_macro,
            foldwise_macro=f_mean, foldwise_sd=f_sd, n_folds=n_folds,
            macro_of_cancer_means=cancer_mean, sd_across_cancers=cancer_sd,
        ))
        t = tbl.copy()
        t.insert(0, 'label', label)
        t['in_macro'] = keep.values
        per_cancer_rows.append(t)
        results[label] = tbl.set_index('cancer')
        in_macro_cancers.update(cancers)

    os.makedirs(OUT_DIR, exist_ok=True)
    out = pd.DataFrame(summary_rows).sort_values('label')
    out.to_csv(OUT_SUMMARY, index=False)
    pd.concat(per_cancer_rows, ignore_index=True).to_csv(OUT_PER_CANCER, index=False)

    print('\n' + '=' * 78)
    print('Summary')
    print(f'{"run":46s} {"pooled":>8s} {"fold mean":>10s} {"s.d.":>7s} {"cancers":>8s}')
    for r in out.itertuples():
        print(f'{r.label:46s} {r.pooled_macro:8.4f} {r.foldwise_macro:10.4f} '
              f'{r.foldwise_sd:7.4f} {r.n_cancers:8d}')
    print(f'\nsaved -> {OUT_SUMMARY}')
    print(f'saved -> {OUT_PER_CANCER}')

    cmac = client_macros(results, 'pooled', in_macro_cancers)
    best_col = max(cmac, key=cmac.get) if cmac else None
    if best_col is not None:
        print(f'\n  client best = {best_col} (pooled macro {cmac[best_col]:.4f})')

    sd_by_label = dict(zip(out['label'], out['foldwise_sd']))
    col_label = {}
    for col, tag in COLSPEC:
        if tag is not None:
            lab = resolve_label(tag, list(results))
            if lab is not None:
                col_label[col] = lab
    bottom_sd = {c: float(sd_by_label[l]) for c, l in col_label.items() if l in sd_by_label}
    if best_col is not None and best_col in col_label:
        col_label['client best'] = col_label[best_col]
        bottom_sd['client best'] = bottom_sd.get(best_col, float('nan'))
    client_sd = [sd_by_label[l] for c, l in col_label.items()
                 if c.startswith('client_') and l in sd_by_label]
    if client_sd:
        bottom_sd['mean'] = float(np.mean(client_sd))

    mat_pooled = build_matrix(results, 'pooled', in_macro_cancers, best_col)
    order = [c for c in mat_pooled.index if c != 'C-Index'] if mat_pooled is not None else None
    mat_mean = build_matrix(results, 'fold_mean', in_macro_cancers, best_col, order)
    mat_sd = build_matrix(results, 'fold_sd', in_macro_cancers, best_col, order)

    written = []
    if mat_pooled is not None:
        mat_pooled.to_csv(OUT_MATRIX_POOLED, encoding='utf-8-sig')
        written.append((OUT_MATRIX_POOLED, 'pooled C-index'))
    if mat_mean is not None:
        mat_mean.to_csv(OUT_MATRIX_FOLD_NUMERIC, encoding='utf-8-sig')
        written.append((OUT_MATRIX_FOLD_NUMERIC, 'fold mean, numeric'))
    if mat_sd is not None:
        mat_sd.to_csv(OUT_MATRIX_SD, encoding='utf-8-sig')
        written.append((OUT_MATRIX_SD, 'fold s.d., numeric'))
    if mat_mean is not None and mat_sd is not None:
        pm = pm_table(mat_mean, mat_sd, bottom_sd)
        pm.to_csv(OUT_MATRIX_FOLD, encoding='utf-8-sig')
        written.append((OUT_MATRIX_FOLD, f'fold mean {PM_SEP.strip()} s.d.'))

    if mat_pooled is not None:
        print('\n' + '=' * 78)
        print(f'Wide table (per-cancer pooled C-index; cancers with >= {MIN_EVENTS} events)')
        with pd.option_context('display.width', 220, 'display.max_columns', 30):
            print(mat_pooled.round(4).to_string())
    if mat_mean is not None and mat_sd is not None:
        print('\nWide table (fold-wise mean ' + PM_SEP.strip() + ' s.d.)')
        with pd.option_context('display.width', 220, 'display.max_columns', 30):
            print(pm_table(mat_mean, mat_sd, bottom_sd).to_string())
    if written:
        print()
        for path, what in written:
            print(f'saved -> {path}  ({what})')


if __name__ == '__main__':
    main()

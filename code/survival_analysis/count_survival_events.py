"""Count survival samples and event totals per cancer type on TCGA and CPTAC cohorts."""

import os
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
TCGA_ALIGNED_DIR = PROJECT_ROOT / 'datasets' / 'pancanAtlas' / 'cleaned' / 'aligned'
TCGA_SPLIT_DIRS = {
    split: str(TCGA_ALIGNED_DIR / split)
    for split in ('train', 'validation', 'test')
}
TCGA_CLINICAL_FILE = 'clinical_aligned.csv'
TCGA_CANCER_COL = 'type'
TCGA_ENDPOINTS = {'OS': ('OS.time', 'OS'), 'PFI': ('PFI.time', 'PFI')}

CPTAC_DIR = str(PROJECT_ROOT / 'datasets' / 'pancanAtlas' / 'cleaned' / 'cptac' / 'merged')
CPTAC_LABEL_FILE = 'labels.csv'
CPTAC_CANCER_COL = 'cancer_type'
CPTAC_ENDPOINTS = {'OS': ('OS_days', 'OS_event'), 'PFS': ('PFS_days', 'PFS_event')}

CPTAC_TO_TCGA = {'PDAC': 'PAAD', 'LSCC': 'LUSC', 'CCRCC': 'KIRC', 'HNSCC': 'HNSC'}
MIN_EVENTS = 50


def read_clinical(path, cancer_col, endpoints):
    if not os.path.exists(path):
        raise FileNotFoundError(path)
    df = pd.read_csv(path, index_col=0)
    df.index = df.index.astype(str)
    if cancer_col not in df.columns:
        raise KeyError(f'{path}: column "{cancer_col}" not found; available: {df.columns.tolist()}')
    for ep, (tcol, ecol) in endpoints.items():
        for col in (tcol, ecol):
            if col not in df.columns:
                raise KeyError(f'{path}: column "{col}" for endpoint {ep} not found; '
                               f'available: {df.columns.tolist()}')
    return df


def count(df, cancer_col, tcol, ecol):
    t = pd.to_numeric(df[tcol], errors='coerce')
    e = pd.to_numeric(df[ecol], errors='coerce')
    keep = t.notna() & e.notna() & np.isfinite(t) & (t > 0)
    sub = pd.DataFrame({'cancer': df.loc[keep, cancer_col].astype(str), 'event': e[keep]})
    tab = sub.groupby('cancer').agg(n=('event', 'size'), events=('event', 'sum'))
    tab['events'] = tab['events'].astype(int)
    return tab, int(keep.sum()), int(df.shape[0])


if __name__ == '__main__':
    print('TCGA splits:')
    frames = {}
    for split, d in TCGA_SPLIT_DIRS.items():
        path = os.path.join(d, TCGA_CLINICAL_FILE)
        frames[split] = read_clinical(path, TCGA_CANCER_COL, TCGA_ENDPOINTS)
        print(f'  {split:11s} {frames[split].shape[0]:5d} rows  <- {path}')

    for ep, (tcol, ecol) in TCGA_ENDPOINTS.items():
        print(f'\n=== TCGA / {ep}   (cells are "n/events"; time finite and > 0) ===')
        tables = {s: count(df, TCGA_CANCER_COL, tcol, ecol)[0] for s, df in frames.items()}
        cancers = sorted(set().union(*[set(t.index) for t in tables.values()]))
        header = f'{"cancer":10s}' + ''.join(f'{s:>16s}' for s in TCGA_SPLIT_DIRS) + f'{"total":>16s}'
        print(header)
        for c in cancers:
            line, tot_n, tot_e = f'{c:10s}', 0, 0
            for s in TCGA_SPLIT_DIRS:
                t = tables[s]
                n = int(t.loc[c, 'n']) if c in t.index else 0
                ev = int(t.loc[c, 'events']) if c in t.index else 0
                tot_n, tot_e = tot_n + n, tot_e + ev
                line += f'{f"{n}/{ev}":>16s}'
            line += f'{f"{tot_n}/{tot_e}":>16s}'
            if tot_e < MIN_EVENTS:
                line += f'   (<{MIN_EVENTS} events)'
            print(line)
        n_ok = sum(
            1 for c in cancers
            if sum(int(tables[s].loc[c, 'events']) if c in tables[s].index else 0
                   for s in TCGA_SPLIT_DIRS) >= MIN_EVENTS
        )
        print(f'  -> {n_ok}/{len(cancers)} cancer types reach >= {MIN_EVENTS} events')

    path = os.path.join(CPTAC_DIR, CPTAC_LABEL_FILE)
    cpt = read_clinical(path, CPTAC_CANCER_COL, CPTAC_ENDPOINTS)
    print(f'\nCPTAC labels: {cpt.shape[0]} rows  <- {path}')

    for ep, (tcol, ecol) in CPTAC_ENDPOINTS.items():
        tab, n_used, n_all = count(cpt, CPTAC_CANCER_COL, tcol, ecol)
        print(f'\n=== CPTAC / {ep}   ({n_used}/{n_all} rows usable) ===')
        print(f'{"cancer":10s}{"tcga":>8s}{"n":>8s}{"events":>10s}')
        for c in sorted(tab.index):
            n, ev = int(tab.loc[c, 'n']), int(tab.loc[c, 'events'])
            flag = f'   (<{MIN_EVENTS} events)' if ev < MIN_EVENTS else ''
            print(f'{c:10s}{CPTAC_TO_TCGA.get(c, c):>8s}{n:>8d}{ev:>10d}{flag}')
        print(f'{"TOTAL":10s}{"":>8s}{int(tab["n"].sum()):>8d}{int(tab["events"].sum()):>10d}')
        ok = sorted(c for c in tab.index if int(tab.loc[c, 'events']) >= MIN_EVENTS)
        print(f'  -> {len(ok)}/{len(tab)} cancer types reach >= {MIN_EVENTS} events: {ok}')

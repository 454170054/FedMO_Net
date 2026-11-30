"""Per-cancer five-fold CV with a frozen encoder and Cox head."""

import os
import sys

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import yaml
from torch.utils.data import DataLoader, Subset

_HERE = os.path.dirname(os.path.abspath(__file__))
_CODE_DIR = os.path.dirname(_HERE)
for _p in (_HERE, _CODE_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from FederatedMinMaxScaler import FederatedMinMaxScaler
from dataset import collate_fn
from pre_training import build_model
from survival_utils import NORMALIZE_MODALITIES, c_index, load_split, masked_logsumexp_rows
from utils import resolve_device, resolve_path

TIME_COL = 'OS.time'
EVENT_COL = 'OS'

HEAD_TYPE = 'mlp'          # 'linear' | 'mlp'
EVAL_POOL = 'all'          # 'all' | 'heldout'
N_FOLDS = 5
SEED = 0
MIN_EVENTS = 50

LATENT_DIM = 256
FORWARD_CHUNK = 512

LINEAR_EPOCHS = 250
LINEAR_WD = 5.0e-2
MLP_HIDDEN = 64
MLP_DROPOUT = 0.2
MLP_EPOCHS = 200
MLP_WD = 5.0e-2
LR = 1.0e-3

OUT_SUBDIR = 'tcga_survival_percancer_cv'


def assign_folds(keys, n_folds, seed):
    rng = np.random.default_rng(seed)
    folds = np.zeros(len(keys), dtype=np.int64)
    for key in np.unique(keys):
        idx = np.flatnonzero(keys == key)
        for j, g in enumerate(rng.permutation(idx)):
            folds[g] = j % n_folds
    return folds


def build_head(device):
    if HEAD_TYPE == 'linear':
        return nn.Linear(LATENT_DIM, 1, bias=False).to(device)
    return nn.Sequential(
        nn.Linear(LATENT_DIM, MLP_HIDDEN),
        nn.ReLU(),
        nn.Dropout(MLP_DROPOUT),
        nn.Linear(MLP_HIDDEN, 1),
    ).to(device)


def gather(base, poss, scaler, device):
    batch_data, batch_mask, _, pats = collate_fn([base[p] for p in poss])
    batch_data = scaler.transform_batch(batch_data)
    for k, v in batch_data.items():
        batch_data[k] = v.to(device)
    return batch_data, batch_mask.to(device), pats


def main():
    cfg_path = os.path.join(_HERE, 'config.yaml')
    with open(cfg_path, 'rb') as f:
        config = yaml.load(f.read(), Loader=yaml.FullLoader)
    print(f'config: {os.path.abspath(cfg_path)}')

    device = torch.device(resolve_device(config.get('device', {}).get('global', 'cpu')))
    hypers = config['tcga_survival']
    datasets_dir = resolve_path(hypers['datasets_dir'])
    pretrain_model_dir = resolve_path(hypers['pretrain_model_dir'])
    cancer_type_file = hypers.get('cancer_type_file', 'clinical_aligned.csv')

    run_tag = os.path.basename(os.path.normpath(pretrain_model_dir))
    out_dir = os.path.join(pretrain_model_dir, OUT_SUBDIR)
    os.makedirs(out_dir, exist_ok=True)

    epochs = LINEAR_EPOCHS if HEAD_TYPE == 'linear' else MLP_EPOCHS
    wd = LINEAR_WD if HEAD_TYPE == 'linear' else MLP_WD
    head_desc = ('linear 256 -> 1' if HEAD_TYPE == 'linear'
                 else f'mlp 256 -> {MLP_HIDDEN} -> 1, dropout {MLP_DROPOUT}')
    print('=' * 70)
    print(f'Per-cancer {N_FOLDS}-fold CV, one model per cancer type')
    print(f'  condition: {run_tag}   endpoint: {TIME_COL} / {EVENT_COL}')
    print(f'  head     : {head_desc}   epochs: {epochs}   wd: {wd}')
    print(f'  pool     : {EVAL_POOL}   inclusion: >= {MIN_EVENTS} events per cancer')
    print(f'  output   : {out_dir}')
    print('=' * 70)

    encoder = build_model()
    ae_path = os.path.join(pretrain_model_dir, 'best_autoencoder.pt')
    encoder.load_state_dict(torch.load(ae_path, map_location='cpu', weights_only=True))
    encoder.to(device).eval()
    for p in encoder.parameters():
        p.requires_grad = False

    bases, split_of, pos_of = {}, [], []
    patient, cancer, time, event = [], [], [], []
    for split in ['train', 'validation', 'test']:
        base, keep, tmap, emap, ctmap = load_split(
            os.path.join(datasets_dir, split), cancer_type_file, TIME_COL, EVENT_COL)
        bases[split] = base
        pats = [base.patients[base.valid_idx[p]] for p in keep]
        split_of.extend([split] * len(pats))
        pos_of.extend(list(keep))
        patient.extend(pats)
        cancer.extend([str(ctmap.get(p, 'NA')) for p in pats])
        time.extend([float(tmap[p]) for p in pats])
        event.extend([float(emap[p]) for p in pats])
        print(f'  {split:11s}: {len(pats):5d} samples, {int(np.sum(event[-len(pats):])):5d} events')

    pool = dict(
        split=np.array(split_of), pos=np.array(pos_of, dtype=np.int64),
        patient=np.array(patient), cancer=np.array(cancer),
        time=np.array(time, dtype=np.float64), event=np.array(event, dtype=np.float64),
    )
    if EVAL_POOL == 'heldout':
        m = np.isin(pool['split'], ['validation', 'test'])
        for k in pool:
            pool[k] = pool[k][m]
    n = len(pool['patient'])
    print(f'\npool: {n} samples, {int(pool["event"].sum())} events')

    _, tr_keep, _, _, _ = load_split(
        os.path.join(datasets_dir, 'train'), cancer_type_file, TIME_COL, EVENT_COL)
    filler = DataLoader(
        Subset(bases['train'], tr_keep), batch_size=128,
        shuffle=False, num_workers=2, collate_fn=collate_fn,
    )
    scaler = FederatedMinMaxScaler(modal_names=NORMALIZE_MODALITIES, device=device)
    scaler.fit_from_dataloader(filler)
    del filler
    print('scaler fitted on the pretraining train split')

    Z = np.zeros((n, LATENT_DIM), dtype=np.float32)
    with torch.no_grad():
        for s in list(bases):
            idx = np.flatnonzero(pool['split'] == s)
            for start in range(0, idx.size, FORWARD_CHUNK):
                sub = idx[start:start + FORWARD_CHUNK]
                data, mask, _ = gather(bases[s], pool['pos'][sub].tolist(), scaler, device)
                _, z, _ = encoder(data, mask)
                Z[sub] = z.cpu().numpy().astype(np.float32)
    del bases
    print('latent codes cached')

    rows, oof_all = [], []
    for c in sorted(set(pool['cancer'].tolist())):
        idx = np.flatnonzero(pool['cancer'] == c)
        n_ev = int(pool['event'][idx].sum())
        if n_ev < MIN_EVENTS:
            print(f'  {c:6s} n={len(idx):5d} events={n_ev:4d}  skipped (< {MIN_EVENTS})')
            continue

        keys = np.array([str(int(e)) for e in pool['event'][idx]])
        folds = assign_folds(keys, N_FOLDS, SEED)
        oof = np.full(len(idx), np.nan)
        z_c = torch.tensor(Z[idx], device=device)
        t_c = torch.tensor(pool['time'][idx], dtype=torch.float32, device=device)
        e_c = torch.tensor(pool['event'][idx], dtype=torch.float32, device=device)

        for f in range(N_FOLDS):
            te = np.flatnonzero(folds == f)
            tr = np.flatnonzero(folds != f)
            if len(te) == 0 or float(e_c[tr].sum()) < 2:
                continue
            tr_t = torch.as_tensor(tr, device=device)
            te_t = torch.as_tensor(te, device=device)
            head = build_head(device)
            opt = torch.optim.Adam(head.parameters(), lr=LR, weight_decay=wd)
            for _ in range(epochs):
                head.train()
                opt.zero_grad(set_to_none=True)
                risk = head(z_c[tr_t]).squeeze(-1)
                loss = -((risk - masked_logsumexp_rows(risk, t_c[tr_t])) * e_c[tr_t]).sum()
                loss = loss / e_c[tr_t].sum().clamp(min=1.0)
                loss.backward()
                opt.step()
            head.eval()
            with torch.no_grad():
                oof[te] = head(z_c[te_t]).squeeze(-1).cpu().numpy()

        ok = np.isfinite(oof)
        ci = c_index(pool['time'][idx][ok], pool['event'][idx][ok], oof[ok])
        rows.append(dict(cancer=c, n=len(idx), events=n_ev, n_oof=int(ok.sum()), c_index=ci))
        oof_all.append(pd.DataFrame(dict(
            patient=pool['patient'][idx], cancer=c,
            time=pool['time'][idx], event=pool['event'][idx],
            risk=oof, fold=folds,
        )))
        print(f'  {c:6s} n={len(idx):5d} events={n_ev:4d}  OOF c-index={ci:.4f}')

    if not oof_all:
        raise RuntimeError(f'no cancer type reached {MIN_EVENTS} events in this pool')

    tbl = pd.DataFrame(rows).sort_values('c_index', ascending=False)
    ci_mean = float(tbl['c_index'].mean())
    ci_min = float(tbl['c_index'].min())
    ci_max = float(tbl['c_index'].max())

    print('\n' + '=' * 70)
    print(f'[OOF] {TIME_COL} / {EVENT_COL} | per-cancer models | head={HEAD_TYPE}')
    print(f'  cancers included: {len(tbl)} (>= {MIN_EVENTS} events)')
    print(f'  mean within-cancer C-index = {ci_mean:.4f} (min {ci_min:.4f}, max {ci_max:.4f})')
    print(f'  total events covered = {int(tbl["events"].sum())}')
    print('\n  per cancer type:')
    for r in tbl.itertuples():
        print(f'    {r.cancer:10s} n={r.n:4d} events={r.events:4d} c-index={r.c_index:.4f}')

    tag = f'{TIME_COL.replace(".", "_")}_{run_tag}_{HEAD_TYPE}'
    pd.concat(oof_all).to_csv(os.path.join(out_dir, f'pc_oof_predictions_{tag}.csv'), index=False)
    tbl.to_csv(os.path.join(out_dir, f'pc_within_cancer_{tag}.csv'), index=False)
    with open(os.path.join(out_dir, f'summary_{tag}.txt'), 'w', encoding='utf-8') as fh:
        fh.write(f'condition={run_tag}\nlayout=per-cancer\nhead={HEAD_TYPE}\n')
        fh.write(f'pool={EVAL_POOL}\nendpoint={TIME_COL}\nn_folds={N_FOLDS}\n')
        fh.write(f'epochs={epochs}\nmin_events={MIN_EVENTS}\n')
        fh.write(f'n_cancers={len(tbl)}\n')
        fh.write(f'mean_within_cancer_c_index={ci_mean:.6f}\n')
        fh.write(f'min_cancer_c_index={ci_min:.6f}\n')
        fh.write(f'max_cancer_c_index={ci_max:.6f}\n')
    print(f'\nsaved -> {out_dir}')


if __name__ == '__main__':
    main()

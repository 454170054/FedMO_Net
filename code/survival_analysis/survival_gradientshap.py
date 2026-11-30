"""Fold-wise GradientSHAP attribution for per-cancer survival models."""

import os
import sys

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import yaml
from captum.attr import GradientShap
from torch.utils.data import DataLoader, Subset

_HERE = os.path.dirname(os.path.abspath(__file__))
_CODE_DIR = os.path.dirname(_HERE)
for _p in (_HERE, _CODE_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from FederatedMinMaxScaler import FederatedMinMaxScaler
from dataset import collate_fn
from pre_training import MODAL_ORDER, build_model
from survival_utils import NORMALIZE_MODALITIES, c_index, load_split, masked_logsumexp_rows
from utils import RESULTS_DIR, resolve_device, resolve_path

ENCODER_DIR = os.path.join(RESULTS_DIR, 'fedavg_ae_only_restruct', 'global')
OUT_DIR = os.path.join(RESULTS_DIR, 'figures', 'survival_shap')

TIME_COL = 'OS.time'
EVENT_COL = 'OS'
CLINICAL_FILE = 'clinical_aligned.csv'

N_MAIN_TEXT = 6
MIN_EVENTS = 50
N_FOLDS = 5
SPLIT_SEED = 0

N_BG = 32
N_SAMPLES = 32
STDEVS = 0.05
CHUNK = 8
MAX_EXPLAIN = 30

LATENT_DIM = 256
HEAD_HIDDEN = 64
HEAD_DROPOUT = 0.2
EPOCHS = 250
LR = 1.0e-3
WD = 5.0e-2
TOP_K = 20

EXPECTED_N_CANCERS = 20
SEED = 0

MODAL_FILES = {
    'CNV': 'CNV_aligned.csv',
    'Methylation': 'Methylation_aligned.csv',
    'miRNA': 'miRNA_aligned.csv',
    'mRNA': 'mRNA_aligned.csv',
    'Mutation': 'Mutation_aligned.csv',
}

np.random.seed(SEED)
torch.manual_seed(SEED)


class CoxHead(nn.Module):
    def __init__(self, latent_dim=LATENT_DIM):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(latent_dim, HEAD_HIDDEN),
            nn.ReLU(),
            nn.Dropout(HEAD_DROPOUT),
            nn.Linear(HEAD_HIDDEN, 1),
        )

    def forward(self, z):
        return self.net(z).squeeze(-1)


def fit_head(z, time, event, device):
    head = CoxHead().to(device)
    opt = torch.optim.Adam(head.parameters(), lr=LR, weight_decay=WD)
    for _ in range(EPOCHS):
        head.train()
        opt.zero_grad(set_to_none=True)
        risk = head(z)
        loss = -((risk - masked_logsumexp_rows(risk, time)) * event).sum()
        loss = loss / event.sum().clamp(min=1.0)
        loss.backward()
        opt.step()
    head.eval()
    return head


def assign_folds(event, n_folds, seed):
    rng = np.random.default_rng(seed)
    folds = np.zeros(len(event), dtype=np.int64)
    for key in np.unique(event):
        idx = np.flatnonzero(event == key)
        for j, g in enumerate(rng.permutation(idx)):
            folds[g] = j % n_folds
    return folds


def gather_block(base, positions, scaler, device):
    data, mask, _, _ = collate_fn([base[p] for p in positions])
    data = scaler.transform_batch(data)
    for k, v in data.items():
        data[k] = v.to(device)
    return {m: data[m] for m in MODAL_ORDER}, mask.to(device)


def stack_grouped(pairs, bases, scaler, device):
    """Stack features of patients across splits while preserving `pairs` row order."""
    feats, mask = None, None
    for split in sorted({s for s, _ in pairs}):
        rows = [i for i, (s, _) in enumerate(pairs) if s == split]
        block, block_mask = gather_block(bases[split], [pairs[i][1] for i in rows], scaler, device)
        if feats is None:
            feats = {m: torch.zeros(len(pairs), *block[m].shape[1:], device=device,
                                    dtype=block[m].dtype) for m in MODAL_ORDER}
            mask = torch.zeros(len(pairs), block_mask.shape[1], device=device,
                               dtype=block_mask.dtype)
        idx = torch.as_tensor(rows, device=device)
        for m in MODAL_ORDER:
            feats[m][idx] = block[m]
        mask[idx] = block_mask
    return feats, mask


def feature_names(data_dir):
    return {
        m: pd.read_csv(os.path.join(data_dir, 'train', MODAL_FILES[m]),
                       index_col=0, nrows=0).columns.tolist()
        for m in MODAL_ORDER
    }


def make_forward(encoder, head):
    def forward_fn(*inputs):
        *feats, mask = inputs
        batch = {MODAL_ORDER[i]: feats[i] for i in range(len(MODAL_ORDER))}
        _, z, _ = encoder(batch, mask)
        out = head(z)
        # Keep absent-modality tensors in the autograd graph so Captum receives zero gradients
        for f in feats:
            out = out + f.sum() * 0.0
        return out
    return forward_fn


def attribute_fold(encoder, head, pairs_hi, pairs_ref, bases, scaler, device):
    ref, _ = stack_grouped(pairs_ref, bases, scaler, device)
    n_bg = ref[MODAL_ORDER[0]].shape[0]
    ref_mean = {m: ref[m].mean(dim=0) for m in MODAL_ORDER}
    gs = GradientShap(make_forward(encoder, head))

    chunks, feats_hi = [], {m: [] for m in MODAL_ORDER}
    for start in range(0, len(pairs_hi), CHUNK):
        part = pairs_hi[start:start + CHUNK]
        x, mask = stack_grouped(part, bases, scaler, device)
        n_c = len(part)
        for m in MODAL_ORDER:
            feats_hi[m].append(x[m].detach().cpu().numpy())
        xr = {m: x[m].repeat_interleave(n_bg, 0) for m in MODAL_ORDER}
        br = {m: ref[m].repeat(n_c, 1) for m in MODAL_ORDER}
        mr = mask.repeat_interleave(n_bg, 0)
        a = gs.attribute(
            inputs=tuple(xr[m] for m in MODAL_ORDER),
            baselines=tuple(br[m] for m in MODAL_ORDER),
            additional_forward_args=(mr,),
            n_samples=N_SAMPLES, stdevs=STDEVS,
        )
        a = [t.detach().cpu().numpy().reshape(n_c, n_bg, -1) for t in a]
        chunks.append([t.mean(axis=1) for t in a])
        del x, xr, br, a

    attrs = [np.concatenate([c[k] for c in chunks], 0) for k in range(len(MODAL_ORDER))]
    feats_hi = {m: np.concatenate(v, 0) for m, v in feats_hi.items()}
    return attrs, feats_hi, ref_mean


def main():
    cfg_path = os.path.join(_HERE, 'config.yaml')
    with open(cfg_path, 'rb') as f:
        config = yaml.load(f.read(), Loader=yaml.FullLoader)
    device = torch.device(resolve_device(config.get('device', {}).get('global', 'cpu')))
    datasets_dir = resolve_path(config['tcga_survival']['datasets_dir'])

    print('=' * 80)
    print('Survival GradientSHAP, fold-wise, FedMO-Net')
    print(f'  encoder   : {ENCODER_DIR}')
    print(f'  cancers   : events >= {MIN_EVENTS}')
    print(f'  split     : {N_FOLDS} folds inside each cancer type, stratified by event')
    print(f'  output    : {OUT_DIR}')
    print('=' * 80)

    encoder = build_model()
    encoder.load_state_dict(torch.load(os.path.join(ENCODER_DIR, 'best_autoencoder.pt'),
                                       map_location='cpu', weights_only=True))
    encoder.to(device).eval()
    for p in encoder.parameters():
        p.requires_grad = False

    bases, records = {}, []
    for split in ['train', 'validation', 'test']:
        base, keep, tmap, emap, ctmap = load_split(
            os.path.join(datasets_dir, split), CLINICAL_FILE, TIME_COL, EVENT_COL)
        bases[split] = base
        for p in keep:
            pat = base.patients[base.valid_idx[p]]
            records.append(dict(
                split=split, pos=p, patient=pat,
                cancer=str(ctmap.get(pat, 'NA')),
                time=float(tmap[pat]), event=float(emap[pat]),
            ))
    pool = pd.DataFrame(records)

    scaler = FederatedMinMaxScaler(modal_names=NORMALIZE_MODALITIES, device=device)
    _, tr_keep, _, _, _ = load_split(
        os.path.join(datasets_dir, 'train'), CLINICAL_FILE, TIME_COL, EVENT_COL)
    filler = DataLoader(
        Subset(bases['train'], tr_keep), batch_size=128,
        shuffle=False, num_workers=2, collate_fn=collate_fn,
    )
    scaler.fit_from_dataloader(filler)
    del filler

    names = feature_names(datasets_dir)
    os.makedirs(OUT_DIR, exist_ok=True)

    counts = (pool.groupby('cancer')
              .agg(n=('patient', 'size'), events=('event', 'sum'))
              .sort_values(['events', 'n'], ascending=False))
    cancer_types = [c for c in counts.index if counts.loc[c, 'events'] >= MIN_EVENTS]
    if not cancer_types:
        raise RuntimeError(f'no cancer type reaches {MIN_EVENTS} events')
    main_text = set(cancer_types[:N_MAIN_TEXT])
    print(f'\n  {len(cancer_types)} cancer types pass events>={MIN_EVENTS}; '
          f'main-text six: {", ".join(cancer_types[:N_MAIN_TEXT])}')
    print(f'  full list: {", ".join(cancer_types)}')
    if len(cancer_types) != EXPECTED_N_CANCERS:
        print(f'  [warn] {len(cancer_types)} types here vs expected {EXPECTED_N_CANCERS}')

    index_rows = []
    for cancer in cancer_types:
        sub = pool[pool.cancer == cancer].reset_index(drop=True)
        if len(sub) == 0 or sub.event.sum() < MIN_EVENTS:
            print(f'\n[skip] {cancer}: {len(sub)} patients, {int(sub.event.sum())} events')
            continue
        print(f'\n--- {cancer}: {len(sub)} patients, {int(sub.event.sum())} events ---')

        pairs = list(zip(sub.split.tolist(), sub.pos.tolist()))
        feats_all, mask_all = stack_grouped(pairs, bases, scaler, device)
        with torch.no_grad():
            _, z_all, _ = encoder(feats_all, mask_all)
        del feats_all, mask_all

        t_all = torch.tensor(sub.time.values, dtype=torch.float32, device=device)
        e_all = torch.tensor(sub.event.values, dtype=torch.float32, device=device)
        folds = assign_folds(sub.event.values.astype(int), N_FOLDS, SPLIT_SEED)

        pooled = {m: [] for m in MODAL_ORDER}
        pooled_feats = {m: [] for m in MODAL_ORDER}
        ref_sum = {m: None for m in MODAL_ORDER}
        ref_n = 0
        fold_topk = {m: [] for m in MODAL_ORDER}
        fold_rows, shares = [], []

        for f in range(N_FOLDS):
            te = np.flatnonzero(folds == f)
            tr = np.flatnonzero(folds != f)
            if len(te) < 10 or float(e_all[tr].sum()) < 10:
                print(f'  fold {f}: skipped ({len(te)} held-out patients)')
                continue

            tr_t = torch.as_tensor(tr, device=device)
            te_t = torch.as_tensor(te, device=device)
            head = fit_head(z_all[tr_t], t_all[tr_t], e_all[tr_t], device)
            with torch.no_grad():
                risk_tr = head(z_all[tr_t]).cpu().numpy()
                risk_te = head(z_all[te_t]).cpu().numpy()

            ci = c_index(sub.time.values[te], sub.event.values[te], risk_te)
            hi = te[risk_te > np.median(risk_te)]
            lo = tr[risk_tr <= np.median(risk_tr)]
            hi = np.random.RandomState(SEED + f).choice(
                hi, min(len(hi), MAX_EXPLAIN), replace=False)
            lo = np.random.RandomState(SEED + 100 + f).choice(
                lo, min(len(lo), N_BG), replace=False)

            print(f'  fold {f}: held-out C-index {ci:.4f} | explain {len(hi)} | reference {len(lo)}')

            attrs, f_hi, ref_mean = attribute_fold(
                encoder, head, [pairs[i] for i in hi], [pairs[i] for i in lo],
                bases, scaler, device)

            total = sum(np.abs(a).sum() for a in attrs)
            for k, m in enumerate(MODAL_ORDER):
                pooled[m].append(attrs[k])
                pooled_feats[m].append(f_hi[m])
                block = ref_mean[m].cpu().numpy() * len(lo)
                ref_sum[m] = block if ref_sum[m] is None else ref_sum[m] + block
                rank_score = np.abs(attrs[k].mean(axis=0))
                fold_topk[m].append(set(np.argsort(-rank_score)[:TOP_K].tolist()))
                shares.append(dict(fold=f, modality=m, share=float(np.abs(attrs[k]).sum() / total)))

            fold_rows.append(dict(fold=f, n_test=len(te), n_high=len(hi), n_ref=len(lo), c_index=ci))
            ref_n += len(lo)
            del attrs

        if not fold_rows:
            print('  no fold produced an attribution, skipped')
            continue

        pd.DataFrame(fold_rows).to_csv(os.path.join(OUT_DIR, f'shap_{cancer}_folds.csv'), index=False)
        pd.DataFrame(shares).to_csv(os.path.join(OUT_DIR, f'shap_{cancer}_modality_by_fold.csv'), index=False)
        pd.DataFrame(shares).groupby('modality', as_index=False).agg(
            share=('share', 'mean'), share_sd=('share', 'std')
        ).to_csv(os.path.join(OUT_DIR, f'shap_{cancer}_modality_summary.csv'), index=False)

        rows = []
        for k, m in enumerate(MODAL_ORDER):
            attr = np.concatenate(pooled[m], axis=0)
            feats = np.concatenate(pooled_feats[m], axis=0)
            mean_abs = np.abs(attr).mean(axis=0)
            mean_sgn = attr.mean(axis=0)
            coh = np.abs(mean_sgn) / np.maximum(mean_abs, 1e-12)
            order = np.argsort(-np.abs(mean_sgn))[:TOP_K]

            hits = np.zeros(attr.shape[1], dtype=int)
            for s_ in fold_topk[m]:
                for j in s_:
                    hits[j] += 1

            np.save(os.path.join(OUT_DIR, f'shap_{cancer}_{m}_values.npy'), attr[:, order].astype(np.float32))
            np.save(os.path.join(OUT_DIR, f'shap_{cancer}_{m}_features.npy'), feats[:, order].astype(np.float32))
            with open(os.path.join(OUT_DIR, f'shap_{cancer}_{m}_features.txt'), 'w', encoding='utf-8') as fh:
                fh.write('\n'.join(names[m][j] for j in order) + '\n')

            bg_mean = ref_sum[m] / max(ref_n, 1)
            cls_mean = feats[:, order].mean(axis=0)
            for r, j in enumerate(order):
                rows.append(dict(
                    rank=r + 1, modality=m, feature=names[m][j], feature_index=int(j),
                    mean_abs_shap=float(mean_abs[j]), mean_signed_shap=float(mean_sgn[j]),
                    coherence=float(coh[j]), n_folds_topk=int(hits[j]),
                    class_mean=float(cls_mean[r]), bg_mean=float(bg_mean[j]),
                    above_bg=bool(cls_mean[r] > bg_mean[j]),
                ))

        top = pd.DataFrame(rows)
        top.to_csv(os.path.join(OUT_DIR, f'shap_{cancer}_top{TOP_K}.csv'), index=False)

        index_rows.append(dict(
            cancer=cancer, n_patients=int(len(sub)), events=int(sub.event.sum()),
            n_folds=len(fold_rows), c_index_mean=float(np.nanmean([r['c_index'] for r in fold_rows])),
            n_explained=int(sum(r['n_high'] for r in fold_rows)),
            main_text=bool(cancer in main_text),
        ))
        pd.DataFrame(index_rows).to_csv(os.path.join(OUT_DIR, 'shap_index.csv'), index=False)

        print('\n  top 3 per modality, pooled over folds:')
        for m in MODAL_ORDER:
            for r in top[top.modality == m].head(3).itertuples():
                print(f'    {m:12s} {r.feature:22s} signed={r.mean_signed_shap:+.4f} '
                      f'coh={r.coherence:.2f} folds={r.n_folds_topk}/{N_FOLDS} above_bg={r.above_bg}')

    print(f'\nsaved -> {OUT_DIR}')


if __name__ == '__main__':
    main()

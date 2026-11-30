"""PAM50 subtype classification: GradientSHAP attribution of mRNA features."""

import os
import random
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
_CODE_DIR = os.path.dirname(_HERE)
for _p in (_HERE, _CODE_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import numpy as np
import pandas as pd
import torch
from captum.attr import GradientShap
from torch.utils.data import DataLoader

from FederatedMinMaxScaler import FederatedMinMaxScaler
from metabractest import (
    ACTIVE_MODALITIES, Classifier, LABEL_MAP_FILE, METABRIC_DIR, MODAL_ORDER,
    NORMALIZE_MODALITIES, NUM_CLASSES, TCGABRCASubtypeDataset, collate_fn,
)
from pre_training import build_model
from utils import RESULTS_DIR

SEED = 42

MODEL_ROOT = RESULTS_DIR
MODEL_DIR = os.path.join(MODEL_ROOT, 'fedavg_ae_only_restruct', 'global', 'metabric_finetuned')
OUT_DIR = os.path.join(MODEL_ROOT, 'pam50_shap_valtest')

EXPLAIN_SPLITS = ['validation', 'test']
CLASS_NAMES = {0: 'LumA', 1: 'LumB', 2: 'Her2', 3: 'Basal'}
REPORT_MODALITY = 'mRNA'

N_BG = 32
CHUNK = 6
N_SAMPLES = 64
STDEVS = 0.05
TOP_K = 20


def load_feature_names(modal_name, data_dir):
    path = os.path.join(data_dir, f'{modal_name}_aligned.csv')
    cols = pd.read_csv(path, nrows=0).columns.tolist()
    return [c.strip() for c in cols[1:]]


def load_split(split):
    return TCGABRCASubtypeDataset(
        data_dir=os.path.join(METABRIC_DIR, split),
        labels_file='labels.csv',
        label_map_file=LABEL_MAP_FILE,
        min_modals=1,
        target_col='PAM50_status',
    )


def modal_keep(device):
    keep = torch.zeros(len(MODAL_ORDER), device=device)
    for m in ACTIVE_MODALITIES:
        keep[MODAL_ORDER.index(m)] = 1.0
    return keep


def make_forward(ae, clf, class_idx, dims, device, active):
    inactive = [m for m in MODAL_ORDER if m not in active]

    def forward_fn(*inputs):
        *feats, mask = inputs
        n = feats[0].shape[0]
        batch = {active[i]: feats[i] for i in range(len(active))}
        for m in inactive:
            batch[m] = torch.zeros((n, dims[m]), device=device)
        ordered = {m: batch[m] for m in MODAL_ORDER}
        _, z, _ = ae(ordered, mask)
        return clf(z)[:, class_idx]

    return forward_fn


def main():
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    os.makedirs(OUT_DIR, exist_ok=True)
    active = [m for m in MODAL_ORDER if m in ACTIVE_MODALITIES]
    assert REPORT_MODALITY in active, f'{REPORT_MODALITY} not in {active}'

    print('=' * 70)
    print('PAM50 GradientSHAP attribution')
    print(f'  model : {MODEL_DIR}')
    print(f'  output: {OUT_DIR}')
    print(f'  report: {REPORT_MODALITY}   background per sample: {N_BG}')
    print('=' * 70)

    datasets = {s: load_split(s) for s in EXPLAIN_SPLITS}
    dims = datasets[EXPLAIN_SPLITS[0]].modal_dims
    names = {
        m: load_feature_names(m, os.path.join(METABRIC_DIR, EXPLAIN_SPLITS[0]))
        for m in active
    }

    flat, ys = [], []
    for s in EXPLAIN_SPLITS:
        ds = datasets[s]
        for i in range(len(ds)):
            flat.append((ds, i))
            ys.append(int(ds.labels[ds.valid_idx[i]]))
    ys = np.asarray(ys)
    print('[data] ' + f'{len(flat)} samples | '
          + ' '.join(f'{CLASS_NAMES[c]}={int((ys == c).sum())}' for c in range(NUM_CLASSES)))

    train_ds = datasets.get('train')
    if train_ds is None:
        train_ds = load_split('train')
    scaler = FederatedMinMaxScaler(modal_names=NORMALIZE_MODALITIES, device=device)
    scaler.fit_from_dataloader(DataLoader(
        train_ds, batch_size=64, shuffle=True, num_workers=2,
        collate_fn=collate_fn, drop_last=False))
    print('[data] scaler fitted on the training split')

    keep = modal_keep(device)

    def gather(sel):
        feats = {m: [] for m in MODAL_ORDER}
        masks = []
        for j in sel:
            ds, i = flat[j]
            s = ds[i]
            for m in MODAL_ORDER:
                feats[m].append(s[m])
            masks.append(s['mask'])
        batch = {m: torch.stack(feats[m], dim=0) for m in MODAL_ORDER}
        batch = scaler.transform_batch(batch)
        batch = {m: batch[m].to(device) for m in MODAL_ORDER}
        mask = torch.stack(masks, dim=0).to(device) * keep
        return batch, mask

    ae = build_model()
    ae.load_state_dict(torch.load(os.path.join(MODEL_DIR, 'best_autoencoder.pt'),
                                  map_location='cpu', weights_only=True))
    ae.to(device).eval()
    for p in ae.parameters():
        p.requires_grad = False

    clf = Classifier(latent_dim=256, num_classes=NUM_CLASSES).to(device)
    clf.load_state_dict(torch.load(os.path.join(MODEL_DIR, 'best_classifier.pt'),
                                   map_location='cpu', weights_only=True))
    clf.eval()
    for p in clf.parameters():
        p.requires_grad = False

    for c in range(NUM_CLASSES):
        ex_sel = np.where(ys == c)[0].tolist()
        bg_sel = np.where(ys != c)[0].tolist()
        if len(ex_sel) < 5:
            print(f'  [{CLASS_NAMES[c]}] {len(ex_sel)} samples, skipped')
            continue

        ex_batch, ex_mask = gather(ex_sel)
        bg_batch, _ = gather(bg_sel)
        n_ex = len(ex_sel)

        fwd = make_forward(ae, clf, c, dims, device, active)
        gs = GradientShap(fwd)

        chunks = []
        for start in range(0, n_ex, CHUNK):
            stop = min(start + CHUNK, n_ex)
            n_c = stop - start
            b_sel = np.random.choice(len(bg_sel), size=N_BG, replace=False)

            xr = {m: ex_batch[m][start:stop].repeat_interleave(N_BG, 0) for m in active}
            br = {m: bg_batch[m][b_sel].repeat(n_c, 1) for m in active}
            mr = ex_mask[start:stop].repeat_interleave(N_BG, 0)

            atts = gs.attribute(
                inputs=tuple(xr[m] for m in active),
                baselines=tuple(br[m] for m in active),
                additional_forward_args=(mr,),
                n_samples=N_SAMPLES,
                stdevs=STDEVS,
            )
            k = active.index(REPORT_MODALITY)
            a = atts[k].detach().float().view(n_c, N_BG, -1).mean(1)
            chunks.append(a.cpu().numpy())
            print(f'  [{CLASS_NAMES[c]}] {stop}/{n_ex}', end='\r')

        att = np.concatenate(chunks, axis=0)
        mean_sgn = att.mean(axis=0)
        mean_abs = np.abs(att).mean(axis=0)
        coherence = np.abs(mean_sgn) / np.maximum(mean_abs, 1e-12)

        class_mean = ex_batch[REPORT_MODALITY].mean(0).cpu().numpy()
        bg_mean = bg_batch[REPORT_MODALITY].mean(0).cpu().numpy()

        top = np.argsort(-np.abs(mean_sgn))[:TOP_K]

        tag = f'ig_pam50_shap_FedMO-Net_{CLASS_NAMES[c]}'
        np.save(os.path.join(OUT_DIR, f'{tag}_values.npy'), att[:, top].astype(np.float32))
        np.save(
            os.path.join(OUT_DIR, f'{tag}_features.npy'),
            ex_batch[REPORT_MODALITY][:, top].cpu().numpy().astype(np.float32),
        )
        with open(os.path.join(OUT_DIR, f'{tag}_genes.txt'), 'w', encoding='utf-8') as fh:
            fh.write('\n'.join(names[REPORT_MODALITY][j] for j in top))

        df = pd.DataFrame(dict(
            rank=np.arange(1, len(top) + 1),
            gene=[names[REPORT_MODALITY][j] for j in top],
            mean_signed_shap=mean_sgn[top],
            mean_abs_shap=mean_abs[top],
            coherence=coherence[top],
            class_mean=class_mean[top],
            bg_mean=bg_mean[top],
            above_bg=class_mean[top] > bg_mean[top],
        ))
        out = os.path.join(OUT_DIR, f'ig_pam50_shap_FedMO-Net_{CLASS_NAMES[c]}.csv')
        df.to_csv(out, index=False)

        print(f'\n  [{CLASS_NAMES[c]}] n={n_ex}  ->  {out}')
        print('    ' + f'{"gene":<10s} {"signed":>9s} {"|shap|":>9s} '
              f'{"coher":>6s} {"cls":>7s} {"bg":>7s}  above_bg')
        for r in df.itertuples():
            print(f'    {r.gene:<10s} {r.mean_signed_shap:+9.4f} '
                  f'{r.mean_abs_shap:9.4f} {r.coherence:6.2f} '
                  f'{r.class_mean:7.3f} {r.bg_mean:7.3f}  '
                  + ('yes' if r.above_bg else 'NO'))

    print('\nDone.')


if __name__ == '__main__':
    main()

"""MSI prediction: five-fold GradientSHAP feature attribution."""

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
import yaml
from captum.attr import GradientShap
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, train_test_split

from FederatedMinMaxScaler import FederatedMinMaxScaler
from msi_train_f1 import Classifier, NORMALIZE_MODALITIES, TCGAMsiDataset, make_loader
from pre_training import MODAL_ORDER, build_model
from utils import resolve_device, resolve_path

YAML_PATH = os.path.join(_HERE, 'config.yaml')

SEED = 42
N_SPLITS = 5
INNER_VAL_RATIO = 0.15

BASELINE_MODE = 'sampled'    # 'sampled' | 'pooled'
N_BG = 32
N_SAMPLES = 32
STDEVS = 0.05
CHUNK = 8

TOP_K = 20

EXPECTED_AUPRC = 0.9888
EXPECTED_AUC = 0.9964
REPRO_TOL = 0.005
STRICT_CHECK = True

MODAL_FILES = {
    'CNV': 'CNV_aligned.csv',
    'Methylation': 'Methylation_aligned.csv',
    'miRNA': 'miRNA_aligned.csv',
    'mRNA': 'mRNA_aligned.csv',
    'Mutation': 'Mutation_aligned.csv',
}


def load_feature_names(modal_name, data_dir):
    path = os.path.join(data_dir, MODAL_FILES[modal_name])
    cols = pd.read_csv(path, nrows=0).columns.tolist()
    return [c.strip() for c in cols[1:]]


def gather_scaled(dataset, scaler, idx, device):
    feats = {m: [] for m in MODAL_ORDER}
    masks = []
    for i in idx:
        s = dataset[i]
        for m in MODAL_ORDER:
            feats[m].append(s[m])
        masks.append(s['mask'])

    batch = {m: torch.stack(feats[m], dim=0) for m in MODAL_ORDER}
    batch = scaler.transform_batch(batch)
    batch = {m: batch[m].to(device) for m in MODAL_ORDER}
    mask = torch.stack(masks, dim=0).to(device)
    return batch, mask


def _mean_over_rows(batch, mask, rows):
    out = {}
    for k, m in enumerate(MODAL_ORDER):
        present = rows & mask[:, k].bool()
        assert int(present.sum().item()) > 0, f'baseline has no sample with {m}'
        out[m] = batch[m][present].mean(dim=0, keepdim=True)
    return out


def build_reference(dataset, scaler, fit_idx, labels, device):
    """Build GradientSHAP background from non-MSI-H samples of the fit split."""
    neg_idx = [i for i in fit_idx if labels[i] == 0]
    batch, mask = gather_scaled(dataset, scaler, neg_idx, device)
    pooled = _mean_over_rows(
        batch, mask, torch.ones(len(neg_idx), dtype=torch.bool, device=device))
    print(f'    pooled reference from {len(neg_idx)} non-MSI-H fit samples')

    if BASELINE_MODE == 'pooled':
        return pooled, pooled

    rng = np.random.RandomState(SEED)
    rows = rng.choice(len(neg_idx), size=min(N_BG, len(neg_idx)), replace=False)
    ref, n_fallback = {}, {}
    for k, m in enumerate(MODAL_ORDER):
        block = batch[m][rows].clone()
        absent = (mask[rows, k] == 0)
        n_absent = int(absent.sum().item())
        if n_absent > 0:
            block[absent] = pooled[m].expand(n_absent, -1)
            n_fallback[m] = n_absent
        ref[m] = block
    print(f'    sampled reference from {len(rows)} single-patient profiles')
    if n_fallback:
        print(f'    note: reference(s) missing a modality use the pooled mean '
              f'for it: {n_fallback}')
    return ref, pooled


def predict_logits(ae, probe, batch, mask):
    with torch.no_grad():
        _, z, _ = ae(batch, mask)
        return probe(z).squeeze(1)


def make_forward_fn(ae, probe):
    def forward_fn(*inputs):
        *feats, mask = inputs
        # Insertion order must match MODAL_ORDER because AutoEncoder.encode indexes batch_mask[:, m]
        batch = {MODAL_ORDER[i]: feats[i] for i in range(len(MODAL_ORDER))}
        _, z, _ = ae(batch, mask)
        return probe(z).squeeze(1)
    return forward_fn


def reproduce_folds(dataset, y):
    ct = dataset.cancer_types_valid()
    if ct is not None:
        strata = np.array([f'{c}_{l}' for c, l in zip(ct, y)])
        if int(pd.Series(strata).value_counts().min()) < N_SPLITS:
            strata = y
    else:
        strata = y
    skf = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED)
    return list(skf.split(np.zeros(len(y)), strata)), ct


def split_fit_inner(train_idx, y, ct):
    y_tr = y[train_idx]
    if ct is not None:
        strata_tr = np.array([f'{c}_{l}' for c, l in zip(ct[train_idx], y_tr)])
        if pd.Series(strata_tr).value_counts().min() < 2:
            strata_tr = y_tr
    else:
        strata_tr = y_tr
    fit_idx, inner_idx = train_test_split(
        train_idx, test_size=INNER_VAL_RATIO, random_state=SEED, stratify=strata_tr)
    return fit_idx, inner_idx


def rank_stats(attr):
    mean_abs = np.abs(attr).mean(axis=0)
    mean_sgn = attr.mean(axis=0)
    rank_score = np.abs(mean_sgn)
    coherence = np.abs(mean_sgn) / np.maximum(mean_abs, 1e-12)
    return rank_score, mean_abs, mean_sgn, coherence


def main():
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)

    with open(YAML_PATH, 'rb') as f:
        config = yaml.load(f.read(), Loader=yaml.FullLoader)

    device = torch.device(resolve_device(config.get('device', {}).get('global', 'cuda')))
    hypers = config['msi_task']
    data_dir = resolve_path(hypers['datasets_dir'])
    pretrain_dir = resolve_path(hypers['pretrain_model_dir'])
    labels_file = hypers.get('labels_file', 'labels_msi.csv')
    dropout = hypers.get('dropout', 0.5)

    out_dir = os.path.join(pretrain_dir, 'msi_task', 'shap_attribution')
    os.makedirs(out_dir, exist_ok=True)

    print('=' * 68)
    print('MSI GradientSHAP attribution')
    print(f'  data      : {data_dir}')
    print(f'  pretrained: {pretrain_dir}')
    print(f'  output    : {out_dir}')
    print(f'  reference : {BASELINE_MODE}  (n_bg={N_BG}, '
          f'n_samples={N_SAMPLES}, stdevs={STDEVS})')
    print('=' * 68)

    dataset = TCGAMsiDataset(data_dir=data_dir, labels_file=labels_file, min_modals=1)
    y = dataset.labels_valid()
    n_pos = int((y == 1).sum())
    n_neg = int((y == 0).sum())
    print(f'[data] {len(dataset)} samples | MSI-H={n_pos} non-MSI-H={n_neg}')

    modal_cols = {m: load_feature_names(m, data_dir) for m in MODAL_ORDER}
    for m in MODAL_ORDER:
        assert len(modal_cols[m]) == dataset.modal_dims[m], \
            f'{m}: feature-name count != matrix width'
    print('[data] feature names: ' + ', '.join(f'{m}={len(modal_cols[m])}' for m in MODAL_ORDER))

    splits, ct = reproduce_folds(dataset, y)

    ae = build_model()
    ae_path = os.path.join(pretrain_dir, 'best_autoencoder.pt')
    assert os.path.exists(ae_path), f'missing pretrained encoder: {ae_path}'
    ae.load_state_dict(torch.load(ae_path, map_location='cpu', weights_only=True))
    ae.to(device).eval()
    for p in ae.parameters():
        p.requires_grad = False
    print(f'[model] encoder loaded: {ae_path}')

    repro_rows = []
    per_sample_rows = []
    pooled = {m: [] for m in MODAL_ORDER}
    pooled_feats = {m: [] for m in MODAL_ORDER}
    fold_topk = {m: [] for m in MODAL_ORDER}
    modality_rows = []

    for fold_id, (train_idx, val_idx) in enumerate(splits):
        print(f'\n{"=" * 68}')
        print(f'Fold {fold_id}  (train={len(train_idx)}, holdout={len(val_idx)})')
        print('=' * 68)

        fit_idx, _ = split_fit_inner(train_idx, y, ct)
        print(f'  fit={len(fit_idx)}  inner_val={len(train_idx) - len(fit_idx)}')

        scaler = FederatedMinMaxScaler(modal_names=NORMALIZE_MODALITIES, device=device)
        fit_loader = make_loader(
            dataset, fit_idx, hypers.get('train_batch_size', 32), False, num_workers=2)
        scaler.fit_from_dataloader(fit_loader)
        print('  scaler fitted on the fit split')

        probe_path = os.path.join(pretrain_dir, 'msi_task', f'best_model_f{fold_id}.pt')
        assert os.path.exists(probe_path), f'missing probe: {probe_path}'
        probe = Classifier(latent_dim=256, dropout=dropout).to(device)
        probe.load_state_dict(torch.load(probe_path, map_location=device, weights_only=True))
        probe.eval()
        for p in probe.parameters():
            p.requires_grad = False
        print(f'  probe loaded: {probe_path}')

        val_batch, val_mask = gather_scaled(dataset, scaler, val_idx, device)
        val_logits = predict_logits(ae, probe, val_batch, val_mask)
        val_prob = torch.sigmoid(val_logits).cpu().numpy()
        y_val = y[val_idx]
        auc = roc_auc_score(y_val, val_prob)
        auprc = average_precision_score(y_val, val_prob)
        print(f'  [gate] holdout auc={auc:.4f}  auprc={auprc:.4f}')
        repro_rows.append(dict(fold=fold_id, auc=auc, auprc=auprc))
        del val_batch, val_mask, val_logits, val_prob

        ex_idx = [int(i) for i in val_idx if y[i] == 1]
        if len(ex_idx) == 0:
            print('  WARN: no MSI-H sample in this hold-out fold, skipped')
            continue
        print(f'  explain set: {len(ex_idx)} MSI-H hold-out samples')

        print('  building reference (non-MSI-H, fit split):')
        ref, ref_pooled = build_reference(dataset, scaler, fit_idx, y, device)

        ex_batch, ex_mask = gather_scaled(dataset, scaler, ex_idx, device)
        n_ex = len(ex_idx)
        missing = {m: int((ex_mask[:, k] == 0).sum().item()) for k, m in enumerate(MODAL_ORDER)}
        if any(missing.values()):
            print(f'  note: absent modalities in explain set {missing} '
                  '(attribution is exactly 0 for those entries)')

        forward_fn = make_forward_fn(ae, probe)
        gs = GradientShap(forward_fn)
        n_ref = ref[MODAL_ORDER[0]].shape[0]

        if n_ref == 1:
            base = {m: ref[m].expand(n_ex, -1).contiguous() for m in MODAL_ORDER}
            a_r = gs.attribute(
                inputs=tuple(ex_batch[m] for m in MODAL_ORDER),
                baselines=tuple(base[m] for m in MODAL_ORDER),
                additional_forward_args=(ex_mask,),
                n_samples=N_SAMPLES,
                stdevs=STDEVS,
            )
            atts = [a.detach().cpu().numpy() for a in a_r]
            baseline_logit = predict_logits(ae, probe, base, ex_mask).cpu().numpy()
        else:
            chunks = []
            for start in range(0, n_ex, CHUNK):
                stop = min(start + CHUNK, n_ex)
                n_c = stop - start
                xr = {m: ex_batch[m][start:stop].repeat_interleave(n_ref, 0) for m in MODAL_ORDER}
                br = {m: ref[m].repeat(n_c, 1) for m in MODAL_ORDER}
                mr = ex_mask[start:stop].repeat_interleave(n_ref, 0)
                a_r = gs.attribute(
                    inputs=tuple(xr[m] for m in MODAL_ORDER),
                    baselines=tuple(br[m] for m in MODAL_ORDER),
                    additional_forward_args=(mr,),
                    n_samples=N_SAMPLES,
                    stdevs=STDEVS,
                )
                a_r = [a.detach().cpu().numpy().reshape(n_c, n_ref, -1) for a in a_r]
                chunks.append([a.mean(axis=1) for a in a_r])
                print(f'    ... {stop}/{n_ex}', end='\r')
            print()
            atts = [np.concatenate([c[k] for c in chunks], axis=0) for k in range(len(MODAL_ORDER))]

            f_b = np.zeros(n_ex)
            for start in range(0, n_ex, CHUNK):
                stop = min(start + CHUNK, n_ex)
                n_c = stop - start
                br = {m: ref[m].repeat(n_c, 1) for m in MODAL_ORDER}
                mr = ex_mask[start:stop].repeat_interleave(n_ref, 0)
                lb = predict_logits(ae, probe, br, mr).cpu().numpy()
                f_b[start:stop] = lb.reshape(n_c, n_ref).mean(axis=1)
            baseline_logit = f_b

        f_x = predict_logits(ae, probe, ex_batch, ex_mask).cpu().numpy()
        sh_sum = np.zeros(n_ex)
        for k in range(len(MODAL_ORDER)):
            sh_sum += atts[k].sum(axis=1)
        gap = sh_sum - (f_x - baseline_logit)
        scale = np.abs(f_x - baseline_logit).mean() + 1e-12
        print(f'  [gate] completeness max|gap|={np.abs(gap).max():.2e}  '
              f'mean|gap|/mean|f(x)-f(b)|={np.abs(gap).mean() / scale:.2e}')

        sum_abs = np.stack([np.abs(a).sum(axis=1) for a in atts], axis=1)
        sum_sgn = np.stack([a.sum(axis=1) for a in atts], axis=1)
        mean_abs = np.stack([np.abs(a).mean(axis=1) for a in atts], axis=1)
        share = sum_abs / np.maximum(sum_abs.sum(axis=1, keepdims=True), 1e-12)

        for k, m in enumerate(MODAL_ORDER):
            modality_rows.append(dict(
                fold=fold_id, modality=m,
                sum_abs=float(sum_abs[:, k].mean()),
                sum_signed=float(sum_sgn[:, k].mean()),
                mean_abs_per_feature=float(mean_abs[:, k].mean()),
                share_abs=float(share[:, k].mean()),
                n_explain=n_ex,
            ))
            print(f'    {m:12s} sum|SHAP|={sum_abs[:, k].mean():9.4f}  '
                  f'sum_signed={sum_sgn[:, k].mean():+9.4f}  '
                  f'share={share[:, k].mean() * 100:5.2f}%')

        patients = [dataset.patients[dataset.valid_idx[i]] for i in ex_idx]
        for r in range(n_ex):
            row = dict(patient=patients[r], fold=fold_id,
                       logit=float(f_x[r]), label=int(y[ex_idx[r]]))
            for k, m in enumerate(MODAL_ORDER):
                row[f'{m}_sum_abs'] = float(sum_abs[r, k])
                row[f'{m}_sum_signed'] = float(sum_sgn[r, k])
                row[f'{m}_share'] = float(share[r, k])
            per_sample_rows.append(row)

        for k, m in enumerate(MODAL_ORDER):
            pooled[m].append(atts[k])
            pooled_feats[m].append(ex_batch[m].detach().cpu().numpy())
            rank_score, _, _, _ = rank_stats(atts[k])
            fold_topk[m].append(set(np.argsort(-rank_score)[:TOP_K].tolist()))

        print(f'  fold {fold_id} done')

    repro = pd.DataFrame(repro_rows)
    repro.to_csv(os.path.join(out_dir, 'shap_reproduction_check.csv'), index=False)
    got_auprc = repro['auprc'].mean()
    got_auc = repro['auc'].mean()
    print('\n' + '=' * 68)
    print('Reproduction gate')
    print('=' * 68)
    print(f'  auprc {got_auprc:.4f} +/- {repro["auprc"].std(ddof=1):.4f} '
          f'(expected: {EXPECTED_AUPRC:.4f})')
    print(f'  auc   {got_auc:.4f} +/- {repro["auc"].std(ddof=1):.4f} '
          f'(expected: {EXPECTED_AUC:.4f})')
    ok = (abs(got_auprc - EXPECTED_AUPRC) <= REPRO_TOL
          and abs(got_auc - EXPECTED_AUC) <= REPRO_TOL)
    if not ok:
        msg = (f'[GATE] reproduced metrics deviate beyond {REPRO_TOL:.3f}. '
               'Set STRICT_CHECK = False if running on a different checkpoint.')
        print(msg)
        if STRICT_CHECK:
            raise SystemExit(msg)
    else:
        print('  PASS')

    mod_df = pd.DataFrame(modality_rows)
    mod_df.to_csv(os.path.join(out_dir, 'shap_modality_by_fold.csv'), index=False)

    print('\n' + '=' * 68)
    print('Modality level (mean over folds)')
    print('=' * 68)
    summary = mod_df.groupby('modality', sort=False).agg(
        sum_abs_mean=('sum_abs', 'mean'),
        sum_abs_sd=('sum_abs', 'std'),
        sum_signed_mean=('sum_signed', 'mean'),
        sum_signed_sd=('sum_signed', 'std'),
        mean_abs_per_feature=('mean_abs_per_feature', 'mean'),
        share_abs_mean=('share_abs', 'mean'),
        share_abs_sd=('share_abs', 'std'),
    ).reindex(MODAL_ORDER)
    summary['share_abs_pct'] = summary['share_abs_mean'] * 100
    summary.to_csv(os.path.join(out_dir, 'shap_modality_summary.csv'))

    print(f'  {"modality":12s} {"sum|SHAP|":>10s} {"sum_signed":>12s} '
          f'{"mean|SHAP|/feat":>16s} {"share":>8s}')
    for m in MODAL_ORDER:
        r = summary.loc[m]
        print(f'  {m:12s} {r["sum_abs_mean"]:10.4f} '
              f'{r["sum_signed_mean"]:+12.4f} '
              f'{r["mean_abs_per_feature"]:16.3e} '
              f'{r["share_abs_pct"]:7.2f}%')

    pd.DataFrame(per_sample_rows).to_csv(
        os.path.join(out_dir, 'shap_per_sample_modality.csv'), index=False)

    print('\n' + '=' * 68)
    print(f'Feature level (top {TOP_K} per modality, ranked by |mean signed SHAP|)')
    print('=' * 68)
    for m in MODAL_ORDER:
        attr = np.concatenate(pooled[m], axis=0)
        feats = np.concatenate(pooled_feats[m], axis=0)
        rank_score, mean_abs, mean_sgn, coh = rank_stats(attr)
        order = np.argsort(-rank_score)
        top = order[:TOP_K]

        hits = np.zeros(len(modal_cols[m]), dtype=int)
        for s in fold_topk[m]:
            for j in s:
                hits[j] += 1

        names = modal_cols[m]
        cls_mean = feats[:, top].mean(axis=0)
        bg_mean = ref_pooled[m].squeeze(0).detach().cpu().numpy()[top]
        out = pd.DataFrame(dict(
            rank=np.arange(1, TOP_K + 1),
            feature_name=[names[j] for j in top],
            feature_index=top,
            mean_abs_shap=mean_abs[top],
            mean_signed_shap=mean_sgn[top],
            coherence=coh[top],
            n_folds_topk=hits[top],
            class_mean=cls_mean,
            bg_mean=bg_mean,
            above_bg=cls_mean > bg_mean,
        ))
        out.to_csv(os.path.join(out_dir, f'shap_top{TOP_K}_{m}.csv'), index=False)

        np.save(os.path.join(out_dir, f'shap_{m}_values.npy'), attr[:, top].astype(np.float32))
        np.save(os.path.join(out_dir, f'shap_{m}_features.npy'), feats[:, top].astype(np.float32))
        with open(os.path.join(out_dir, f'shap_{m}_probes.txt'), 'w', encoding='utf-8') as fh:
            fh.write('\n'.join(names[j] for j in top))

        print(f'  [{m}] n={attr.shape[0]} samples, {attr.shape[1]} features')
        print(f'       top5: {", ".join(names[j] for j in top[:5])}')

    print(f'\nDone. Outputs written to {out_dir}')


if __name__ == '__main__':
    main()

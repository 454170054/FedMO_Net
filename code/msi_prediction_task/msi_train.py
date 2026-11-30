import copy
import os
import random
import sys
import warnings
from collections import OrderedDict

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import yaml
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.utils.class_weight import compute_class_weight
from torch.utils.data import DataLoader, Dataset, Subset

_HERE = os.path.dirname(os.path.abspath(__file__))
_CODE_DIR = os.path.dirname(_HERE)
for _p in (_HERE, _CODE_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from FederatedMinMaxScaler import FederatedMinMaxScaler
from pre_training import build_model
from utils import resolve_device, resolve_path

warnings.filterwarnings("ignore")

SEED = 42
N_SPLITS = 5

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)

MODAL_ORDER = ['CNV', 'Methylation', 'miRNA', 'mRNA', 'Mutation']
NORMALIZE_MODALITIES = ['CNV', 'Methylation', 'miRNA', 'mRNA']


class TCGAMsiDataset(Dataset):
    MODAL_FILES = {
        'CNV': 'CNV_aligned.csv',
        'Methylation': 'Methylation_aligned.csv',
        'miRNA': 'miRNA_aligned.csv',
        'mRNA': 'mRNA_aligned.csv',
        'Mutation': 'Mutation_aligned.csv',
    }
    MODAL_ORDER = ['CNV', 'Methylation', 'miRNA', 'mRNA', 'Mutation']
    MASK_FILE = 'mask.csv'

    def __init__(self, data_dir, labels_file='labels_msi.csv', min_modals=1):
        self.data_dir = data_dir
        self.min_modals = min_modals

        lab_path = os.path.join(data_dir, labels_file)
        lab_df = pd.read_csv(lab_path, index_col=0)
        lab_df.index = lab_df.index.astype(str)
        assert 'label' in lab_df.columns, \
            f"labels file must contain 'label' column, got {lab_df.columns.tolist()}"
        self.patients = list(lab_df.index)
        self.labels = lab_df['label'].astype(int).values
        self.cancer_type = (lab_df['cancer_type'].values
                            if 'cancer_type' in lab_df.columns else None)
        self.num_classes = 2

        mask_path = os.path.join(data_dir, self.MASK_FILE)
        mdf = pd.read_csv(mask_path, index_col=0)
        mdf.index = mdf.index.astype(str)
        missing_cols = [c for c in self.MODAL_ORDER if c not in mdf.columns]
        assert not missing_cols, \
            f"{self.MASK_FILE} missing columns {missing_cols}, has {mdf.columns.tolist()}"
        mdf = mdf[self.MODAL_ORDER].reindex(self.patients)
        assert not mdf.isnull().values.any(), \
            f"{self.MASK_FILE} missing samples from labels, check alignment"
        self.mask = mdf.values.astype(np.float32)

        self.modals = {}
        self.modal_dims = {}
        for mod_name in self.MODAL_ORDER:
            fpath = os.path.join(data_dir, self.MODAL_FILES[mod_name])
            df = pd.read_csv(fpath, index_col=0)
            df.index = df.index.astype(str)
            df = df.reindex(self.patients)
            self.modals[mod_name] = df.values.astype(np.float32)
            self.modal_dims[mod_name] = df.shape[1]

        modal_count = self.mask.sum(axis=1)
        valid = (modal_count >= min_modals) & (self.labels >= 0)
        self.valid_idx = np.where(valid)[0]

        self.zero_cache = {
            m: np.zeros(self.modal_dims[m], dtype=np.float32) for m in self.MODAL_ORDER
        }

    def __len__(self):
        return len(self.valid_idx)

    def labels_valid(self):
        return self.labels[self.valid_idx]

    def cancer_types_valid(self):
        return None if self.cancer_type is None else self.cancer_type[self.valid_idx]

    def __getitem__(self, idx):
        real_idx = self.valid_idx[idx]
        patient = self.patients[real_idx]
        mask = self.mask[real_idx]

        sample = {}
        for i, mod_name in enumerate(self.MODAL_ORDER):
            feat = self.modals[mod_name][real_idx] if mask[i] == 1 else self.zero_cache[mod_name]
            sample[mod_name] = torch.from_numpy(feat.copy())

        sample['label'] = int(self.labels[real_idx])
        sample['mask'] = torch.from_numpy(mask.copy())
        sample['patient'] = patient
        return sample


def collate_fn(batch):
    modalities = ['CNV', 'Methylation', 'miRNA', 'mRNA', 'Mutation']
    batch_data = {m: torch.stack([s[m] for s in batch], dim=0) for m in modalities}
    batch_mask = torch.stack([s['mask'] for s in batch], dim=0)
    batch_label = torch.tensor([s['label'] for s in batch], dtype=torch.long)
    batch_patient = [s['patient'] for s in batch]
    return batch_data, batch_mask, batch_label, batch_patient


class Classifier(nn.Module):
    def __init__(self, latent_dim=256, dropout=0.5):
        super().__init__()
        self.classifier = nn.Sequential(
            nn.Linear(latent_dim, 64),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(64, 1),
        )

    def forward(self, z):
        return self.classifier(z)


class MsiTask:
    def __init__(self, hypers, train_loader, val_loader, autoencoder, scaler,
                 device='cuda', earlystopping=10, class_weights=None, dropout=0.5):
        self.hypers = hypers
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.autoencoder = autoencoder
        self.scaler = scaler
        self.device = device
        if class_weights is not None:
            pos_weight = torch.tensor(
                class_weights[1] / class_weights[0], dtype=torch.float32, device=device)
            self.criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
        else:
            self.criterion = nn.BCEWithLogitsLoss()
        self.best_model = OrderedDict()
        self.earlystopping = earlystopping
        self.classifier = Classifier(latent_dim=256, dropout=dropout).to(self.device)

    def fit(self):
        epochs = self.hypers['epochs']
        lr = self.hypers['lr']
        weight_decay = self.hypers.get('weight_decay', 1e-3)
        nums = 0

        self.autoencoder.eval()
        for param in self.autoencoder.parameters():
            param.requires_grad = False

        optimizer = torch.optim.AdamW(
            self.classifier.parameters(), lr=lr, weight_decay=weight_decay)

        best_auprc = -1.0
        for epoch in range(epochs):
            self.classifier.train()
            total_loss = 0

            for batch_data, batch_mask, batch_label, _ in self.train_loader:
                batch_data = self.scaler.transform_batch(batch_data)
                for key, value in batch_data.items():
                    batch_data[key] = value.to(self.device)
                batch_mask = batch_mask.to(self.device)
                labels = batch_label.to(self.device).long()
                if labels.dim() > 1:
                    labels = labels.squeeze(-1)
                labels_bce = labels.float().unsqueeze(1)

                optimizer.zero_grad()
                with torch.no_grad():
                    _, z, _ = self.autoencoder(batch_data, batch_mask)
                logits = self.classifier(z)
                loss = self.criterion(logits, labels_bce)

                loss.backward()
                optimizer.step()

                total_loss += loss.item()

            val_auc, val_auprc, val_loss = self.test(self.val_loader)
            if val_auprc > best_auprc:
                best_auprc = val_auprc
                self.best_model['classifier'] = copy.deepcopy(self.classifier.state_dict())
                print(f"[best] best_auprc={best_auprc:.4f}")
                nums = 0
            else:
                nums += 1
            if nums >= self.earlystopping:
                break
            print(
                f"Epoch: {epoch}, "
                f"train_loss:{total_loss / len(self.train_loader):.4f}, "
                f"val_loss:{val_loss / len(self.val_loader):.4f}, "
                f"val_auc:{val_auc:.4f}, "
                f"val_auprc:{val_auprc:.4f}"
            )
        return best_auprc

    def test(self, test_loader):
        self.autoencoder.eval()
        self.classifier.eval()
        with torch.no_grad():
            all_y, all_prob = [], []
            total_loss = 0
            for batch_data, batch_mask, batch_label, _ in test_loader:
                batch_data = self.scaler.transform_batch(batch_data)
                for key, value in batch_data.items():
                    batch_data[key] = value.to(self.device)
                batch_mask = batch_mask.to(self.device)
                labels = batch_label.to(self.device).long()
                if labels.dim() > 1:
                    labels = labels.squeeze(-1)
                labels_bce = labels.float().unsqueeze(1)

                _, z, _ = self.autoencoder(batch_data, batch_mask)
                logits = self.classifier(z)
                loss = self.criterion(logits, labels_bce)

                probs = torch.sigmoid(logits).squeeze(1)
                total_loss += loss.item()
                all_y.extend(labels.tolist())
                all_prob.extend(probs.tolist())

            auc = roc_auc_score(all_y, all_prob) if len(set(all_y)) > 1 else float('nan')
            auprc = average_precision_score(all_y, all_prob) if len(set(all_y)) > 1 else float('nan')
            self.last_y = all_y
            self.last_prob = all_prob
            return auc, auprc, total_loss


def make_loader(dataset, indices, batch_size, shuffle, num_workers=2):
    return DataLoader(
        Subset(dataset, indices.tolist()),
        batch_size=batch_size, shuffle=shuffle,
        num_workers=num_workers, collate_fn=collate_fn, drop_last=False,
    )


def run_fold(fold_id, train_idx, val_idx, dataset, hypers, device,
             pretrain_model_dir, num_workers=2):
    autoencoder = build_model()
    pretrain_path = os.path.join(pretrain_model_dir, 'best_autoencoder.pt')
    if os.path.exists(pretrain_path):
        print(f"loaded pretrained autoencoder: {pretrain_path}")
        a_weights = torch.load(pretrain_path, map_location='cpu', weights_only=True)
        autoencoder.load_state_dict(a_weights)
    else:
        print("WARN: pretrained weights NOT found, training from scratch")
    autoencoder.to(device)

    inner_ratio = hypers.get('inner_val_ratio', 0.15)
    y_tr = dataset.labels_valid()[train_idx]
    ct_all = dataset.cancer_types_valid()
    if ct_all is not None:
        strata_tr = np.array([f"{c}_{l}" for c, l in zip(ct_all[train_idx], y_tr)])
        if pd.Series(strata_tr).value_counts().min() < 2:
            strata_tr = y_tr
    else:
        strata_tr = y_tr
    fit_idx, inner_idx = train_test_split(
        train_idx, test_size=inner_ratio, random_state=SEED, stratify=strata_tr)

    scaler = FederatedMinMaxScaler(modal_names=NORMALIZE_MODALITIES, device=device)
    fit_loader = make_loader(dataset, fit_idx, hypers.get('train_batch_size'), True, num_workers)
    inner_loader = make_loader(dataset, inner_idx, hypers.get('val_batch_size'), False, num_workers)
    val_loader = make_loader(dataset, val_idx, hypers.get('val_batch_size'), False, num_workers)
    scaler.fit_from_dataloader(fit_loader)

    if hypers.get('use_class_weight', True):
        cw = compute_class_weight(
            'balanced', classes=np.array([0, 1]), y=dataset.labels_valid()[fit_idx])
    else:
        cw = None

    use_es = hypers.get('use_early_stopping', True)
    patience = hypers['earlystopping'] if use_es else hypers['epochs']
    print(f"[Fold {fold_id}] early_stopping={use_es} patience={patience} | "
          f"fit={len(fit_idx)} inner_val={len(inner_idx)} holdout={len(val_idx)}")

    task = MsiTask(
        hypers, fit_loader, inner_loader, autoencoder, scaler,
        device=device, earlystopping=patience,
        class_weights=cw, dropout=hypers.get('dropout', 0.5),
    )
    best_auprc = task.fit()

    task.classifier.load_state_dict(task.best_model['classifier'])
    auc, auprc, _ = task.test(val_loader)
    print(f"[Fold {fold_id}] HOLDOUT auc={auc:.4f} auprc={auprc:.4f}")
    save_dir = os.path.join(pretrain_model_dir, 'msi_task')
    os.makedirs(save_dir, exist_ok=True)
    torch.save(task.best_model['classifier'], os.path.join(save_dir, f"best_model_f{fold_id}.pt"))
    return (dict(auc=auc, auprc=auprc), best_auprc, task.best_model, np.array(task.last_prob))


if __name__ == '__main__':
    yaml_path = os.path.join(_HERE, 'config.yaml')
    with open(yaml_path, 'rb') as f:
        config = yaml.load(f.read(), Loader=yaml.FullLoader)

    device = resolve_device(config.get('device', {}).get('global', 'cuda'))
    hypers = config.get('msi_task', config.get('metastasis_task'))
    datasets_dir = resolve_path(hypers['datasets_dir'])
    pretrain_model_dir = resolve_path(hypers['pretrain_model_dir'])
    labels_file = hypers.get('labels_file', 'labels_msi.csv')
    n_splits = hypers.get('n_splits', N_SPLITS)

    full_dataset = TCGAMsiDataset(data_dir=datasets_dir, labels_file=labels_file, min_modals=1)
    y = full_dataset.labels_valid()

    print(f"Total valid samples: {len(full_dataset)} | "
          f"MSI-H={int((y == 1).sum())} non-MSI-H={int((y == 0).sum())}")

    ct = full_dataset.cancer_types_valid()
    if ct is not None:
        strata = np.array([f"{c}_{l}" for c, l in zip(ct, y)])
        counts = pd.Series(strata).value_counts()
        if int(counts.min()) >= n_splits:
            print(f"Stratify by (cancer_type, label): {counts.to_dict()}")
        else:
            print(f"WARN: smallest (cancer_type,label) stratum = {int(counts.min())} < n_splits; "
                  "fall back to label-only stratification")
            strata = y
    else:
        strata = y

    results = []
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=SEED)
    for fold_id, (tr, va) in enumerate(skf.split(np.zeros(len(y)), strata)):
        print(f"\n===== Fold {fold_id} (train={len(tr)}, val={len(va)}) =====")
        metrics, _, _, _ = run_fold(
            fold_id, tr, va, full_dataset, hypers, device, pretrain_model_dir)
        metrics['fold'] = fold_id
        results.append(metrics)

    res_df = pd.DataFrame(results)[['fold', 'auc', 'auprc']]
    print("\n========== CV Summary ==========")
    print(f"auc      : {res_df['auc'].mean():.4f} +/- {res_df['auc'].std(ddof=1):.4f}")
    print(f"auprc    : {res_df['auprc'].mean():.4f} +/- {res_df['auprc'].std(ddof=1):.4f}")

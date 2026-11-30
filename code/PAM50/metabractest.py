"""
Fine-tune a pretrained encoder on the METABRIC training split (mRNA, CNV, Mutation),
use the validation split for early stopping, and evaluate on the held-out test split.
"""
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
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from torch.utils.data import DataLoader, Dataset

_HERE = os.path.dirname(os.path.abspath(__file__))
_CODE_DIR = os.path.dirname(_HERE)
for _p in (_HERE, _CODE_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from FederatedMinMaxScaler import FederatedMinMaxScaler
from pre_training import build_model
from utils import DATASETS_DIR, RESULTS_DIR, resolve_device

warnings.filterwarnings("ignore")

SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)

MODAL_ORDER = ['CNV', 'Methylation', 'miRNA', 'mRNA', 'Mutation']
NORMALIZE_MODALITIES = ['CNV', 'Methylation', 'miRNA', 'mRNA']

ACTIVE_MODALITIES = ['CNV', 'mRNA', 'Mutation']
ACTIVE_IDX = [MODAL_ORDER.index(m) for m in ACTIVE_MODALITIES]

METABRIC_DIR = os.path.join(
    DATASETS_DIR, 'pancanAtlas', 'cleaned', 'brca_subtype', 'metabric_brca_3m'
)
LABEL_MAP_FILE = os.path.join(METABRIC_DIR, 'subtype_label_mapping.csv')
PRETRAIN_MODEL_DIR = os.path.join(RESULTS_DIR, 'pretrain')

LR = 1e-3
BATCH_SIZE = 64

EPOCHS = 60
EARLYSTOPPING = 10
WEIGHT_DECAY = 1e-4
ENCODER_LR_SCALE = 0.1
NUM_CLASSES = 4


class TCGABRCASubtypeDataset(Dataset):
    """BRCA multi-label downstream dataset (HER2 / PAM50 / Basal)."""

    MODAL_FILES = {
        'CNV': 'CNV_aligned.csv',
        'Methylation': 'Methylation_aligned.csv',
        'miRNA': 'miRNA_aligned.csv',
        'mRNA': 'mRNA_aligned.csv',
        'Mutation': 'Mutation_aligned.csv',
    }
    MODAL_ORDER = ['CNV', 'Methylation', 'miRNA', 'mRNA', 'Mutation']
    VALID_TARGETS = ['HER2_status', 'PAM50_status', 'Basal_status']

    def __init__(self,
                 data_dir,
                 labels_file='labels.csv',
                 label_map_file=None,
                 target_col='PAM50_status',
                 min_modals=1):
        assert target_col in self.VALID_TARGETS, \
            f"target_col must be one of {self.VALID_TARGETS}, got {target_col}"
        self.data_dir = data_dir
        self.target_col = target_col
        self.min_modals = min_modals

        mask_path = os.path.join(data_dir, 'mask.csv')
        mask_df = pd.read_csv(mask_path, index_col=0)
        mask_df.index = mask_df.index.astype(str)
        mask_df = mask_df.sort_index()
        assert list(mask_df.columns) == self.MODAL_ORDER, \
            f"mask columns {list(mask_df.columns)} != MODAL_ORDER {self.MODAL_ORDER}"
        self.mask = mask_df.values.astype(np.float32)
        self.patients = list(mask_df.index)

        self.modals = {}
        self.modal_dims = {}
        for mod_name, fname in self.MODAL_FILES.items():
            fpath = os.path.join(data_dir, fname)
            df = pd.read_csv(fpath, index_col=0)
            df.index = df.index.astype(str)
            df = df.sort_index().astype(np.float32)
            assert list(df.index) == self.patients, f"{fname} patient index mismatch with mask.csv"
            self.modals[mod_name] = df.values
            self.modal_dims[mod_name] = df.shape[1]

        sub_path = os.path.join(data_dir, labels_file)
        sub_df = pd.read_csv(sub_path, index_col=0)
        sub_df.index = sub_df.index.astype(str)
        sub_df = sub_df.sort_index()
        assert set(self.VALID_TARGETS).issubset(sub_df.columns), \
            f"labels file must have {self.VALID_TARGETS}, got {sub_df.columns.tolist()}"
        assert list(sub_df.index) == self.patients, "labels patient index mismatch with mask.csv"

        raw_labels = sub_df[target_col].astype(int).values

        if target_col == 'PAM50_status':
            if label_map_file is not None and os.path.exists(label_map_file):
                mdf = pd.read_csv(label_map_file)
                self.label_map = {str(r['subtype']): int(r['label_id']) for _, r in mdf.iterrows()}
                for v in np.unique(raw_labels):
                    if v not in self.label_map.values():
                        self.label_map[str(v)] = int(v)
            else:
                self.label_map = {v: int(v) for v in sorted(np.unique(raw_labels))}
        else:
            self.label_map = {'0': 0, '1': 1}

        self.num_classes = len(self.label_map)
        self.labels = raw_labels

        modal_count = self.mask.sum(axis=1)
        valid = (modal_count >= min_modals) & (self.labels >= 0)
        self.valid_idx = np.where(valid)[0]

        self.zero_cache = {
            m: np.zeros(self.modal_dims[m], dtype=np.float32) for m in self.MODAL_ORDER
        }

    def __len__(self):
        return len(self.valid_idx)

    def __getitem__(self, idx):
        real_idx = self.valid_idx[idx]
        patient = self.patients[real_idx]
        mask = self.mask[real_idx]

        sample = {}
        for i, mod_name in enumerate(self.MODAL_ORDER):
            feat = self.modals[mod_name][real_idx] if mask[i] == 1 else self.zero_cache[mod_name]
            sample[mod_name] = torch.from_numpy(feat.copy())

        sample['subtype'] = int(self.labels[real_idx])
        sample['mask'] = torch.from_numpy(mask.copy())
        sample['patient'] = patient
        return sample


def collate_fn(batch):
    modalities = ['CNV', 'Methylation', 'miRNA', 'mRNA', 'Mutation']
    batch_data = {m: torch.stack([s[m] for s in batch], dim=0) for m in modalities}
    batch_mask = torch.stack([s['mask'] for s in batch], dim=0)
    batch_subtype = torch.tensor([s['subtype'] for s in batch], dtype=torch.long)
    batch_patient = [s['patient'] for s in batch]
    return batch_data, batch_mask, batch_subtype, batch_patient


class Classifier(nn.Module):
    def __init__(self, latent_dim=256, num_classes=4):
        super().__init__()
        self.classifier = nn.Sequential(
            nn.Linear(latent_dim, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Dropout(0.8),
            nn.Linear(128, num_classes),
        )

    def forward(self, z):
        return self.classifier(z)


class BRCAPAM50Task:
    def __init__(self, hypers, train_loader, val_loader, autoencoder, scaler,
                 device='cuda', earlystopping=10, num_classes=4):
        self.hypers = hypers
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.autoencoder = autoencoder
        self.scaler = scaler
        self.device = device
        self.criterion = nn.CrossEntropyLoss()
        self.best_model = OrderedDict()
        self.earlystopping = earlystopping
        self.classifier = Classifier(latent_dim=256, num_classes=num_classes).to(self.device)

        self.modal_keep = torch.zeros(len(MODAL_ORDER), device=self.device)
        self.modal_keep[ACTIVE_IDX] = 1.0

    def fit(self):
        epochs = self.hypers['epochs']
        lr = self.hypers['lr']
        weight_decay = self.hypers.get('weight_decay', 1e-4)
        nums = 0

        self.autoencoder.train()
        for param in self.autoencoder.parameters():
            param.requires_grad = True

        optimizer = torch.optim.AdamW([
            {'params': self.autoencoder.parameters(), 'lr': lr * ENCODER_LR_SCALE},
            {'params': self.classifier.parameters(), 'lr': lr},
        ], weight_decay=weight_decay)

        best_f1 = 0
        for epoch in range(epochs):
            self.classifier.train()
            # Reset to train mode because self.test() switches the encoder to eval mode
            self.autoencoder.train()
            total_acc = 0
            total_num = 0
            total_loss = 0

            for batch_data, batch_mask, batch_type, _ in self.train_loader:
                batch_data = self.scaler.transform_batch(batch_data)
                for key, value in batch_data.items():
                    batch_data[key] = value.to(self.device)
                batch_mask = batch_mask.to(self.device) * self.modal_keep
                labels = batch_type.to(self.device).long()
                if labels.dim() > 1:
                    labels = labels.squeeze(-1)

                optimizer.zero_grad()
                _, z, _ = self.autoencoder(batch_data, batch_mask)
                logits = self.classifier(z)
                loss = self.criterion(logits, labels)

                loss.backward()
                torch.nn.utils.clip_grad_norm_(
                    list(self.autoencoder.parameters()) + list(self.classifier.parameters()),
                    max_norm=1,
                )
                optimizer.step()

                pred = torch.argmax(logits, dim=1)
                total_acc += (pred == labels).sum().item()
                total_loss += loss.item()
                total_num += len(labels)

            val_acc, val_recall, val_precision, val_f1, val_loss = self.test(self.val_loader)
            if val_f1 > best_f1:
                best_f1 = val_f1
                self.best_model['classifier'] = copy.deepcopy(self.classifier.state_dict())
                self.best_model['autoencoder'] = copy.deepcopy(self.autoencoder.state_dict())
                print(f"Best model saved | val_f1 = {val_f1:.4f}")
                nums = 0
            else:
                nums += 1
            if nums >= self.earlystopping:
                break
            print(
                f"Epoch: {epoch}, "
                f"train_loss:{total_loss / len(self.train_loader):.4f}, "
                f"train_acc:{total_acc / total_num:.4f}, "
                f"val_loss:{val_loss / len(self.val_loader):.4f}, "
                f"val_acc:{val_acc:.4f}, "
                f"val_recall:{val_recall:.4f}, "
                f"val_pre:{val_precision:.4f}, "
                f"val_f1:{val_f1:.4f}"
            )

    def test(self, test_loader):
        self.autoencoder.eval()
        self.classifier.eval()
        with torch.no_grad():
            all_y, all_pred = [], []
            total_loss = 0
            for batch_data, batch_mask, batch_type, _ in test_loader:
                batch_data = self.scaler.transform_batch(batch_data)
                for key, value in batch_data.items():
                    batch_data[key] = value.to(self.device)
                batch_mask = batch_mask.to(self.device) * self.modal_keep
                labels = batch_type.to(self.device).long()
                if labels.dim() > 1:
                    labels = labels.squeeze(-1)
                _, z, _ = self.autoencoder(batch_data, batch_mask)
                logits = self.classifier(z)
                loss = self.criterion(logits, labels)
                pred = torch.argmax(logits, dim=1)
                total_loss += loss.item()
                all_y.extend(labels.tolist())
                all_pred.extend(pred.tolist())
            acc = accuracy_score(all_y, all_pred)
            recall = recall_score(all_y, all_pred, average='macro', zero_division=0)
            precision = precision_score(all_y, all_pred, average='macro', zero_division=0)
            f1 = f1_score(all_y, all_pred, average='macro', zero_division=0)
            return acc, recall, precision, f1, total_loss


def build_dataset(split, target_col='PAM50_status'):
    return TCGABRCASubtypeDataset(
        data_dir=os.path.join(METABRIC_DIR, split),
        labels_file='labels.csv',
        label_map_file=LABEL_MAP_FILE,
        min_modals=1,
        target_col=target_col,
    )


def make_loader(dataset, batch_size, shuffle):
    return DataLoader(
        dataset, batch_size=batch_size, shuffle=shuffle,
        num_workers=2, collate_fn=collate_fn, drop_last=False,
    )


if __name__ == '__main__':
    with open(os.path.join(_HERE, 'config.yaml'), 'rb') as f:
        config = yaml.load(f.read(), Loader=yaml.FullLoader)
    device = resolve_device(config.get('device', {}).get('global', 'cuda'))
    brca_cfg = config.get('brca_task', {})
    lr = float(brca_cfg.get('lr', LR))
    batch_size = int(brca_cfg.get('train_batch_size', BATCH_SIZE))

    print(f"Active modalities: {ACTIVE_MODALITIES} (indices {ACTIVE_IDX})")
    print(f"Dataset: {METABRIC_DIR}")

    train_dataset = build_dataset('train')
    val_dataset = build_dataset('validation')
    test_dataset = build_dataset('test')

    for name, ds in [('train', train_dataset), ('validation', val_dataset), ('test', test_dataset)]:
        counts = np.bincount(ds.labels[ds.valid_idx], minlength=NUM_CLASSES)
        print(f"  {name:11s}: {len(ds):4d} samples | per class {counts.tolist()}")

    train_loader = make_loader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = make_loader(val_dataset, batch_size=32, shuffle=False)
    test_loader = make_loader(test_dataset, batch_size=32, shuffle=False)

    scaler = FederatedMinMaxScaler(modal_names=NORMALIZE_MODALITIES, device=device)
    scaler.fit_from_dataloader(train_loader)

    pretrain_path = os.path.join(PRETRAIN_MODEL_DIR, 'best_autoencoder.pt')
    print(f"\nPretrained encoder: {pretrain_path}")
    pretrained_weights = torch.load(pretrain_path, map_location='cpu', weights_only=True)

    autoencoder = build_model()
    autoencoder.load_state_dict(pretrained_weights)
    autoencoder.to(device)

    hypers = {'epochs': EPOCHS, 'lr': lr, 'weight_decay': WEIGHT_DECAY}
    task = BRCAPAM50Task(
        hypers, train_loader, val_loader,
        autoencoder, scaler, device=device,
        earlystopping=EARLYSTOPPING, num_classes=NUM_CLASSES,
    )
    task.fit()

    task.classifier.load_state_dict(task.best_model['classifier'])
    task.autoencoder.load_state_dict(task.best_model['autoencoder'])
    val_acc, _, val_pre, val_f1, _ = task.test(val_loader)
    print(f"\nValidation: lr={lr}, batch_size={batch_size} -> "
          f"val_acc={val_acc:.4f}, val_pre={val_pre:.4f}, val_f1={val_f1:.4f}")

    save_path = os.path.join(PRETRAIN_MODEL_DIR, 'metabric_finetuned')
    os.makedirs(save_path, exist_ok=True)
    torch.save(task.classifier.state_dict(), os.path.join(save_path, 'best_classifier.pt'))
    torch.save(task.autoencoder.state_dict(), os.path.join(save_path, 'best_autoencoder.pt'))
    with open(os.path.join(save_path, 'best_hypers.yaml'), 'w') as f:
        yaml.dump({
            'lr': lr,
            'encoder_lr_scale': ENCODER_LR_SCALE,
            'train_batch_size': batch_size,
            'active_modalities': ACTIVE_MODALITIES,
            'val_acc': float(val_acc),
            'val_precision': float(val_pre),
            'val_f1': float(val_f1),
        }, f)
    print(f"\nBest model and hyper-parameters saved to {save_path}")

    print("\n=================== Test split ===================")
    acc, recall, precision, f1, _ = task.test(test_loader)
    print(f"lr={lr}, train_batch_size={batch_size}")
    print(f"acc:{acc:.4f}, recall:{recall:.4f}, pre:{precision:.4f}, f1:{f1:.4f}")
    print(f"reference: validation f1 = {val_f1:.4f}")

    with open(os.path.join(save_path, 'test_result.yaml'), 'w') as f:
        yaml.dump({
            'n_samples': len(test_dataset),
            'accuracy': float(acc),
            'recall_macro': float(recall),
            'precision_macro': float(precision),
            'f1_macro': float(f1),
            'val_f1': float(val_f1),
        }, f)
    print(f"Test result saved to {os.path.join(save_path, 'test_result.yaml')}")

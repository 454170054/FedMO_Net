import os
import random
import sys
import warnings

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import yaml
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from torch.utils.data import DataLoader, Dataset

_HERE = os.path.dirname(os.path.abspath(__file__))
_CODE_DIR = os.path.dirname(_HERE)
if _CODE_DIR not in sys.path:
    sys.path.insert(0, _CODE_DIR)

from FederatedMinMaxScaler import FederatedMinMaxScaler
from pre_training import build_model
from utils import resolve_device, resolve_path

warnings.filterwarnings("ignore")

SEED = 1
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)

MODAL_ORDER = ['CNV', 'Methylation', 'miRNA', 'mRNA', 'Mutation']
NORMALIZE_MODALITIES = ['CNV', 'miRNA', 'mRNA']

CANCER_TYPE_LABELS = {
    'ACC': 0, 'BLCA': 1, 'CESC': 2, 'CHOL': 3, 'COAD': 4, 'DLBC': 5, 'ESCA': 6,
    'GBM': 7, 'HNSC': 8, 'KICH': 9, 'KIRC': 10, 'KIRP': 11, 'LGG': 12, 'LIHC': 13,
    'LUAD': 14, 'LUSC': 15, 'MESO': 16, 'OV': 17, 'PAAD': 18, 'PCPG': 19, 'PRAD': 20,
    'READ': 21, 'SARC': 22, 'SKCM': 23, 'STAD': 24, 'TGCT': 25, 'THCA': 26, 'THYM': 27,
    'UCEC': 28, 'UCS': 29, 'UVM': 30, 'BRCA': 31, 'LAML': 32,
}
CLASS_NAMES_33 = [k for k, _ in sorted(CANCER_TYPE_LABELS.items(), key=lambda kv: kv[1])]

CPTAC_TO_TCGA = {'PDAC': 'PAAD', 'LSCC': 'LUSC', 'CCRCC': 'KIRC', 'HNSCC': 'HNSC'}

CANCER_FAMILY = {
    'GBM': 'Brain', 'LGG': 'Brain',
    'LUAD': 'Lung', 'LUSC': 'Lung', 'MESO': 'Lung',
    'ESCA': 'GI', 'STAD': 'GI', 'COAD': 'GI', 'READ': 'GI',
    'LIHC': 'GI', 'CHOL': 'GI', 'PAAD': 'GI',
    'HNSC': 'HeadNeck',
    'BRCA': 'Breast',
    'OV': 'Gyn', 'UCEC': 'Gyn', 'UCS': 'Gyn', 'CESC': 'Gyn',
    'KIRC': 'GU', 'KIRP': 'GU', 'KICH': 'GU', 'BLCA': 'GU', 'PRAD': 'GU', 'TGCT': 'GU',
    'SKCM': 'Skin', 'UVM': 'Skin',
    'DLBC': 'Blood', 'LAML': 'Blood', 'THYM': 'Blood',
    'THCA': 'Endocrine', 'ACC': 'Endocrine', 'PCPG': 'Endocrine',
    'SARC': 'Sarcoma',
}


class CPTACZeroShotDataset(Dataset):
    def __init__(self, data_dir, modal_dims):
        lab = pd.read_csv(os.path.join(data_dir, 'labels.csv'), index_col=0)
        lab.index = lab.index.astype(str)
        self.patients = lab.index.tolist()
        self.cancer_type = lab['cancer_type'].astype(str).values

        mdf = pd.read_csv(os.path.join(data_dir, 'mask.csv'), index_col=0)
        mdf.index = mdf.index.astype(str)
        self.mask = mdf.reindex(self.patients)[MODAL_ORDER].values.astype(np.float32)

        self.modals = {}
        self.modal_dims = dict(modal_dims)
        for mod in MODAL_ORDER:
            path = os.path.join(data_dir, f'{mod}.csv')
            if os.path.exists(path):
                df = pd.read_csv(path, index_col=0)
                df.index = df.index.astype(str)
                self.modals[mod] = df.reindex(self.patients).values.astype(np.float32)
            else:
                self.modals[mod] = np.zeros(
                    (len(self.patients), modal_dims[mod]), dtype=np.float32)

        self.labels = np.array([CANCER_TYPE_LABELS.get(CPTAC_TO_TCGA.get(c, c), -1)
                                for c in self.cancer_type])
        self.zero_cache = {m: np.zeros(self.modal_dims[m], dtype=np.float32) for m in MODAL_ORDER}

    def __len__(self):
        return len(self.patients)

    def __getitem__(self, idx):
        mask = self.mask[idx]
        sample = {}
        for k, mod in enumerate(MODAL_ORDER):
            feat = self.modals[mod][idx] if mask[k] == 1 else self.zero_cache[mod]
            sample[mod] = torch.from_numpy(feat.copy())
        sample['mask'] = torch.from_numpy(mask.copy())
        sample['label'] = int(self.labels[idx])
        sample['patient'] = self.patients[idx]
        return sample


def collate_fn(batch):
    batch_data = {m: torch.stack([s[m] for s in batch], dim=0) for m in MODAL_ORDER}
    batch_mask = torch.stack([s['mask'] for s in batch], dim=0)
    batch_label = torch.tensor([s['label'] for s in batch], dtype=torch.long)
    batch_patient = [s['patient'] for s in batch]
    return batch_data, batch_mask, batch_label, batch_patient


class ClassifierForSubtype(nn.Module):
    def __init__(self, latent_dim=256, num_classes=33):
        super().__init__()
        self.classifier = nn.Sequential(
            nn.Linear(latent_dim, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Dropout(0.4),
            nn.Linear(128, num_classes),
        )

    def forward(self, z):
        return self.classifier(z)


@torch.no_grad()
def predict(model, classifier, loader, scaler, device):
    model.eval()
    classifier.eval()
    probs_all, patients = [], []
    for batch_data, batch_mask, _, batch_patient in loader:
        batch_data = scaler.transform_batch(batch_data)
        for k, v in batch_data.items():
            batch_data[k] = v.to(device)
        batch_mask = batch_mask.to(device)
        _, z, _ = model(batch_data, batch_mask)
        logits = classifier(z)
        probs_all.append(torch.softmax(logits, dim=1).cpu().numpy())
        patients.extend(batch_patient)
    return np.concatenate(probs_all, axis=0), patients


if __name__ == '__main__':
    yaml_path = os.path.join(_HERE, 'config.yaml')
    with open(yaml_path, 'rb') as f:
        config = yaml.load(f.read(), Loader=yaml.FullLoader)

    device = resolve_device(config.get('device', {}).get('global', 'cuda'))
    hypers = config.get('cptac_cancer_type', config.get('subtype_task'))
    datasets_dir = resolve_path(hypers['datasets_dir'])
    tcga_aligned_dir = resolve_path(hypers['tcga_aligned_dir'])
    pretrain_model_dir = resolve_path(hypers['pretrain_model_dir'])
    classifier_path = resolve_path(
        hypers.get('tcga_classifier_path',
                   os.path.join(pretrain_model_dir, 'subtype_task', 'best_classifier.pt'))
    )
    out_dir = resolve_path(hypers.get('zeroshot_out_dir', 'results/cptac_zeroshot'))

    tcga_files = {
        'CNV': 'CNV_aligned.csv',
        'Methylation': 'Methylation_aligned.csv',
        'miRNA': 'miRNA_aligned.csv',
        'mRNA': 'mRNA_aligned.csv',
        'Mutation': 'Mutation_aligned.csv',
    }
    modal_dims = {
        m: pd.read_csv(os.path.join(tcga_aligned_dir, f), index_col=0, nrows=0).shape[1]
        for m, f in tcga_files.items()
    }

    autoencoder = build_model()
    ae_path = os.path.join(pretrain_model_dir, 'best_autoencoder.pt')
    autoencoder.load_state_dict(torch.load(ae_path, map_location='cpu', weights_only=True))
    autoencoder.to(device)
    for param in autoencoder.parameters():
        param.requires_grad = False
    print(f"encoder: {ae_path}")

    classifier = ClassifierForSubtype(latent_dim=256, num_classes=len(CLASS_NAMES_33)).to(device)
    classifier.load_state_dict(torch.load(classifier_path, map_location='cpu', weights_only=True))
    print(f"classifier: {classifier_path}")

    dataset = CPTACZeroShotDataset(data_dir=datasets_dir, modal_dims=modal_dims)
    loader = DataLoader(
        dataset, batch_size=hypers.get('val_batch_size', 64),
        shuffle=False, num_workers=2, collate_fn=collate_fn, drop_last=False,
    )
    scaler = FederatedMinMaxScaler(modal_names=NORMALIZE_MODALITIES, device=device)
    scaler.fit_from_dataloader(loader)

    probs, patients = predict(autoencoder, classifier, loader, scaler, device)
    print(f"CPTAC samples: {len(patients)}")

    true_tcga = np.array([CPTAC_TO_TCGA.get(c, c) for c in dataset.cancer_type])
    valid = np.array([t in CLASS_NAMES_33 for t in true_tcga])
    if not valid.all():
        print(f"WARN: {int((~valid).sum())} samples have a cancer type absent from "
              f"CLASS_NAMES_33: {sorted(set(true_tcga[~valid]))}")
    y_true = np.array([CLASS_NAMES_33.index(t) for t in true_tcga[valid]])
    probs = probs[valid]
    patients = [p for p, v in zip(patients, valid) if v]

    pred_all = probs.argmax(axis=1)
    acc_all = accuracy_score(y_true, pred_all)
    print(f"\n[open-set, all 33 classes] top-1 accuracy = {acc_all:.4f}")

    keep = sorted(set(y_true.tolist()))
    keep_names = [CLASS_NAMES_33[i] for i in keep]
    sub = probs[:, keep]
    pred_sub = np.array(keep)[sub.argmax(axis=1)]
    acc_sub = accuracy_score(y_true, pred_sub)
    f1_sub = f1_score(y_true, pred_sub, average='macro', zero_division=0)
    print(f"[closed-set, restricted to the {len(keep)} CPTAC classes] top-1 accuracy = "
          f"{acc_sub:.4f} | macro F1 = {f1_sub:.4f}")

    fam_true = np.array([CANCER_FAMILY[CLASS_NAMES_33[i]] for i in y_true])
    fam_pred = np.array([CANCER_FAMILY.get(CLASS_NAMES_33[i], 'Unknown') for i in pred_all])
    fam_labels = sorted(set(fam_true))
    acc_fam = accuracy_score(fam_true, fam_pred)
    f1_fam = f1_score(fam_true, fam_pred, labels=fam_labels, average='macro', zero_division=0)
    print(f"[family level, {len(fam_labels)} families] top-1 accuracy = {acc_fam:.4f} | "
          f"macro F1 = {f1_fam:.4f}")

    print("\nper cancer type:")
    print(f"  {'cancer':<8s}{'n':>5s}{'open-set(33)':>14s}{'closed-set(10)':>16s}")
    for i in keep:
        m = y_true == i
        print(f"  {CLASS_NAMES_33[i]:<8s}{int(m.sum()):>5d}"
              f"{accuracy_score(y_true[m], pred_all[m]):>14.4f}"
              f"{accuracy_score(y_true[m], pred_sub[m]):>16.4f}")

    os.makedirs(out_dir, exist_ok=True)
    cm = confusion_matrix(y_true, pred_sub, labels=keep)
    pd.DataFrame(cm, index=keep_names, columns=keep_names).to_csv(
        os.path.join(out_dir, 'confusion_matrix.csv'))
    pred_df = pd.DataFrame({
        'patient': patients,
        'cancer_type_cptac': [CPTAC_TO_TCGA.get(c, c) for c in
                              [t for t, v in zip(true_tcga, valid) if v]],
        'true': [CLASS_NAMES_33[i] for i in y_true],
        'pred_all33': [CLASS_NAMES_33[i] for i in pred_all],
        'pred_restricted': [CLASS_NAMES_33[i] for i in pred_sub],
    })
    for i, name in enumerate(CLASS_NAMES_33):
        pred_df[f'p_{name}'] = probs[:, i]
    pred_df.to_csv(os.path.join(out_dir, 'zeroshot_predictions.csv'), index=False)
    print(f"\nsaved to {os.path.abspath(out_dir)}")

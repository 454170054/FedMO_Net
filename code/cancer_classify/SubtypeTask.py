import copy
import os
import random
import sys
import warnings
from collections import OrderedDict

import numpy as np
import torch
import torch.nn as nn
import yaml
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from torch.utils.data import DataLoader

_HERE = os.path.dirname(os.path.abspath(__file__))
_CODE_DIR = os.path.dirname(_HERE)
if _CODE_DIR not in sys.path:
    sys.path.insert(0, _CODE_DIR)

from FederatedMinMaxScaler import FederatedMinMaxScaler
from dataset import TCGAMultiModalDataset, collate_fn
from pre_training import build_model
from utils import resolve_device, resolve_path

warnings.filterwarnings("ignore")

SEED = 1
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)

MODAL_ORDER = ['CNV', 'Methylation', 'miRNA', 'mRNA', 'Mutation']
NORMALIZE_MODALITIES = ['CNV', 'Methylation', 'miRNA', 'mRNA']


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


class SubtypeTask:
    """Pan-cancer subtype classification using a frozen pretrained AutoEncoder."""

    def __init__(self, hypers, train_loader, val_loader, autoencoder, scaler,
                 device='cuda', earlystopping=10):
        self.hypers = hypers
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.autoencoder = autoencoder
        self.scaler = scaler
        self.device = device
        self.criterion = nn.CrossEntropyLoss()
        self.best_model = OrderedDict()
        self.earlystopping = earlystopping
        self.classifier = ClassifierForSubtype(
            latent_dim=256, num_classes=33).to(self.device)

    def fit(self):
        epochs = self.hypers['epochs']
        lr = self.hypers['lr']
        weight_decay = self.hypers.get('weight_decay', 1e-4)
        nums = 0

        for param in self.autoencoder.parameters():
            param.requires_grad = False

        optimizer = torch.optim.AdamW(
            [{'params': self.classifier.parameters(), 'lr': lr}],
            weight_decay=weight_decay,
        )

        best_f1 = 0
        for epoch in range(epochs):
            self.classifier.train()
            self.autoencoder.eval()
            total_acc = 0
            total_num = 0
            total_loss = 0

            for batch_data, batch_mask, batch_type, _ in self.train_loader:
                batch_data = self.scaler.transform_batch(batch_data)
                for key, value in batch_data.items():
                    batch_data[key] = value.to(self.device)
                batch_mask = batch_mask.to(self.device)
                labels = batch_type.to(self.device).long()
                if labels.dim() > 1:
                    labels = labels.squeeze(-1)

                optimizer.zero_grad()
                with torch.no_grad():
                    _, z, _ = self.autoencoder(batch_data, batch_mask)
                logits = self.classifier(z)
                loss = self.criterion(logits, labels)

                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.classifier.parameters(), max_norm=1)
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
                batch_mask = batch_mask.to(self.device)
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


def build_dataloader(data_dir, batch_size, shuffle, num_workers=4,
                     cancer_type_file='clinical_aligned.csv', min_modals=1):
    dataset = TCGAMultiModalDataset(
        data_dir=data_dir,
        cancer_type_file=cancer_type_file,
        min_modals=min_modals,
    )
    loader = DataLoader(
        dataset, batch_size=batch_size, shuffle=shuffle,
        num_workers=num_workers, collate_fn=collate_fn, drop_last=False,
    )
    return dataset, loader


if __name__ == '__main__':
    yaml_path = os.path.join(_HERE, 'config.yaml')
    with open(yaml_path, 'rb') as f:
        config = yaml.load(f.read(), Loader=yaml.FullLoader)

    device = resolve_device(config.get('device', {}).get('global', 'cuda'))
    hypers = config['subtype_task']
    datasets_dir = resolve_path(hypers['datasets_dir'])
    pretrain_model_dir = resolve_path(hypers['pretrain_model_dir'])

    autoencoder = build_model()
    pretrain_path = os.path.join(pretrain_model_dir, 'best_autoencoder.pt')
    print(pretrain_path)
    a_weights = torch.load(pretrain_path, map_location='cpu', weights_only=True)
    autoencoder.load_state_dict(a_weights)
    autoencoder.to(device)

    scaler = FederatedMinMaxScaler(modal_names=NORMALIZE_MODALITIES, device=device)

    train_dataset, train_dataloader = build_dataloader(
        data_dir=os.path.join(datasets_dir, 'train'),
        batch_size=hypers.get('train_batch_size'),
        shuffle=True, num_workers=2,
    )
    val_dataset, val_dataloader = build_dataloader(
        data_dir=os.path.join(datasets_dir, 'validation'),
        batch_size=hypers.get('val_batch_size'),
        shuffle=False, num_workers=2,
    )
    test_dataset, test_dataloader = build_dataloader(
        data_dir=os.path.join(datasets_dir, 'test'),
        batch_size=hypers.get('val_batch_size'),
        shuffle=False, num_workers=2,
    )

    scaler.fit_from_dataloader(train_dataloader)
    print(f"Train: {len(train_dataset)} | Val: {len(val_dataset)} | Test: {len(test_dataset)}")

    st = SubtypeTask(
        hypers, train_dataloader, val_dataloader, autoencoder, scaler,
        device=device, earlystopping=hypers['earlystopping'],
    )
    st.fit()

    st.classifier.load_state_dict(st.best_model['classifier'])
    save_path = os.path.join(pretrain_model_dir, 'subtype_task')
    os.makedirs(save_path, exist_ok=True)
    torch.save(st.classifier.state_dict(), os.path.join(save_path, 'best_classifier.pt'))
    print(f"Models saved to {save_path}")

    print("=================== Validation set evaluation ===================")
    acc, recall, precision, f1, _ = st.test(val_dataloader)
    print(f"acc:{acc:.4f}, recall:{recall:.4f}, pre:{precision:.4f}, f1:{f1:.4f}")

    print("=================== Test set evaluation ===================")
    acc, recall, precision, f1, _ = st.test(test_dataloader)
    print(f"acc:{acc:.4f}, recall:{recall:.4f}, pre:{precision:.4f}, f1:{f1:.4f}")

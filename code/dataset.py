import os
import pandas as pd
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader

from utils import DATASETS_DIR


CANCER_TYPE_LABELS = {
    'ACC': 0,  'BLCA': 1,  'CESC': 2,  'CHOL': 3,
    'COAD': 4,  'DLBC': 5,  'ESCA': 6,  'GBM': 7,
    'HNSC': 8,  'KICH': 9,  'KIRC': 10, 'KIRP': 11,
    'LGG': 12,  'LIHC': 13, 'LUAD': 14, 'LUSC': 15,
    'MESO': 16, 'OV': 17,   'PAAD': 18, 'PCPG': 19,
    'PRAD': 20, 'READ': 21, 'SARC': 22, 'SKCM': 23,
    'STAD': 24, 'TGCT': 25, 'THCA': 26, 'THYM': 27,
    'UCEC': 28, 'UCS': 29,  'UVM': 30,  'BRCA': 31, 'LAML': 32,
}


class TCGAMultiModalDataset(Dataset):
    """
    TCGA Multi-Modal Dataset after clinical alignment.

    Expected directory layout (all files share the same patient index):
        aligned/
        ├── mRNA_aligned.csv
        ├── Methylation_aligned.csv
        ├── miRNA_aligned.csv
        ├── CNV_aligned.csv
        ├── Mutation_aligned.csv
        ├── mask.csv
        └── clinical_aligned.csv
    """

    MODAL_FILES = {
        'CNV': 'CNV_aligned.csv',
        'Methylation': 'Methylation_aligned.csv',
        'miRNA': 'miRNA_aligned.csv',
        'mRNA': 'mRNA_aligned.csv',
        'Mutation': 'Mutation_aligned.csv',
    }
    MODAL_ORDER = ['CNV', 'Methylation', 'miRNA', 'mRNA', 'Mutation']

    def __init__(self,
                 data_dir,
                 cancer_type_file='clinical_aligned.csv',
                 min_modals=1):
        self.data_dir = data_dir
        self.min_modals = min_modals
        self.label_map = CANCER_TYPE_LABELS
        self.num_classes = len(self.label_map)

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
            assert list(df.index) == self.patients, \
                f"{fname} patient index mismatch with mask.csv"
            self.modals[mod_name] = df.values
            self.modal_dims[mod_name] = df.shape[1]

        ct_path = os.path.join(data_dir, cancer_type_file)
        ct_df = pd.read_csv(ct_path, index_col=0)
        ct_df.index = ct_df.index.astype(str)
        ct_df = ct_df.sort_index()
        assert 'type' in ct_df.columns, \
            f"cancer_type file must have 'type' column, got {ct_df.columns.tolist()}"
        assert list(ct_df.index) == self.patients, \
            "cancer_type patient index mismatch with mask.csv"

        self.cancer_types_raw = ct_df['type'].values
        self.labels = np.array(
            [self.label_map.get(ct, -1) for ct in self.cancer_types_raw],
            dtype=np.int64,
        )

        modal_count = self.mask.sum(axis=1)
        valid = (modal_count >= min_modals) & (self.labels >= 0)
        self.valid_idx = np.where(valid)[0]

        self.zero_cache = {
            m: np.zeros(self.modal_dims[m], dtype=np.float32)
            for m in self.MODAL_ORDER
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

        sample['type'] = int(self.labels[real_idx])
        sample['mask'] = torch.from_numpy(mask.copy())
        sample['patient'] = patient
        return sample


def collate_fn(batch):
    modalities = ['CNV', 'Methylation', 'miRNA', 'mRNA', 'Mutation']
    batch_data = {m: torch.stack([s[m] for s in batch], dim=0) for m in modalities}
    batch_mask = torch.stack([s['mask'] for s in batch], dim=0)
    batch_type = torch.tensor([s['type'] for s in batch], dtype=torch.long)
    batch_patient = [s['patient'] for s in batch]
    return batch_data, batch_mask, batch_type, batch_patient


if __name__ == '__main__':
    data_dir = os.path.join(DATASETS_DIR, 'pancanAtlas', 'cleaned', 'aligned')

    dataset = TCGAMultiModalDataset(
        data_dir=data_dir,
        cancer_type_file='clinical_aligned.csv',
        min_modals=1,
    )

    print(f"\nTotal samples: {len(dataset)}")
    print(f"Classes: {dataset.num_classes}")
    print(f"Modality dims: {dataset.modal_dims}")

    sample = dataset[0]
    print("\nSample 0:")
    for k, v in sample.items():
        if isinstance(v, torch.Tensor):
            print(f"  {k}: shape={v.shape}, dtype={v.dtype}")
        else:
            print(f"  {k}: {v}")

    loader = DataLoader(dataset, batch_size=64, shuffle=True,
                        collate_fn=collate_fn, num_workers=4)
    batch_data, batch_mask, batch_type, _ = next(iter(loader))
    print("\nBatch:")
    for m in dataset.MODAL_ORDER:
        print(f"  {m}: {batch_data[m].shape}")
    print(f"  mask: {batch_mask.shape}, mods/sample: {batch_mask.sum(1)}")
    print(batch_type)

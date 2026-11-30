import torch
import numpy as np


DEFAULT_MODAL_NAMES = ['CNV', 'Methylation', 'miRNA', 'mRNA', 'Mutation']


class FederatedMinMaxScaler:
    """
    Federated-friendly Min-Max scaler for multi-modal TCGA data.
    Uses batch_mask to exclude zero-filled missing modalities from statistics.
    """

    def __init__(self, modal_names=None, device='cpu', feature_range=(0, 1)):
        self.modal_names = modal_names if modal_names is not None else DEFAULT_MODAL_NAMES
        self.device = device
        self.min_range, self.max_range = feature_range

        self.modal_stats = {
            modal_name: {
                'min': torch.tensor([float('inf')], device=device),
                'max': torch.tensor([-float('inf')], device=device),
            }
            for modal_name in self.modal_names
        }
        self._fitted = False

    def fit_from_dataloader(self, dataloader):
        with torch.no_grad():
            is_first_batch = True

            for batch in dataloader:
                if len(batch) == 4:
                    batch_data, batch_mask, _, _ = batch
                elif len(batch) == 2:
                    batch_data, _ = batch
                    batch_mask = None
                else:
                    raise ValueError(
                        f"Unexpected batch format: got {len(batch)} elements, expected 4 or 2"
                    )

                if is_first_batch:
                    for modal_name in self.modal_names:
                        if modal_name not in batch_data:
                            continue
                        feat_dim = batch_data[modal_name].shape[1]
                        self.modal_stats[modal_name]['min'] = \
                            torch.ones(feat_dim, device=self.device) * float('inf')
                        self.modal_stats[modal_name]['max'] = \
                            torch.ones(feat_dim, device=self.device) * -float('inf')
                    is_first_batch = False

                for modal_name in self.modal_names:
                    if modal_name not in batch_data:
                        continue

                    data = batch_data[modal_name].to(self.device)

                    if batch_mask is not None:
                        mask_col = DEFAULT_MODAL_NAMES.index(modal_name)
                        present_mask = batch_mask[:, mask_col].bool()
                        if present_mask.sum() == 0:
                            continue
                        data_present = data[present_mask]
                    else:
                        data_present = data

                    batch_min = torch.min(data_present, dim=0)[0]
                    batch_max = torch.max(data_present, dim=0)[0]

                    self.modal_stats[modal_name]['min'] = torch.min(
                        self.modal_stats[modal_name]['min'], batch_min
                    )
                    self.modal_stats[modal_name]['max'] = torch.max(
                        self.modal_stats[modal_name]['max'], batch_max
                    )

        for modal_name in self.modal_names:
            min_val = self.modal_stats[modal_name]['min']
            max_val = self.modal_stats[modal_name]['max']
            constant_mask = (max_val - min_val) < 1e-8
            max_val[constant_mask] = min_val[constant_mask] + 1.0

        self._fitted = True

    def transform_batch(self, batch_data):
        assert self._fitted, "Scaler must be fitted before transform."

        normalized_x = {}
        with torch.no_grad():
            for modal_name in batch_data.keys():
                x = batch_data[modal_name].to(self.device)

                if modal_name in self.modal_stats and modal_name in self.modal_names:
                    min_val = self.modal_stats[modal_name]['min'].to(self.device)
                    max_val = self.modal_stats[modal_name]['max'].to(self.device)
                    normalized = (x - min_val) / (max_val - min_val)
                    normalized = normalized * (self.max_range - self.min_range) + self.min_range
                    normalized_x[modal_name] = normalized
                else:
                    normalized_x[modal_name] = x

        return normalized_x

    def inverse_transform_batch(self, normalized_data):
        eps = 1e-8
        inverse_x = {}

        with torch.no_grad():
            for modal_name in self.modal_names:
                if modal_name not in normalized_data:
                    continue

                x = normalized_data[modal_name].to(self.device)
                min_val = self.modal_stats[modal_name]['min']
                max_val = self.modal_stats[modal_name]['max']

                denormalized = (x - self.min_range) / (self.max_range - self.min_range + eps)
                denormalized = denormalized * (max_val - min_val) + min_val
                inverse_x[modal_name] = denormalized

        return inverse_x

    def save_stats(self, save_path):
        stats_dict = {}
        for modal_name in self.modal_names:
            stats_dict[modal_name] = {
                'min': self.modal_stats[modal_name]['min'].cpu().numpy(),
                'max': self.modal_stats[modal_name]['max'].cpu().numpy(),
            }
        np.save(save_path, stats_dict)
        print(f"Scaler stats saved to {save_path}")

    def load_stats(self, load_path):
        if load_path.endswith('.npy'):
            stats_dict = np.load(load_path, allow_pickle=True).item()
        elif load_path.endswith('.pt'):
            stats_dict = torch.load(load_path, map_location='cpu')
        else:
            raise ValueError(f"Unsupported scaler stats file type: {load_path}")
        for modal_name in self.modal_names:
            if modal_name not in stats_dict:
                continue
            self.modal_stats[modal_name]['min'] = \
                torch.tensor(stats_dict[modal_name]['min']).to(self.device)
            self.modal_stats[modal_name]['max'] = \
                torch.tensor(stats_dict[modal_name]['max']).to(self.device)
        self._fitted = True
        print(f"Scaler stats loaded from {load_path}")

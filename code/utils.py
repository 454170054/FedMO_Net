import os
import torch


CODE_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(CODE_DIR)
DATASETS_DIR = os.path.join(PROJECT_ROOT, 'datasets')
RESULTS_DIR = os.path.join(PROJECT_ROOT, 'results')


def resolve_path(path, base_dir=PROJECT_ROOT):
    if path is None or os.path.isabs(path):
        return path
    return os.path.normpath(os.path.join(base_dir, path))


def resolve_device(device_cfg, default='cuda'):
    if not torch.cuda.is_available():
        return 'cpu'
    if not device_cfg:
        return default
    dev = str(device_cfg)
    if dev.startswith('cuda:'):
        try:
            idx = int(dev.split(':', 1)[1])
            if idx >= torch.cuda.device_count():
                return 'cuda:0'
        except ValueError:
            pass
    return dev


def generate_input_mask(batch_mask, min_keep=1, drop_prob=0.3):
    """
    Generate input mask by randomly dropping a subset of present modalities,
    while keeping at least `min_keep` available modalities per sample.
    """
    N, M = batch_mask.shape
    device = batch_mask.device
    batch_mask_f = batch_mask.float()

    n_available = batch_mask.sum(dim=1).long()
    keep_ratios = torch.empty(N, device=device).uniform_(1.0 - drop_prob, 1.0)
    n_keep = (n_available.float() * keep_ratios).long()
    n_keep = n_keep.clamp(min=min_keep)
    n_keep = torch.min(n_keep, n_available)

    scores = torch.rand(N, M, device=device) * batch_mask_f + batch_mask_f
    _, sorted_idx = torch.sort(scores, dim=1, descending=True)

    col_idx = torch.arange(1, M + 1, device=device).unsqueeze(0).expand(N, -1)
    keep_matrix = (col_idx <= n_keep.unsqueeze(1)).float()

    input_mask = torch.zeros(N, M, device=device)
    input_mask.scatter_(1, sorted_idx, keep_matrix)
    return input_mask * batch_mask_f


def generate_real_modal_mask(batch_modal_data, num_modals=5):
    """Generate binary modality availability mask from 1D modality tensors."""
    batch_size = batch_modal_data.shape[0]
    batch_mask = torch.ones((batch_size, num_modals))

    for i in range(batch_size):
        for m in range(num_modals):
            modal_data = batch_modal_data[i, m]
            if torch.all(modal_data == 0) or torch.any(torch.isnan(modal_data)):
                batch_mask[i, m] = 0

    return batch_mask.to(torch.float32)


def get_gen_modal_onehot(batch_mask):
    """Return one-hot target mask for missing modalities (fallback to all when none missing)."""
    gen_modal_onehot = (batch_mask == 0).float()
    return torch.where(
        gen_modal_onehot.sum(dim=1, keepdim=True) == 0,
        torch.ones_like(gen_modal_onehot),
        gen_modal_onehot,
    )


def save_weights(autoencoder, autoencoder_weights_path):
    torch.save({k: v.cpu() for k, v in autoencoder.state_dict().items()}, autoencoder_weights_path)
    return {'autoencoder': autoencoder_weights_path}

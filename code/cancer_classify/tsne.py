"""t-SNE visualisation of the latent representation from four encoders on the training split."""
import os
import random
import sys
import warnings

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd
import torch
import yaml
from sklearn.manifold import TSNE
from torch.utils.data import DataLoader

_HERE = os.path.dirname(os.path.abspath(__file__))
_CODE_DIR = os.path.dirname(_HERE)
if _CODE_DIR not in sys.path:
    sys.path.insert(0, _CODE_DIR)

from FederatedMinMaxScaler import FederatedMinMaxScaler
from dataset import TCGAMultiModalDataset, collate_fn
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

DATA_DIR = os.path.join(DATASETS_DIR, 'pancanAtlas', 'cleaned', 'aligned', 'train')

ENCODERS = {
    'Random Init': os.path.join(RESULTS_DIR, 'pretrain', 'scratch', 'subtype_task', 'best_autoencoder.pt'),
    'Client best': os.path.join(RESULTS_DIR, 'pretrain', 'client_7', 'best_autoencoder.pt'),
    'FedMO-Net': os.path.join(RESULTS_DIR, 'fedavg', 'global', 'best_autoencoder.pt'),
    'Centralized': os.path.join(RESULTS_DIR, 'pretrain', 'best_autoencoder.pt'),
}

OUT_PATH = os.path.join(RESULTS_DIR, 'figures')

PERPLEXITY = 40
N_ITER = 2000
POINT_SIZE = 3
BATCH_SIZE = 512


@torch.no_grad()
def extract_latents(autoencoder, loader, scaler, device):
    autoencoder.eval()
    zs, patients = [], []
    for batch_data, batch_mask, _, batch_patient in loader:
        batch_data = scaler.transform_batch(batch_data)
        for k, v in batch_data.items():
            batch_data[k] = v.to(device)
        batch_mask = batch_mask.to(device)
        _, z, _ = autoencoder(batch_data, batch_mask)
        zs.append(z.cpu().numpy())
        patients.extend(batch_patient)
    return np.concatenate(zs), patients


if __name__ == '__main__':
    with open(os.path.join(_HERE, 'config.yaml'), 'rb') as f:
        config = yaml.load(f.read(), Loader=yaml.FullLoader)
    device = resolve_device(config.get('device', {}).get('global', 'cuda'))

    dataset = TCGAMultiModalDataset(
        data_dir=DATA_DIR,
        cancer_type_file='clinical_aligned.csv',
        min_modals=1,
    )
    loader = DataLoader(
        dataset, batch_size=BATCH_SIZE, shuffle=False,
        num_workers=2, collate_fn=collate_fn, drop_last=False,
    )
    print(f"samples: {len(dataset)}")

    clinical = pd.read_csv(os.path.join(DATA_DIR, 'clinical_aligned.csv'), index_col=0)
    clinical.index = clinical.index.astype(str)

    scaler = FederatedMinMaxScaler(modal_names=NORMALIZE_MODALITIES, device=device)
    scaler.fit_from_dataloader(loader)

    order = None
    cancer_names = None
    embeddings = {}

    for name, path in ENCODERS.items():
        print(f"\n=== {name} ===")
        print(f"  {path}")
        autoencoder = build_model()
        autoencoder.load_state_dict(torch.load(path, map_location='cpu', weights_only=True))
        autoencoder.to(device)

        z, patients = extract_latents(autoencoder, loader, scaler, device)
        if order is None:
            order = patients
            cancer_names = clinical.loc[order, 'type'].values
        elif patients != order:
            raise RuntimeError('sample order differs between conditions')

        print(f"  running t-SNE on {len(z)} samples ...")
        embeddings[name] = TSNE(
            n_components=2, perplexity=PERPLEXITY, n_iter=N_ITER,
            init='pca', random_state=SEED,
        ).fit_transform(z)
        print("  done")

    unique_types = sorted(np.unique(cancer_names))
    palette = [plt.get_cmap('tab20b')(i) for i in range(20)]
    palette += [plt.get_cmap('tab20c')(i) for i in range(6, 8)]
    palette += [plt.get_cmap('tab20c')(i) for i in range(10, 15)]
    palette += [plt.get_cmap('tab20c')(i) for i in range(16, 18)]
    colors = {t: palette[i % len(palette)] for i, t in enumerate(unique_types)}

    plt.rcParams.update({'font.family': 'Arial', 'font.size': 11})
    fig, axes = plt.subplots(2, 2, figsize=(9.3, 8.0))
    axes = axes.ravel()

    for ax, name in zip(axes, ENCODERS.keys()):
        emb = embeddings[name]
        for t in unique_types:
            m = cancer_names == t
            ax.scatter(emb[m, 0], emb[m, 1], s=POINT_SIZE, c=[colors[t]],
                       linewidths=0, alpha=0.85)
        ax.set_title(name, fontsize=13, pad=2)
        for spine in ax.spines.values():
            spine.set_visible(False)
        ax.set_xticks([])
        ax.set_yticks([])

    handles = [Line2D([], [], marker='o', linestyle='none', markersize=7,
                      color=colors[t], label=t) for t in unique_types]
    fig.legend(
        handles=handles, loc='center left', bbox_to_anchor=(-0.005, 0.52),
        frameon=False, ncol=1, fontsize=11, title='Pan-Cancers',
        title_fontsize=13, labelspacing=0.5,
    )

    fig.tight_layout(rect=[0.135, 0, 1, 1])
    fig.subplots_adjust(hspace=0.10, wspace=0.15)

    os.makedirs(OUT_PATH, exist_ok=True)
    fig.savefig(os.path.join(OUT_PATH, 'tsne_representation.png'), dpi=1200, bbox_inches='tight')
    fig.savefig(os.path.join(OUT_PATH, 'tsne_representation.svg'), bbox_inches='tight')
    plt.close(fig)
    print(f"\nsaved -> {OUT_PATH}")

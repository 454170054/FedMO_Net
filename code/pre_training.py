import os
import random
import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader

from FederatedMinMaxScaler import FederatedMinMaxScaler
from Networks import AutoEncoder, ModalDecoder, ModalEncoder
from dataset import TCGAMultiModalDataset, collate_fn
from loss import compute_reconstuct_loss
from utils import CODE_DIR, DATASETS_DIR, generate_input_mask, resolve_device, resolve_path

MODAL_ORDER = ['CNV', 'Methylation', 'miRNA', 'mRNA', 'Mutation']
MODAL_DIMS = {
    'CNV': 27146, 'Methylation': 22601, 'miRNA': 743,
    'mRNA': 20531, 'Mutation': 19687,
}
MODAL_OUTPUT_ACTIVATION = {
    'CNV': 'none', 'Methylation': 'sigmoid',
    'miRNA': 'none', 'mRNA': 'none', 'Mutation': 'none',
}


def build_model():
    encoders = [ModalEncoder(MODAL_DIMS[m], 128) for m in MODAL_ORDER]
    decoders = [
        ModalDecoder(
            output_dim=MODAL_DIMS[m],
            latent_dim=256,
            output_activation=MODAL_OUTPUT_ACTIVATION[m],
        )
        for m in MODAL_ORDER
    ]
    return AutoEncoder(encoders, decoders, num_modals=len(MODAL_ORDER))


def train_model(epoch, autoencoder, scaler, vae_optimizer, train_dataloader, device,
                drop_prob=0.3, min_keep=1, log=True):
    """Train one epoch with random modality dropout and full-modality reconstruction."""
    autoencoder.train()
    total_recon_loss = 0.0
    total_loss = 0.0

    for batch_data, batch_mask, _, _ in train_dataloader:
        batch_data = scaler.transform_batch(batch_data)
        for key, value in batch_data.items():
            batch_data[key] = value.to(device)
        batch_mask = batch_mask.to(device)

        input_mask = generate_input_mask(batch_mask, min_keep=min_keep, drop_prob=drop_prob)
        _, _, recon_list = autoencoder(batch_data, input_mask)
        batch_recon_loss = compute_reconstuct_loss(recon_list, batch_data, batch_mask)

        vae_optimizer.zero_grad()
        batch_recon_loss.backward()
        torch.nn.utils.clip_grad_norm_(autoencoder.parameters(), max_norm=1)
        vae_optimizer.step()

        total_recon_loss += batch_recon_loss.item()
        total_loss += batch_recon_loss.item()

    steps = len(train_dataloader)
    loss = {
        'recon_loss': total_recon_loss / steps,
        'total_loss': total_loss / steps,
    }

    if log:
        print(f"Epoch {epoch} (drop={drop_prob}): recon={loss['recon_loss']:.4f}")
    return loss


def compute_val_loss(autoencoder, scaler, val_dataloader, device):
    """Compute validation reconstruction loss using natural availability masks."""
    autoencoder.eval()
    val_recon_loss = 0.0
    val_steps = len(val_dataloader)

    with torch.no_grad():
        for batch_data, batch_mask, _, _ in val_dataloader:
            batch_data = scaler.transform_batch(batch_data)
            for key, value in batch_data.items():
                batch_data[key] = value.to(device)
            batch_mask = batch_mask.to(device)

            _, _, recon_list = autoencoder(batch_data, batch_mask)
            batch_recon_loss = compute_reconstuct_loss(recon_list, batch_data, batch_mask)
            val_recon_loss += batch_recon_loss.item()

    return {'val_recon_loss': val_recon_loss / val_steps}


def pre_training_task(train_dataset, val_dataset, device, hypers, valid=True):
    nums = 0
    save_dir = resolve_path(hypers['save_dir'])
    os.makedirs(save_dir, exist_ok=True)
    best_model_path = os.path.join(save_dir, 'best_autoencoder.pt')

    autoencoder = build_model()
    vae_optimizer = torch.optim.AdamW(
        autoencoder.parameters(),
        lr=hypers['lr']['autoencoder'],
        weight_decay=hypers['weight_decay']['autoencoder'],
    )
    autoencoder.to(device)

    train_dataloader = DataLoader(
        train_dataset,
        batch_size=hypers['train_batch_size'],
        shuffle=True,
        num_workers=4,
        prefetch_factor=2,
        collate_fn=collate_fn,
    )

    scaler = FederatedMinMaxScaler(
        modal_names=['CNV', 'Methylation', 'miRNA', 'mRNA'],
        device=device,
    )
    scaler.fit_from_dataloader(train_dataloader)

    drop_prob = hypers.get('drop_prob', 0.3)
    min_keep = hypers.get('min_keep', 1)

    if valid:
        val_dataloader = DataLoader(
            val_dataset,
            batch_size=hypers['val_batch_size'],
            shuffle=True,
            num_workers=4,
            prefetch_factor=2,
            collate_fn=collate_fn,
        )
        best_val_loss = np.inf

    for epoch in range(hypers['epochs']):
        train_model(
            epoch, autoencoder, scaler, vae_optimizer,
            train_dataloader, device,
            drop_prob=drop_prob, min_keep=min_keep, log=True,
        )

        if valid:
            val_losses = compute_val_loss(autoencoder, scaler, val_dataloader, device)
            val_recon = val_losses['val_recon_loss']
            print(f"  Val: recon={val_recon:.4f}")

            if val_recon < best_val_loss:
                best_val_loss = val_recon
                torch.save(autoencoder.state_dict(), best_model_path)
                print(f"  Best model saved | val_recon_loss = {best_val_loss:.4f}")
                nums = 0
            else:
                nums += 1
        if nums > 20:
            break

    scaler.save_stats(os.path.join(save_dir, 'modal_stats.pt'))
    return autoencoder, scaler


if __name__ == '__main__':
    SEED = 42
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)

    yaml_path = os.path.join(CODE_DIR, 'config.yaml')
    with open(yaml_path, 'rb') as f:
        config = yaml.load(f.read(), Loader=yaml.FullLoader)

    aligned_dir = os.path.join(DATASETS_DIR, 'pancanAtlas', 'cleaned', 'aligned')
    train_dataset = TCGAMultiModalDataset(os.path.join(aligned_dir, 'train', 'client_1'))
    validation_dataset = TCGAMultiModalDataset(os.path.join(aligned_dir, 'validation'))
    test_dataset = TCGAMultiModalDataset(os.path.join(aligned_dir, 'test'))

    device = torch.device(resolve_device(config.get('device', {}).get('global', 'cuda')))
    ae, scaler = pre_training_task(train_dataset, validation_dataset, device, config['pretrain_hypers'])

    test_dataloader = DataLoader(
        test_dataset,
        batch_size=256,
        shuffle=True,
        num_workers=4,
        prefetch_factor=2,
        collate_fn=collate_fn,
    )
    test_losses = compute_val_loss(ae, scaler, test_dataloader, device)
    print(test_losses)

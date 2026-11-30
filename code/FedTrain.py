import os
import random
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader

from FederatedMinMaxScaler import FederatedMinMaxScaler
from dataset import TCGAMultiModalDataset, collate_fn
from loss import compute_reconstuct_loss
from pre_training import build_model, compute_val_loss, train_model
from utils import CODE_DIR, DATASETS_DIR, RESULTS_DIR, resolve_device

warnings.filterwarnings("ignore")


MODAL_ORDER = ['CNV', 'Methylation', 'miRNA', 'mRNA', 'Mutation']
NORMALIZE_MODALITIES = ['CNV', 'Methylation', 'miRNA', 'mRNA']


def parse_device(device_config):
    if device_config is None:
        return resolve_device(None)
    if isinstance(device_config, str):
        return resolve_device(device_config)
    if isinstance(device_config, dict):
        if 'global' in device_config:
            return resolve_device(device_config['global'])
        if 'cuda' in device_config:
            dev_id = device_config['cuda']
            return 'cpu' if dev_id is None else resolve_device(f"cuda:{dev_id}")
        return resolve_device(None)
    return resolve_device(str(device_config))


def get_client_device(config, client_id):
    device_cfg = config.get('device', {})
    if isinstance(device_cfg, dict):
        key = f'client_{client_id}'
        if key in device_cfg:
            return resolve_device(device_cfg[key])
        if 'global' in device_cfg:
            return resolve_device(device_cfg['global'])
    return parse_device(device_cfg)


def load_dataset_for_client(client_id, train_dir, min_modals=1):
    client_dir = os.path.join(train_dir, f'client_{client_id}')
    if not os.path.exists(client_dir):
        raise FileNotFoundError(f"Client folder not found: {client_dir}")
    return TCGAMultiModalDataset(
        data_dir=client_dir,
        cancer_type_file='clinical_aligned.csv',
        min_modals=min_modals,
    )


def client_train_task(client_id, global_weights_path, config,
                      scaler_stats, datasets, mu=0.01):
    """Train one federated client locally in a subprocess."""
    device = get_client_device(config, client_id)
    hypers = config['fed_hypers']
    drop_prob = hypers.get('drop_prob', 0.3)
    min_keep = hypers.get('min_keep', 1)

    autoencoder = build_model()
    a_weights = torch.load(global_weights_path, map_location='cpu', weights_only=True)
    autoencoder.load_state_dict(a_weights)
    autoencoder.to(device)

    scaler = FederatedMinMaxScaler(modal_names=NORMALIZE_MODALITIES, device='cpu')
    scaler.modal_stats = scaler_stats
    scaler._fitted = True

    train_dataset = datasets['client_' + str(client_id)]
    train_dataloader = DataLoader(
        train_dataset,
        batch_size=hypers['train_batch_size'],
        shuffle=True,
        num_workers=0,
        drop_last=True,
        collate_fn=collate_fn,
    )

    lr = hypers['lr']['autoencoder']
    weight_decay = hypers['weight_decay']['autoencoder']
    optimizer = torch.optim.AdamW(autoencoder.parameters(), lr=lr, weight_decay=weight_decay)

    last_loss = None
    for epoch in range(hypers['epochs']):
        last_loss = train_model(
            epoch, autoencoder, scaler, optimizer,
            train_dataloader, device=device,
            drop_prob=drop_prob, min_keep=min_keep, log=False,
        )

    mode = config['mode']
    output_dir = os.path.join(RESULTS_DIR, mode, f'client_{client_id}')
    os.makedirs(output_dir, exist_ok=True)
    local_weights_path = os.path.join(output_dir, 'autoencoder.pt')
    torch.save(autoencoder.state_dict(), local_weights_path)

    del autoencoder, optimizer, train_dataloader, train_dataset, scaler
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return client_id, local_weights_path, last_loss


def client_statics_task(client_id, datasets):
    """Compute local min/max statistics for federated scaler aggregation."""
    train_dataset = datasets['client_' + str(client_id)]
    train_dataloader = DataLoader(
        train_dataset, batch_size=32, shuffle=True,
        num_workers=0, drop_last=False, collate_fn=collate_fn,
    )

    scaler = FederatedMinMaxScaler(modal_names=NORMALIZE_MODALITIES, device='cpu')
    scaler.fit_from_dataloader(train_dataloader)

    return {
        m: {
            'min': scaler.modal_stats[m]['min'].cpu(),
            'max': scaler.modal_stats[m]['max'].cpu(),
        }
        for m in NORMALIZE_MODALITIES
    }


def aggregate_global_stats(client_stats_list):
    """Aggregate per-client min/max into global min/max (element-wise)."""
    modalities = client_stats_list[0].keys()
    global_stats = {}
    for modal in modalities:
        client_mins = [cs[modal]['min'] for cs in client_stats_list]
        client_maxs = [cs[modal]['max'] for cs in client_stats_list]
        global_stats[modal] = {
            'min': torch.min(torch.stack(client_mins), dim=0)[0],
            'max': torch.max(torch.stack(client_maxs), dim=0)[0],
        }
    return global_stats


def fedAvg(local_weights_path_list):
    """Average floating-point client weights (FedAvg)."""
    client_weights = [
        torch.load(path, map_location='cpu', weights_only=True)
        for path in local_weights_path_list
    ]

    new_weights = {}
    for key in client_weights[0].keys():
        stacked = torch.stack([w[key] for w in client_weights])
        if stacked.dtype.is_floating_point:
            new_weights[key] = stacked.mean(dim=0)
    return new_weights


def test_global_model(autoencoder, test_loader, device, scaler):
    autoencoder.to(device)
    autoencoder.eval()
    recon_loss = 0.0
    with torch.no_grad():
        for batch_data, batch_mask, _, _ in test_loader:
            batch_data = scaler.transform_batch(batch_data)
            for key, value in batch_data.items():
                batch_data[key] = value.to(device)
            batch_mask = batch_mask.to(device)

            _, _, recon_list = autoencoder(batch_data, batch_mask)
            batch_recon_loss = compute_reconstuct_loss(recon_list, batch_data, batch_mask)
            recon_loss += batch_recon_loss.item()

    steps = len(test_loader)
    return recon_loss / steps if steps > 0 else 0.0


def federated_learning_mp(val_dir, test_dir, config, train_dir, max_workers=4):
    device_cfg = config.get('device', {})
    global_device = parse_device(device_cfg)

    hypers = config['fed_hypers']
    mode = config['mode']
    n_clients = hypers['n_clients']
    n_rounds = hypers['n_rounds']
    early_stopping = hypers['earlystopping']
    nums = 0

    print(f"Mode: {mode} | Clients: {n_clients} | Rounds: {n_rounds}")
    print(f"Global device: {global_device}")
    print(f"Train dir: {train_dir}")
    print(f"Val dir:   {val_dir}")
    print(f"Test dir:  {test_dir}")

    val_dataset = TCGAMultiModalDataset(
        data_dir=val_dir, cancer_type_file='clinical_aligned.csv', min_modals=1)
    test_dataset = TCGAMultiModalDataset(
        data_dir=test_dir, cancer_type_file='clinical_aligned.csv', min_modals=1)
    val_dataloader = DataLoader(
        val_dataset, batch_size=hypers['val_batch_size'], shuffle=False,
        num_workers=2, collate_fn=collate_fn)
    test_dataloader = DataLoader(
        test_dataset, batch_size=hypers['test_batch_size'], shuffle=False,
        num_workers=2, collate_fn=collate_fn)

    for i in range(n_clients):
        client_dir = os.path.join(train_dir, f'client_{i}')
        if not os.path.exists(client_dir):
            raise FileNotFoundError(
                f"Client folder not found: {client_dir}\n"
                f"Please run federated non-IID split first."
            )

    autoencoder = build_model()
    autoencoder.to(global_device)
    save_dir = os.path.join(RESULTS_DIR, mode, 'global')
    os.makedirs(save_dir, exist_ok=True)
    global_weights_path = os.path.join(save_dir, 'autoencoder.pt')
    torch.save(autoencoder.state_dict(), global_weights_path)
    print(f"Global model initialized and saved to {global_weights_path}")

    client_datasets = {
        f"client_{i}": load_dataset_for_client(client_id=i, train_dir=train_dir)
        for i in range(n_clients)
    }

    print("\n===== Computing client statistics (federated scaler) =====")
    client_stats_list = []
    with ProcessPoolExecutor(max_workers=max_workers) as executor:
        futures = [
            executor.submit(client_statics_task, client_id=i, datasets=client_datasets)
            for i in range(n_clients)
        ]
        for future in as_completed(futures):
            stats = future.result()
            client_stats_list.append(stats)
            print(f"  Client stats collected: {list(stats.keys())}")

    modal_stats = aggregate_global_stats(client_stats_list)
    modal_stats_path = os.path.join(save_dir, 'modal_stats.pt')

    scaler = FederatedMinMaxScaler(modal_names=NORMALIZE_MODALITIES, device=global_device)
    scaler.modal_stats = modal_stats
    scaler._fitted = True
    scaler.save_stats(modal_stats_path)
    print(f"Global scaler stats aggregated and saved to {modal_stats_path}")

    best_val_loss = np.inf
    best_round = -1

    print(f"\n===== Federated training: {n_rounds} rounds =====")
    for round_idx in range(n_rounds):
        print(f"\n----- Round {round_idx + 1}/{n_rounds} -----")
        local_weights_paths = []
        losses = []

        with ProcessPoolExecutor(max_workers=max_workers) as executor:
            futures = [
                executor.submit(
                    client_train_task,
                    client_id=i,
                    global_weights_path=global_weights_path,
                    config=config,
                    scaler_stats=modal_stats,
                    datasets=client_datasets,
                )
                for i in range(n_clients)
            ]
            for future in as_completed(futures):
                client_id, weights_path, loss = future.result()
                loss_val = loss.get('total_loss', loss.get('recon_loss', 0)) if isinstance(loss, dict) else loss
                print(f"  Client {client_id} finished | loss: {loss_val:.4f}")
                local_weights_paths.append(weights_path)
                losses.append(loss_val)

        avg_loss = np.mean(losses) if losses else 0
        print(f"  Round {round_idx + 1} avg client loss: {avg_loss:.4f}")

        print("  Aggregating weights (FedAvg)...")
        global_weights = fedAvg(local_weights_paths)
        autoencoder.load_state_dict(global_weights)
        autoencoder.to(global_device)
        torch.save(autoencoder.state_dict(), global_weights_path)

        val_result = compute_val_loss(autoencoder, scaler, val_dataloader, device=global_device)
        val_recon_loss = (
            val_result.get('val_recon_loss', val_result.get('recon_loss', 0))
            if isinstance(val_result, dict) else val_result
        )
        print(f"  Round {round_idx + 1} val_recon_loss: {val_recon_loss:.4f}")

        if val_recon_loss < best_val_loss:
            best_val_loss = val_recon_loss
            best_round = round_idx + 1
            best_path = os.path.join(save_dir, 'best_autoencoder.pt')
            torch.save(autoencoder.state_dict(), best_path)
            print(f"  Best model saved | val_recon_loss = {best_val_loss:.4f}")
            nums = 0
        else:
            nums += 1
            if nums > early_stopping:
                break

    print("\n===== Final global test =====")
    best_path = os.path.join(save_dir, 'best_autoencoder.pt')
    if os.path.exists(best_path):
        a_w = torch.load(best_path, map_location='cpu', weights_only=True)
        autoencoder.load_state_dict(a_w)
        print(f"Loaded best model from round {best_round}")

    test_recon_loss = test_global_model(autoencoder, test_dataloader, global_device, scaler)
    print(f"  Global Test Reconstruct Loss: {test_recon_loss:.4f}")
    print(f"\nFederated Learning Finished! Best round: {best_round}")


if __name__ == "__main__":
    import torch.multiprocessing as mp

    SEED = 42
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)

    try:
        mp.set_start_method('spawn', force=True)
    except RuntimeError:
        pass

    yaml_path = os.path.join(CODE_DIR, 'config.yaml')
    with open(yaml_path, 'rb') as f:
        config = yaml.load(f.read(), Loader=yaml.FullLoader)

    aligned_dir = os.path.join(DATASETS_DIR, 'pancanAtlas', 'cleaned', 'aligned')
    federated_learning_mp(
        val_dir=os.path.join(aligned_dir, 'validation'),
        test_dir=os.path.join(aligned_dir, 'test'),
        config=config,
        train_dir=os.path.join(aligned_dir, 'train'),
        max_workers=config.get('max_workers', 4),
    )

import torch
import torch.nn.functional as F
import torch.nn as nn


MODAL_ORDER = ['CNV', 'Methylation', 'miRNA', 'mRNA', 'Mutation']
BINARY_MODALITIES = {'Mutation'}


def compute_reconstuct_loss(recon_list, batch_data, batch_mask):
    recon_loss = 0.0
    total_count = 0

    for m, (key, modal_data) in enumerate(batch_data.items()):
        recon = recon_list[m]
        present_mask = (batch_mask[:, m] == 1).unsqueeze(-1)
        n_present = present_mask.sum()
        if n_present == 0:
            continue

        if key in BINARY_MODALITIES:
            modal_recon_loss = F.binary_cross_entropy_with_logits(
                recon, modal_data, reduction='none')
        else:
            modal_recon_loss = F.mse_loss(recon, modal_data, reduction='none')

        recon_loss += torch.sum(modal_recon_loss * present_mask)
        total_count += n_present

    return recon_loss / total_count if total_count > 0 else torch.tensor(0.0, device=recon_list[0].device)




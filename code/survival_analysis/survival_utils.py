import os
import sys

import numpy as np
import pandas as pd
import torch

_HERE = os.path.dirname(os.path.abspath(__file__))
_CODE_DIR = os.path.dirname(_HERE)
if _CODE_DIR not in sys.path:
    sys.path.insert(0, _CODE_DIR)

from dataset import TCGAMultiModalDataset

NORMALIZE_MODALITIES = ['CNV', 'Methylation', 'miRNA', 'mRNA']


def c_index(time, event, risk):
    time = np.asarray(time, dtype=np.float64)
    event = np.asarray(event, dtype=np.float64)
    risk = np.asarray(risk, dtype=np.float64)
    if len(time) < 2 or event.sum() < 1:
        return float('nan')
    comp = (event[:, None] == 1) & (time[None, :] > time[:, None])
    den = comp.sum()
    if den == 0:
        return float('nan')
    wins = comp & (risk[:, None] > risk[None, :])
    ties = comp & (risk[:, None] == risk[None, :])
    return float((wins.sum() + 0.5 * ties.sum()) / den)


def masked_logsumexp_rows(risk, time, chunk=1024):
    """Compute log sum_j exp(risk_j) over {j : time_j >= time_i}."""
    n = risk.numel()
    out = torch.empty(n, device=risk.device, dtype=risk.dtype)
    neg = torch.tensor(float('-inf'), device=risk.device, dtype=risk.dtype)
    for start in range(0, n, chunk):
        stop = min(start + chunk, n)
        in_set = time.unsqueeze(0) >= time[start:stop].unsqueeze(1)
        out[start:stop] = torch.logsumexp(
            risk.unsqueeze(0).expand_as(in_set).masked_fill(~in_set, neg), dim=1)
    return out


def load_split(split_dir, clinical_file, time_col, event_col):
    """Load one dataset split together with valid survival times, events, and cancer types."""
    base = TCGAMultiModalDataset(
        data_dir=split_dir, cancer_type_file=clinical_file, min_modals=1)
    clin = pd.read_csv(os.path.join(split_dir, clinical_file), index_col=0)
    clin.index = clin.index.astype(str)

    t = pd.to_numeric(clin[time_col], errors='coerce')
    e = pd.to_numeric(clin[event_col], errors='coerce')
    valid = t.notna() & e.notna() & np.isfinite(t) & (t > 0) & np.isfinite(e)

    tmap = t[valid].to_dict()
    emap = e[valid].to_dict()
    ctmap = clin['type'].astype(str).to_dict() if 'type' in clin.columns else {}
    keep = [i for i in range(len(base)) if base.patients[base.valid_idx[i]] in tmap]
    return base, keep, tmap, emap, ctmap

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn import MultiheadAttention


class LinearLayer(nn.Module):
    """Linear + LayerNorm + optional activation."""

    def __init__(self, input_dim, output_dim, isNorm=True, activation=None):
        super().__init__()
        self.linear_layer = nn.Linear(input_dim, output_dim)
        self.norm = nn.LayerNorm(output_dim) if isNorm else None

        self.activation = None
        if activation is not None:
            if activation == 'relu':
                self.activation = F.relu
            elif activation == 'sigmoid':
                self.activation = torch.sigmoid
            elif activation == 'tanh':
                self.activation = torch.tanh
            elif activation == 'leakyrelu':
                self.activation = nn.LeakyReLU(0.01)

    def forward(self, input_x):
        x = self.linear_layer(input_x)
        if self.norm is not None:
            x = self.norm(x)
        if self.activation is not None:
            x = self.activation(x)
        return x


class TransformerLayer(nn.Module):
    def __init__(self, d_model=128, nhead=8, dim_feedforward=512,
                 dropout=0.1, activation='gelu', batch_first=True):
        super().__init__()
        self.self_attn = MultiheadAttention(
            embed_dim=d_model, num_heads=nhead, dropout=dropout,
            batch_first=batch_first)
        self.norm1 = nn.LayerNorm(d_model)
        self.dropout1 = nn.Dropout(dropout)

    def forward(self, src, src_key_padding_mask=None):
        src2 = self.norm1(src)
        attn_output, _ = self.self_attn(
            src2, src2, src2, key_padding_mask=src_key_padding_mask, need_weights=False)
        if src_key_padding_mask is not None:
            attn_output = attn_output.masked_fill(src_key_padding_mask.unsqueeze(-1), 0)
        return src + self.dropout1(attn_output)


class ModalEncoder(nn.Module):
    """Encodes raw modality data to a latent feature vector."""

    def __init__(self, input_dim, latent_dim=128):
        super().__init__()
        self.latent_dim = latent_dim
        self.mlp = nn.Sequential(
            LinearLayer(input_dim, 768, activation='leakyrelu'),
            LinearLayer(768, 512, activation='leakyrelu'),
            LinearLayer(512, 256, activation='leakyrelu'),
        )
        self.feature_head = nn.Sequential(
            nn.Linear(256, latent_dim),
            nn.LayerNorm(latent_dim),
        )

    def forward(self, x):
        return self.feature_head(self.mlp(x))


class ModalDecoder(nn.Module):
    """Decodes fused latent z back to modality data space."""

    SUPPORTED_ACTIVATIONS = {'none', 'sigmoid', 'softplus', 'tanh', 'relu'}

    def __init__(self, output_dim, latent_dim=256, output_activation='none'):
        super().__init__()
        assert output_activation in self.SUPPORTED_ACTIVATIONS, \
            f"output_activation must be one of {self.SUPPORTED_ACTIVATIONS}, got '{output_activation}'"

        self.mlp = nn.Sequential(
            LinearLayer(latent_dim, 256, activation='leakyrelu'),
            LinearLayer(256, 512, activation='leakyrelu'),
            LinearLayer(512, 768, activation='leakyrelu'),
            nn.Linear(768, output_dim),
        )
        self.output_activation_name = output_activation

        if output_activation == 'sigmoid':
            self.output_act = torch.sigmoid
        elif output_activation == 'softplus':
            self.output_act = F.softplus
        elif output_activation == 'tanh':
            self.output_act = torch.tanh
        elif output_activation == 'relu':
            self.output_act = F.relu
        else:
            self.output_act = None

    def forward(self, z):
        x = self.mlp(z)
        if self.output_act is not None:
            x = self.output_act(x)
        return x


class TransformerFusion(nn.Module):
    """Fuses per-modality features into a single latent vector z."""

    def __init__(self, modal_feat_dim=128, num_modals=5, fused_latent_dim=256):
        super().__init__()
        self.num_modals = num_modals
        self.modal_feat_dim = modal_feat_dim
        self.fused_latent_dim = fused_latent_dim

        self.modal_pos_emb = nn.Embedding(num_modals, modal_feat_dim)
        self.transformer_encoder = TransformerLayer(
            d_model=modal_feat_dim, nhead=8, dim_feedforward=512,
            dropout=0.1, activation='gelu', batch_first=True)
        self.fusion_head = nn.Sequential(
            nn.Linear(modal_feat_dim * num_modals, 256),
            nn.LeakyReLU(),
            nn.Linear(256, fused_latent_dim),
        )

    def forward(self, modal_feat_list, batch_mask):
        N = batch_mask.shape[0]
        feat_stack = torch.stack(modal_feat_list, dim=1)

        modal_ids = torch.arange(self.num_modals, device=feat_stack.device)
        pos_emb = self.modal_pos_emb(modal_ids)
        feat_stack = feat_stack + pos_emb.unsqueeze(0)

        mask_expand = batch_mask.unsqueeze(-1).expand_as(feat_stack)
        feat_stack = feat_stack * mask_expand

        padding_mask = (batch_mask == 0)
        all_missing = padding_mask.all(dim=1, keepdim=True)
        padding_mask = padding_mask & ~all_missing

        feat_fused = self.transformer_encoder(feat_stack, src_key_padding_mask=padding_mask)
        feat_fused = feat_fused * mask_expand
        feat_concat = feat_fused.reshape(N, -1)
        return self.fusion_head(feat_concat)


class ConditionalNN(nn.Module):
    def __init__(self, num_modals, dim):
        super().__init__()
        self.modal_emb = nn.Parameter(torch.empty(num_modals, dim))
        nn.init.normal_(self.modal_emb, 0, 0.02)
        self.norm = nn.LayerNorm(dim)

    def forward(self, z):
        cond = z.unsqueeze(1) + self.modal_emb.unsqueeze(0)
        return self.norm(cond)


class AutoEncoder(nn.Module):
    """Multi-modal AutoEncoder supporting missing-modality masking and cross-modal reconstruction."""

    def __init__(self, encoders, decoders, num_modals=5, fused_latent_dim=256):
        super().__init__()
        self.encoders = nn.ModuleList(encoders)
        self.decoders = nn.ModuleList(decoders)
        self.num_modals = num_modals
        self.fused_latent_dim = fused_latent_dim
        self.fusionModel = TransformerFusion(
            modal_feat_dim=128, num_modals=num_modals, fused_latent_dim=fused_latent_dim)
        self.conditionalNN = ConditionalNN(num_modals=num_modals, dim=fused_latent_dim)

    def encode(self, batch_data, batch_mask):
        """Encode present modalities only to avoid LayerNorm distortion from zero placeholders."""
        N = batch_mask.shape[0]
        feature_list = []

        for m, (_, modal_data) in enumerate(batch_data.items()):
            valid_idx = batch_mask[:, m].bool()
            if valid_idx.any():
                feat_valid = self.encoders[m](modal_data[valid_idx])
                feat_full = torch.zeros(N, feat_valid.shape[-1], device=modal_data.device)
                feat_full[valid_idx] = feat_valid
            else:
                feat_full = torch.zeros(N, self.encoders[m].latent_dim, device=modal_data.device)
            feature_list.append(feat_full)

        return feature_list

    def fuse(self, feature_list, batch_mask):
        return self.fusionModel(feature_list, batch_mask)

    def decode(self, z, gen_modal_onehot=None):
        cond_fused = self.conditionalNN(z)
        return [self.decoders[m](cond_fused[:, m, :]) for m in range(self.num_modals)]

    def forward(self, batch_data, batch_mask):
        feature_list = self.encode(batch_data, batch_mask)
        z = self.fuse(feature_list, batch_mask)
        recon_list = self.decode(z)
        return feature_list, z, recon_list

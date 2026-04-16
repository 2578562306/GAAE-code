from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class SparseGraphAttentionLayer(nn.Module):
    def __init__(
        self,
        in_dim: int,
        out_dim: int,
        alpha: float,
        dropout: float,
        concat: bool = True,
        residual_mode: str = "gated",
    ) -> None:
        super().__init__()
        self.out_dim = out_dim
        self.alpha = alpha
        self.dropout = dropout
        self.concat = concat
        self.residual_mode = residual_mode

        self.W = nn.Parameter(torch.empty(in_dim, out_dim))
        self.a = nn.Parameter(torch.empty(2 * out_dim, 1))
        nn.init.xavier_uniform_(self.W)
        nn.init.xavier_uniform_(self.a)

        if residual_mode in {"fixed", "gated"}:
            self.residual = nn.Linear(in_dim, out_dim) if in_dim != out_dim else nn.Identity()
        else:
            self.residual = None

        if residual_mode == "gated":
            self.res_logit = nn.Parameter(torch.tensor(-2.0))
        else:
            self.res_logit = None

    def forward(self, x: torch.Tensor, edge_index: torch.LongTensor) -> torch.Tensor:
        src, dst = edge_index
        n = x.size(0)

        h = x @ self.W
        edge_h = torch.cat([h[src], h[dst]], dim=1)
        e = F.leaky_relu(edge_h @ self.a, negative_slope=self.alpha).squeeze(-1)
        e = torch.clamp(e, min=-10.0, max=10.0)

        exp_e = torch.exp(e)
        denom = torch.zeros(n, device=x.device).index_add_(0, src, exp_e) + 1e-12
        attn = exp_e / denom[src]
        attn = F.dropout(attn, p=self.dropout, training=self.training)

        out = torch.zeros(n, self.out_dim, device=x.device)
        out.index_add_(0, src, attn.unsqueeze(-1) * h[dst])

        if self.residual is not None:
            res = self.residual(x)
            if self.residual_mode == "fixed":
                out = out + res
            elif self.residual_mode == "gated":
                out = out + torch.sigmoid(self.res_logit) * res

        if self.concat:
            return F.elu(out)
        return out


class GAAE(nn.Module):
    def __init__(
        self,
        input_dim: int,
        hidden_dim: int,
        latent_dim: int,
        nheads: int,
        decode_heads: int,
        alpha: float,
        dropout: float,
        residual_mode: str = "gated",
        edge_decoder: str = "bilinear",
        adaptive_loss: bool = True,
    ) -> None:
        super().__init__()
        self.dropout = dropout
        self.edge_decoder = edge_decoder
        self.adaptive_loss = adaptive_loss

        self.enc_heads = nn.ModuleList(
            [
                SparseGraphAttentionLayer(
                    in_dim=input_dim,
                    out_dim=hidden_dim,
                    alpha=alpha,
                    dropout=dropout,
                    concat=True,
                    residual_mode=residual_mode,
                )
                for _ in range(nheads)
            ]
        )
        self.enc_out = SparseGraphAttentionLayer(
            in_dim=hidden_dim * nheads,
            out_dim=latent_dim,
            alpha=alpha,
            dropout=dropout,
            concat=False,
            residual_mode=residual_mode,
        )

        self.dec_heads = nn.ModuleList(
            [
                SparseGraphAttentionLayer(
                    in_dim=latent_dim,
                    out_dim=hidden_dim,
                    alpha=alpha,
                    dropout=dropout,
                    concat=True,
                    residual_mode=residual_mode,
                )
                for _ in range(decode_heads)
            ]
        )
        self.dec_out = SparseGraphAttentionLayer(
            in_dim=hidden_dim * decode_heads,
            out_dim=input_dim,
            alpha=alpha,
            dropout=dropout,
            concat=False,
            residual_mode=residual_mode,
        )

        if edge_decoder == "bilinear":
            self.edge_W = nn.Parameter(torch.empty(latent_dim, latent_dim))
            nn.init.xavier_uniform_(self.edge_W)
        else:
            self.edge_W = None

        if adaptive_loss:
            self.log_sigma_struct = nn.Parameter(torch.tensor(0.0))
            self.log_sigma_feat = nn.Parameter(torch.tensor(0.0))
        else:
            self.log_sigma_struct = None
            self.log_sigma_feat = None

    def encode(self, x: torch.Tensor, edge_index: torch.LongTensor) -> torch.Tensor:
        x = F.dropout(x, p=self.dropout, training=self.training)
        h = torch.cat([head(x, edge_index) for head in self.enc_heads], dim=1)
        h = F.dropout(h, p=self.dropout, training=self.training)
        return self.enc_out(h, edge_index)

    def decode_features(self, z: torch.Tensor, edge_index: torch.LongTensor) -> torch.Tensor:
        h = torch.cat([head(z, edge_index) for head in self.dec_heads], dim=1)
        h = F.dropout(h, p=self.dropout, training=self.training)
        return self.dec_out(h, edge_index)

    def edge_logits(self, z: torch.Tensor, edge_pairs: torch.LongTensor) -> torch.Tensor:
        u, v = edge_pairs
        if self.edge_decoder == "bilinear" and self.edge_W is not None:
            return ((z[u] @ self.edge_W) * z[v]).sum(dim=1)
        return (z[u] * z[v]).sum(dim=1)

    def weighted_loss(
        self,
        struct_loss: torch.Tensor,
        feat_loss: torch.Tensor,
        struct_w: float,
        feat_w: float,
    ) -> torch.Tensor:
        if not self.adaptive_loss or self.log_sigma_struct is None:
            return struct_w * struct_loss + feat_w * feat_loss
        return (
            torch.exp(-self.log_sigma_struct) * struct_loss
            + self.log_sigma_struct
            + torch.exp(-self.log_sigma_feat) * feat_loss
            + self.log_sigma_feat
        )

    def forward(self, x: torch.Tensor, edge_index: torch.LongTensor) -> tuple[torch.Tensor, torch.Tensor]:
        z = self.encode(x, edge_index)
        x_recon = self.decode_features(z, edge_index)
        return z, x_recon


__all__ = [
    "GAAE",
    "SparseGraphAttentionLayer",
]

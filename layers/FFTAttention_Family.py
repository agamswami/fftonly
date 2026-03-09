import torch
import torch.nn as nn
import torch.nn.functional as F
from math import sqrt


class FFTEmbedding(nn.Module):
    """
    FFT-only tokenizer.
    Input shape expected: [B, N, D]
    where:
      B = batch size
      N = number of variables / tokens
      D = pseudo-token dimension (configs.d_model)

    We apply FFT along the last dimension D and convert
    the signal into a frequency-domain representation.
    """

    def __init__(self, d_model: int):
        super().__init__()
        self.d_model = d_model

        # rfft output length for input length d_model
        fft_dim = d_model // 2 + 1

        # project FFT magnitude back to same dimension
        self.proj = nn.Linear(fft_dim, d_model)

    def forward(self, x):
        # x: [B, N, D]
        x_fft = torch.fft.rfft(x, dim=-1)          # [B, N, D_fft]
        x_mag = torch.abs(x_fft)                   # magnitude only
        x_out = self.proj(x_mag)                   # [B, N, D]
        return x_out


class GeomAttention(nn.Module):
    def __init__(self, mask_flag=False, factor=5, scale=None, attention_dropout=0.1,
                 output_attention=False, alpha=1.0):
        super().__init__()
        self.scale = scale
        self.mask_flag = mask_flag
        self.output_attention = output_attention
        self.dropout = nn.Dropout(attention_dropout)
        self.alpha = alpha

    def forward(self, queries, keys, values, attn_mask=None, tau=None, delta=None):
        B, L, H, E = queries.shape
        _, S, _, _ = values.shape
        scale = self.scale or 1. / sqrt(E)

        dot_product = torch.einsum("blhe,bshe->bhls", queries, keys)

        queries_norm2 = torch.sum(queries ** 2, dim=-1)
        keys_norm2 = torch.sum(keys ** 2, dim=-1)
        queries_norm2 = queries_norm2.permute(0, 2, 1).unsqueeze(-1)
        keys_norm2 = keys_norm2.permute(0, 2, 1).unsqueeze(-2)
        wedge_norm2 = queries_norm2 * keys_norm2 - dot_product ** 2
        wedge_norm2 = F.relu(wedge_norm2)
        wedge_norm = torch.sqrt(wedge_norm2 + 1e-8)

        scores = ((1 - self.alpha) * dot_product + self.alpha * wedge_norm) * scale

        if self.mask_flag:
            if attn_mask is None:
                attn_mask = torch.tril(torch.ones(L, S)).to(scores.device)
            scores.masked_fill_(attn_mask.unsqueeze(1).unsqueeze(2) == 0, float('-inf'))

        attn = self.dropout(torch.softmax(scores, dim=-1))
        out = torch.einsum("bhls,bshd->blhd", attn, values)

        if self.output_attention:
            return out.contiguous(), attn
        return out.contiguous(), scores.abs().mean()


class GeomAttentionLayer(nn.Module):
    def __init__(self, attention, d_model, requires_grad=True, wv='db1', m=3,
                 d_channel=None, kernel_size=None, geomattn_dropout=0.1):
        """
        Same signature as original GeomAttentionLayer so the repo keeps working,
        but internally this uses FFT instead of SWT.
        """
        super().__init__()

        self.attention = attention
        self.d_model = d_model

        # FFT tokenizer replacing SWT
        self.fft_embedding = FFTEmbedding(d_model=d_model)

        self.query_projection = nn.Linear(d_model, d_model)
        self.key_projection = nn.Linear(d_model, d_model)
        self.value_projection = nn.Linear(d_model, d_model)

        self.out_projection = nn.Linear(d_model, d_model)
        self.proj_dropout = nn.Dropout(geomattn_dropout)

    def forward(self, queries, keys, values, attn_mask=None, tau=None, delta=None):
        """
        Input:
          queries, keys, values: [B, N, D]
        Output:
          out: [B, N, D]
        """
        # Keep the original SimpleTM axis semantics:
        # input is [B, N, D], FFT is applied on D, and attention runs over D.
        queries = self.fft_embedding(queries)
        keys = self.fft_embedding(keys)
        values = self.fft_embedding(values)

        queries = self.query_projection(queries).unsqueeze(2).permute(0, 3, 2, 1)
        keys = self.key_projection(keys).unsqueeze(2).permute(0, 3, 2, 1)
        values = self.value_projection(values).unsqueeze(2).permute(0, 3, 2, 1)

        out, attn = self.attention(
            queries,
            keys,
            values,
            attn_mask=attn_mask,
            tau=tau,
            delta=delta
        )

        out = out.permute(0, 3, 2, 1).squeeze(2)
        out = self.proj_dropout(self.out_projection(out))

        return out, attn

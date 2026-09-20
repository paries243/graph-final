import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.init import xavier_uniform_, constant_

class CosinePositionalEmbedding(nn.Module):
    def __init__(self, d_model: int, max_len: int = 512):
        super().__init__()
        pe = 0.1 * torch.randn(max_len, d_model)
        position = torch.arange(0, max_len).unsqueeze(1).float()
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * -(math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", pe.unsqueeze(0))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.pe[:, :x.size(1), :]

class MultiHeadAttention(nn.Module):
    def __init__(self, d_model: int, d_feature: int, n_heads: int, dropout: float, kq_same: bool = True, bias: bool = True):
        super().__init__()
        self.d_model = d_model
        self.d_k = d_feature
        self.h = n_heads
        self.kq_same = kq_same

        self.v_linear = nn.Linear(d_model, d_model, bias=bias)
        self.k_linear = nn.Linear(d_model, d_model, bias=bias)
        if not kq_same:
            self.q_linear = nn.Linear(d_model, d_model, bias=bias)
        self.dropout = nn.Dropout(dropout)
        self.out_proj = nn.Linear(d_model, d_model, bias=bias)

        self._reset_parameters(bias)

    def _reset_parameters(self, bias: bool):
        xavier_uniform_(self.k_linear.weight)
        xavier_uniform_(self.v_linear.weight)
        if not self.kq_same:
            xavier_uniform_(self.q_linear.weight)
        if bias:
            constant_(self.k_linear.bias, 0.0)
            constant_(self.v_linear.bias, 0.0)
            if not self.kq_same:
                constant_(self.q_linear.bias, 0.0)
            constant_(self.out_proj.bias, 0.0)

    def forward(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, mask: torch.Tensor, zero_pad: bool = False) -> torch.Tensor:
        bs = q.size(0)
        k = self.k_linear(k).view(bs, -1, self.h, self.d_k).transpose(1, 2)
        q = (self.k_linear(q) if self.kq_same else self.q_linear(q)).view(bs, -1, self.h, self.d_k).transpose(1, 2)
        v = self.v_linear(v).view(bs, -1, self.h, self.d_k).transpose(1, 2)

        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.d_k)
        scores = scores.masked_fill(mask == 0, -1e32)
        scores = F.softmax(scores, dim=-1)

        if zero_pad:
            pad_zero = torch.zeros(bs, self.h, 1, scores.size(-1), device=q.device)
            scores = torch.cat([pad_zero, scores[:, :, 1:, :]], dim=2)

        scores = self.dropout(scores)
        concat = torch.matmul(scores, v).transpose(1, 2).contiguous().view(bs, -1, self.d_model)
        return self.out_proj(concat)

class TransformerLayer(nn.Module):
    def __init__(self, d_model: int, d_feature: int, d_ff: int, n_heads: int, dropout: float, kq_same: bool = True):
        super().__init__()
        self.masked_attn_head = MultiHeadAttention(d_model, d_feature, n_heads, dropout, kq_same=kq_same)
        self.layer_norm1 = nn.LayerNorm(d_model)
        self.dropout1 = nn.Dropout(dropout)
        self.linear1 = nn.Linear(d_model, d_ff)
        self.activation = nn.ReLU()
        self.dropout = nn.Dropout(dropout)
        self.linear2 = nn.Linear(d_ff, d_model)
        self.layer_norm2 = nn.LayerNorm(d_model)
        self.dropout2 = nn.Dropout(dropout)

    def forward(self, mask: int, query: torch.Tensor, key: torch.Tensor, values: torch.Tensor, apply_pos: bool = True) -> torch.Tensor:
        seqlen = query.size(1)
        nopeek_mask = torch.triu(torch.ones((1, 1, seqlen, seqlen), device=query.device), diagonal=mask) == 0

        query2 = self.masked_attn_head(query, key, values, mask=nopeek_mask, zero_pad=(mask == 0))
        query = self.layer_norm1(query + self.dropout1(query2))

        if apply_pos:
            query2 = self.linear2(self.dropout(self.activation(self.linear1(query))))
            query = self.layer_norm2(query + self.dropout2(query2))
        return query

class simpleKT(nn.Module):
    def __init__(
        self,
        num_concepts: int,
        num_questions: int,
        d_model: int = 256,
        d_ff: int = 256,
        n_blocks: int = 2,
        num_attn_heads: int = 4,
        dropout: float = 0.1,
        final_fc_dim: int = 256,
        final_fc_dim2: int = 256,
        seq_len: int = 500,
        emb_type: str = "qid",
        kq_same: int = 1,
    ):
        super().__init__()
        self.num_concepts = num_concepts
        self.num_questions = num_questions
        self.d_model = d_model
        self.emb_type = emb_type
        self.kq_same = kq_same == 1

        self.q_embed = nn.Embedding(num_concepts, d_model)
        self.qa_embed = nn.Embedding(2, d_model)

        if num_questions > 0 and "norasch" not in emb_type:
            self.difficult_param = nn.Embedding(num_questions + 1, d_model)
            self.q_embed_diff = nn.Embedding(num_concepts + 1, d_model)

        self.blocks = nn.ModuleList([
            TransformerLayer(
                d_model=d_model,
                d_feature=d_model // num_attn_heads,
                d_ff=d_ff,
                n_heads=num_attn_heads,
                dropout=dropout,
                kq_same=self.kq_same
            )
            for _ in range(n_blocks)
        ])
        self.position_emb = CosinePositionalEmbedding(d_model=d_model, max_len=seq_len + 1)

        self.out = nn.Sequential(
            nn.Linear(d_model * 2, final_fc_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(final_fc_dim, final_fc_dim2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(final_fc_dim2, 1)
        )

        self._reset_parameters()

    def _reset_parameters(self):
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)
        if hasattr(self, "difficult_param"):
            constant_(self.difficult_param.weight, 0.0)

    def forward(self, batch: dict, train: bool = False) -> torch.Tensor:
        c, q, r = batch["cseqs"].long(), batch["qseqs"].long(), batch["rseqs"].long()
        cshft, qshft, rshft = batch["shft_cseqs"].long(), batch["shft_qseqs"].long(), batch["shft_rseqs"].long()

        q_data = torch.cat((c[:, 0:1], cshft), dim=1)
        pid_data = torch.cat((q[:, 0:1], qshft), dim=1)
        target = torch.cat((r[:, 0:1], rshft), dim=1)

        q_embed_data = self.q_embed(q_data)
        qa_embed_data = self.qa_embed(target.clamp(0, 1)) + q_embed_data

        if hasattr(self, "difficult_param"):
            q_embed_diff_data = self.q_embed_diff(q_data.clamp(0, self.num_concepts))
            pid_embed_data = self.difficult_param(pid_data.clamp(0, self.num_questions))
            q_embed_data = q_embed_data + pid_embed_data * q_embed_diff_data

        q_embed_data = q_embed_data + self.position_emb(q_embed_data)
        qa_embed_data = qa_embed_data + self.position_emb(qa_embed_data)

        x, y = q_embed_data, qa_embed_data
        for block in self.blocks:
            x = block(mask=0, query=x, key=x, values=y, apply_pos=True)

        concat_q = torch.cat([x, q_embed_data], dim=-1)
        preds = torch.sigmoid(self.out(concat_q).squeeze(-1))
        return preds[:, 1:]

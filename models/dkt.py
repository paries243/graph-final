import torch
import torch.nn as nn

class DKT(nn.Module):
    def __init__(self, num_concepts: int, emb_size: int = 64, hidden_size: int = 64, dropout: float = 0.1):
        super().__init__()
        self.num_concepts = num_concepts
        self.emb_size = emb_size
        self.hidden_size = hidden_size

        self.interaction_emb = nn.Embedding(num_concepts * 2, emb_size)
        self.lstm = nn.LSTM(emb_size, hidden_size, batch_first=True)
        self.dropout = nn.Dropout(dropout)
        self.out = nn.Linear(hidden_size, num_concepts)

    def forward(self, batch: dict, train: bool = False) -> torch.Tensor:
        c = batch["cseqs"].long()
        r = batch["rseqs"].long()
        shft_c = batch["shft_cseqs"].long()

        x = c + self.num_concepts * r.clamp(0, 1)
        xemb = self.interaction_emb(x)
        h, _ = self.lstm(xemb)
        h = self.dropout(h)
        y = torch.sigmoid(self.out(h))

        return torch.gather(y, dim=-1, index=shft_c.unsqueeze(-1)).squeeze(-1)

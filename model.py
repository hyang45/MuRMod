import torch
import torch.nn as nn


class MultiScaleOneHotCNN(nn.Module):
    """One-hot encoder: [B, 4, L] -> [B, L, hidden_dim]."""

    def __init__(self, hidden_dim=160, branch_channels=64, dropout=0.30):
        super().__init__()

        def make_branch(kernel_size):
            padding = kernel_size // 2
            return nn.Sequential(
                nn.Conv1d(4, branch_channels, kernel_size=kernel_size, padding=padding, bias=False),
                nn.BatchNorm1d(branch_channels),
                nn.GELU(),
                nn.Conv1d(branch_channels, branch_channels, kernel_size=kernel_size, padding=padding, bias=False),
                nn.BatchNorm1d(branch_channels),
                nn.GELU(),
                nn.Dropout(dropout),
            )

        self.conv3 = make_branch(3)
        self.conv5 = make_branch(5)
        self.conv7 = make_branch(7)

        self.proj = nn.Sequential(
            nn.Linear(branch_channels * 3, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )

    def forward(self, onehot):
        x3 = self.conv3(onehot)
        x5 = self.conv5(onehot)
        x7 = self.conv7(onehot)
        x = torch.cat([x3, x5, x7], dim=1)   # [B, 3C, L]
        x = x.permute(0, 2, 1).contiguous()  # [B, L, 3C]
        return self.proj(x)                  # [B, L, H]


class RiNALMoReducer(nn.Module):
    """RiNALMo reducer: [B, L, 1280] -> [B, L, hidden_dim]."""

    def __init__(self, in_dim=1280, hidden_dim=160, mid_dim=320, dropout=0.30):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(in_dim),
            nn.Linear(in_dim, mid_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(mid_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )

    def forward(self, x):
        return self.net(x)


class PhysicochemicalCNN(nn.Module):
    """Physicochemical encoder: [B, C, L] -> [B, L, hidden_dim]."""

    def __init__(self, physchem_dim=24, hidden_dim=160, branch_channels=32, dropout=0.30):
        super().__init__()

        def make_branch(kernel_size):
            padding = kernel_size // 2
            return nn.Sequential(
                nn.Conv1d(physchem_dim, branch_channels, kernel_size=kernel_size, padding=padding, bias=False),
                nn.BatchNorm1d(branch_channels),
                nn.GELU(),
                nn.Conv1d(branch_channels, branch_channels, kernel_size=kernel_size, padding=padding, bias=False),
                nn.BatchNorm1d(branch_channels),
                nn.GELU(),
                nn.Dropout(dropout),
            )

        self.conv3 = make_branch(3)
        self.conv5 = make_branch(5)
        self.conv7 = make_branch(7)

        self.proj = nn.Sequential(
            nn.Linear(branch_channels * 3, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )

    def forward(self, physchem):
        x3 = self.conv3(physchem)
        x5 = self.conv5(physchem)
        x7 = self.conv7(physchem)
        x = torch.cat([x3, x5, x7], dim=1)   # [B, 3C, L]
        x = x.permute(0, 2, 1).contiguous()  # [B, L, 3C]
        return self.proj(x)                  # [B, L, H]


class MultiHeadCenterAttentionPooling(nn.Module):
    """Center-guided multi-head attention pooling."""

    def __init__(self, input_dim, num_heads=8, dropout=0.30):
        super().__init__()
        if input_dim % num_heads != 0:
            raise ValueError(f"input_dim={input_dim} must be divisible by num_heads={num_heads}")

        self.attn = nn.MultiheadAttention(
            input_dim,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.context_norm = nn.LayerNorm(input_dim)
        self.mean_norm = nn.LayerNorm(input_dim)
        self.max_norm = nn.LayerNorm(input_dim)

    def forward(self, x):
        center_idx = x.size(1) // 2
        center_feat = x[:, center_idx, :]          # [B, D]
        query = center_feat.unsqueeze(1)           # [B, 1, D]

        context, attn_weights = self.attn(
            query=query,
            key=x,
            value=x,
            need_weights=True,
        )
        context_feat = self.context_norm(context.squeeze(1))
        max_feat = self.max_norm(torch.max(x, dim=1).values)
        mean_feat = self.mean_norm(torch.mean(x, dim=1))

        if attn_weights is not None and attn_weights.dim() == 3:
            attn_weights = attn_weights.squeeze(1)

        return center_feat, context_feat, max_feat, mean_feat, attn_weights


class BranchSequenceHead(nn.Module):
    """BiLSTM and center-attention sequence head."""

    def __init__(self, input_dim=160, lstm_hidden=128, attn_heads=8, branch_repr_dim=128, dropout=0.30):
        super().__init__()

        self.bilstm = nn.LSTM(
            input_size=input_dim,
            hidden_size=lstm_hidden,
            num_layers=1,
            batch_first=True,
            bidirectional=True,
        )

        lstm_dim = lstm_hidden * 2
        self.lstm_norm = nn.LayerNorm(lstm_dim)
        self.lstm_dropout = nn.Dropout(dropout)

        self.center_attention_pooling = MultiHeadCenterAttentionPooling(
            input_dim=lstm_dim,
            num_heads=attn_heads,
            dropout=dropout,
        )

        # center/context/max/mean/center*context/|center-context|
        pooled_dim = lstm_dim * 6

        self.repr_proj = nn.Sequential(
            nn.Linear(pooled_dim, 256),
            nn.LayerNorm(256),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(256, branch_repr_dim),
            nn.LayerNorm(branch_repr_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )

        self.classifier = nn.Linear(branch_repr_dim, 1)

    def forward(self, token_feat, return_aux=False):
        x, _ = self.bilstm(token_feat)
        x = self.lstm_norm(x)
        x = self.lstm_dropout(x)

        center_feat, context_feat, max_feat, mean_feat, attn_weights = self.center_attention_pooling(x)
        center_context_mul = center_feat * context_feat
        center_context_diff = torch.abs(center_feat - context_feat)

        pooled = torch.cat(
            [
                center_feat,
                context_feat,
                max_feat,
                mean_feat,
                center_context_mul,
                center_context_diff,
            ],
            dim=-1,
        )

        branch_repr = self.repr_proj(pooled)
        branch_logit = self.classifier(branch_repr)

        if return_aux:
            return branch_logit, {
                "branch_repr": branch_repr,
                "center_attention": attn_weights,
                "pooled_feature": pooled,
            }
        return branch_logit


class BranchPredictor(nn.Module):
    """Single-view predictor for one-hot, physicochemical, or RiNALMo input."""

    def __init__(
        self,
        branch_name,
        rinalmo_dim=1280,
        hidden_dim=160,
        rinalmo_mid_dim=320,
        lstm_hidden=128,
        physchem_dim=24,
        attn_heads=8,
        branch_repr_dim=128,
        dropout=0.30,
    ):
        super().__init__()

        branch_name = branch_name.lower()
        if branch_name not in {"onehot", "physchem", "rinalmo"}:
            raise ValueError(f"Unsupported branch_name={branch_name}")
        self.branch_name = branch_name

        if branch_name == "onehot":
            self.extractor = MultiScaleOneHotCNN(
                hidden_dim=hidden_dim,
                branch_channels=64,
                dropout=dropout,
            )
        elif branch_name == "physchem":
            self.extractor = PhysicochemicalCNN(
                physchem_dim=physchem_dim,
                hidden_dim=hidden_dim,
                branch_channels=32,
                dropout=dropout,
            )
        else:
            self.extractor = RiNALMoReducer(
                in_dim=rinalmo_dim,
                hidden_dim=hidden_dim,
                mid_dim=rinalmo_mid_dim,
                dropout=dropout,
            )

        self.sequence_head = BranchSequenceHead(
            input_dim=hidden_dim,
            lstm_hidden=lstm_hidden,
            attn_heads=attn_heads,
            branch_repr_dim=branch_repr_dim,
            dropout=dropout,
        )

    def forward(self, onehot=None, rinalmo_feat=None, physchem=None, return_aux=False):
        if self.branch_name == "onehot":
            if onehot is None:
                raise ValueError("onehot branch requires onehot input")
            token_feat = self.extractor(onehot)
        elif self.branch_name == "physchem":
            if physchem is None:
                raise ValueError("physchem branch requires physchem input")
            token_feat = self.extractor(physchem)
        else:
            if rinalmo_feat is None:
                raise ValueError("rinalmo branch requires rinalmo_feat input")
            token_feat = self.extractor(rinalmo_feat)

        if return_aux:
            branch_logit, aux = self.sequence_head(token_feat, return_aux=True)
            aux["branch_name"] = self.branch_name
            return branch_logit, aux
        return self.sequence_head(token_feat, return_aux=False)

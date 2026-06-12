import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from config import OBS_DIM_FULL as OBS_DIM, ACTION_DIM, HIDDEN_DIM, TCN_BLOCKS, TCN_KERNEL_SIZE, DROPOUT


class DepthwiseTCN(nn.Module):
    def __init__(self, input_dim, hidden_dim, num_blocks, kernel_size, dropout):
        super().__init__()
        self.input_proj = nn.Linear(input_dim, hidden_dim)
        self.blocks = nn.ModuleList()
        for i in range(num_blocks):
            dilation = 2 ** i
            padding = (kernel_size - 1) * dilation
            self.blocks.append(
                nn.Sequential(
                    nn.Conv1d(hidden_dim, hidden_dim, kernel_size,
                              padding=padding, dilation=dilation, groups=hidden_dim),
                    nn.Conv1d(hidden_dim, hidden_dim, 1),
                    nn.ReLU(),
                    nn.Dropout(dropout),
                )
            )
        self.norm = nn.LayerNorm(hidden_dim)

    def forward(self, x):
        # x: (B, T, input_dim)
        B, T, D = x.shape
        x = self.input_proj(x)
        x = x.transpose(1, 2)
        for block in self.blocks:
            residual = x
            out = block(x)
            if out.shape[-1] != residual.shape[-1]:
                out = out[..., :residual.shape[-1]]
            x = residual + out
        x = x.transpose(1, 2)
        x = self.norm(x)
        return x  # (B, T, H)


class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=1000):
        super().__init__()
        d_even = d_model if d_model % 2 == 0 else d_model + 1
        pe = torch.zeros(max_len, d_even)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_even, 2).float() * (-math.log(10000.0) / d_even))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer('pe', pe.unsqueeze(0)[:, :, :d_model])

    def forward(self, x):
        return x + self.pe[:, :x.size(1), :]


class PrototypeDistributionModule(nn.Module):
    def __init__(self, input_dim, num_prototypes=24, num_subspaces=3):
        super().__init__()
        self.num_prototypes = num_prototypes
        self.num_subspaces = num_subspaces
        self.subspace_dim = input_dim // num_subspaces
        self.prototypes = nn.Parameter(
            torch.randn(num_subspaces, num_prototypes, self.subspace_dim) * 0.1
        )

    def forward(self, x):
        B, D = x.shape
        x_split = x.view(B, self.num_subspaces, self.subspace_dim)
        sims = []
        for s in range(self.num_subspaces):
            x_s = x_split[:, s, :]
            proto_s = self.prototypes[s]
            sim = F.cosine_similarity(x_s.unsqueeze(1), proto_s.unsqueeze(0), dim=2)
            sims.append(sim)
        return torch.stack(sims, dim=-1).view(B, -1)


class ActorCritic(nn.Module):
    def __init__(self):
        super().__init__()
        self.pos_enc = PositionalEncoding(OBS_DIM)
        self.tcn = DepthwiseTCN(OBS_DIM, HIDDEN_DIM, TCN_BLOCKS, TCN_KERNEL_SIZE, DROPOUT)
        self.lstm = nn.LSTM(HIDDEN_DIM, HIDDEN_DIM, batch_first=True, bidirectional=False)
        self.pdm = PrototypeDistributionModule(HIDDEN_DIM, num_prototypes=24, num_subspaces=3)
        pdm_out = 24 * 3

        self.common = nn.Sequential(
            nn.Linear(HIDDEN_DIM + pdm_out, HIDDEN_DIM),
            nn.ReLU(),
            nn.Dropout(DROPOUT),
        )

        self.policy_mean = nn.Sequential(
            nn.Linear(HIDDEN_DIM, HIDDEN_DIM // 2),
            nn.ReLU(),
            nn.Linear(HIDDEN_DIM // 2, ACTION_DIM),
        )
        self.policy_logstd = nn.Parameter(torch.zeros(ACTION_DIM) - 1.0)

        self.value = nn.Sequential(
            nn.Linear(HIDDEN_DIM, HIDDEN_DIM // 2),
            nn.ReLU(),
            nn.Linear(HIDDEN_DIM // 2, 1),
        )

    def forward(self, obs_seq):
        x = self.pos_enc(obs_seq)
        x = self.tcn(x)
        x, _ = self.lstm(x)
        x = x[:, -1, :]
        pdm_out = self.pdm(x)
        combined = torch.cat([x, pdm_out], dim=-1)
        features = self.common(combined)
        mean = self.policy_mean(features)
        value = self.value(features)
        return mean, self.policy_logstd, value.squeeze(-1)

    def get_action(self, obs_seq, deterministic=False):
        mean, logstd, value = self.forward(obs_seq)
        std = logstd.exp()
        if deterministic:
            action = torch.tanh(mean)
            log_prob = None
        else:
            dist = torch.distributions.Normal(mean, std)
            raw_action = dist.rsample()
            action = torch.tanh(raw_action)
            log_prob = dist.log_prob(raw_action).sum(dim=-1)
            log_prob -= torch.log(1 - action.pow(2) + 1e-6).sum(dim=-1)
        action = (action + 1.0) / 2.0
        return action, log_prob, value

    def evaluate(self, obs_seq, actions):
        mean, logstd, value = self.forward(obs_seq)
        std = logstd.exp()
        dist = torch.distributions.Normal(mean, std)
        raw_action = torch.atanh(torch.clamp(actions * 2 - 1, -0.999, 0.999))
        log_prob = dist.log_prob(raw_action).sum(dim=-1)
        log_prob -= torch.log(1 - (actions * 2 - 1).pow(2) + 1e-6).sum(dim=-1)
        entropy = dist.entropy().sum(dim=-1)
        return log_prob, entropy, value.squeeze(-1)

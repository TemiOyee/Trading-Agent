import torch
import torch.nn as nn
import torch.nn.functional as F


class DQNetwork(nn.Module):
    """
    Dueling Deep Q-Network architecture.
    Separates state-value and advantage estimation for more stable training.
    """

    def __init__(self, state_size: int, action_size: int, hidden_dims: list = None):
        super(DQNetwork, self).__init__()

        hidden_dims = hidden_dims or [256, 256, 128]

        # Shared feature extractor
        layers = []
        in_dim = state_size
        for h in hidden_dims[:-1]:
            layers += [nn.Linear(in_dim, h), nn.LayerNorm(h), nn.ReLU()]
            in_dim = h
        self.feature_net = nn.Sequential(*layers)

        last_hidden = hidden_dims[-2] if len(hidden_dims) > 1 else state_size

        # Value stream: V(s)
        self.value_stream = nn.Sequential(
            nn.Linear(last_hidden, hidden_dims[-1]),
            nn.ReLU(),
            nn.Linear(hidden_dims[-1], 1),
        )

        # Advantage stream: A(s, a)
        self.advantage_stream = nn.Sequential(
            nn.Linear(last_hidden, hidden_dims[-1]),
            nn.ReLU(),
            nn.Linear(hidden_dims[-1], action_size),
        )

        self._init_weights()

    def _init_weights(self):
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.kaiming_uniform_(module.weight, nonlinearity="relu")
                nn.init.zeros_(module.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        features = self.feature_net(x)
        value = self.value_stream(features)
        advantage = self.advantage_stream(features)
        # Dueling aggregation: Q(s,a) = V(s) + A(s,a) - mean(A(s,·))
        q_values = value + advantage - advantage.mean(dim=1, keepdim=True)
        return q_values

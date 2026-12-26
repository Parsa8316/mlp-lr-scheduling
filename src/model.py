import torch.nn as nn


class StandardMLP(nn.Module):
    def __init__(
        self,
        input_dim: int = 784,
        hidden_dims: tuple = (512, 256, 128),
        num_classes: int = 10,
        dropout: float = 0.0,
    ):
        super().__init__()
        layers = [nn.Flatten()]
        in_features = input_dim

        for h in hidden_dims:
            layers.append(nn.Linear(in_features, h))
            layers.append(nn.ReLU(inplace=True))
            if dropout > 0.0:
                layers.append(nn.Dropout(p=dropout))
            in_features = h

        layers.append(nn.Linear(in_features, num_classes))
        self.net = nn.Sequential(*layers)
        self._init_weights()

    def _init_weights(self) -> None:
        linear_layers = [m for m in self.modules() if isinstance(m, nn.Linear)]
        for i, layer in enumerate(linear_layers):
            if i < len(linear_layers) - 1:
                nn.init.kaiming_normal_(layer.weight, nonlinearity="relu")
            else:
                nn.init.xavier_uniform_(layer.weight)
            nn.init.zeros_(layer.bias)

    def forward(self, x):
        return self.net(x)
import torch
import torch.nn as nn


class BiFPN(nn.Module):
    """
    Fusión ponderada de dos o más mapas de características.

    Este módulo recibe una lista de tensores con el mismo tamaño espacial
    y devuelve su concatenación ponderada.
    """

    def __init__(self, dimension=1, epsilon=1e-4):
        super().__init__()

        self.dimension = dimension
        self.epsilon = epsilon

        # Se inicializa durante la primera pasada porque el número de
        # entradas depende del nodo de fusión definido en el YAML.
        self.weights = None

    def forward(self, inputs):
        if not isinstance(inputs, (list, tuple)):
            raise TypeError(
                'BiFPN espera una lista o tupla de tensores.'
            )

        if len(inputs) < 2:
            raise ValueError(
                'BiFPN requiere al menos dos mapas de características.'
            )

        if self.weights is None:
            self.weights = nn.Parameter(
                torch.ones(
                    len(inputs),
                    device=inputs[0].device,
                    dtype=inputs[0].dtype
                )
            )

        weights = torch.relu(self.weights)
        weights = weights / (
            torch.sum(weights) + self.epsilon
        )

        weighted_features = [
            weight * feature
            for weight, feature in zip(weights, inputs)
        ]

        return torch.cat(
            weighted_features,
            dim=self.dimension
        )


class DAAF(nn.Module):
    """
    Dual-Axis Attention Fusion.

    Conserva la forma de entrada y aplica atención por canal
    y atención espacial.
    """

    def __init__(self, channels=None, reduction=16):
        super().__init__()

        self.channels = channels
        self.reduction = reduction

        self.channel_attention = None

        self.spatial_attention = nn.Sequential(
            nn.Conv2d(
                2,
                1,
                kernel_size=7,
                padding=3,
                bias=False
            ),
            nn.Sigmoid()
        )

    def _build_channel_attention(self, channels, device):
        hidden_channels = max(
            channels // self.reduction,
            1
        )

        self.channel_attention = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(
                channels,
                hidden_channels,
                kernel_size=1,
                bias=False
            ),
            nn.ReLU(inplace=True),
            nn.Conv2d(
                hidden_channels,
                channels,
                kernel_size=1,
                bias=False
            ),
            nn.Sigmoid()
        ).to(device)

    def forward(self, x):
        if self.channel_attention is None:
            self._build_channel_attention(
                channels=x.shape[1],
                device=x.device
            )

        channel_weights = self.channel_attention(x)
        x_channel = x * channel_weights

        avg_map = torch.mean(
            x_channel,
            dim=1,
            keepdim=True
        )

        max_map, _ = torch.max(
            x_channel,
            dim=1,
            keepdim=True
        )

        spatial_input = torch.cat(
            [avg_map, max_map],
            dim=1
        )

        spatial_weights = self.spatial_attention(
            spatial_input
        )

        return x_channel * spatial_weights
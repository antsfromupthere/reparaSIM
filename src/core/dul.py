import torch
from torch import nn
import torch.nn.functional as F

HIDDEN_LAYERS = 3


class MappingNetwork(nn.Module):
    def __init__(self, csi_dim, phase_control_dim, users, width):
        super().__init__()
        self.input_layer = nn.Linear(csi_dim, width)
        self.hidden_layers = nn.ModuleList(nn.Linear(width, width) for _ in range(HIDDEN_LAYERS - 1))
        self.norms = nn.ModuleList(nn.LayerNorm(width) for _ in range(HIDDEN_LAYERS - 1))
        self.phase_head = nn.Linear(width, phase_control_dim)
        self.power_head = nn.Linear(width, users)
        for layer in (self.input_layer, *self.hidden_layers, self.phase_head):
            nn.init.kaiming_uniform_(layer.weight, a=0.01)
            nn.init.zeros_(layer.bias)
        nn.init.zeros_(self.power_head.weight)
        nn.init.zeros_(self.power_head.bias)

    def forward(self, csi):
        value = F.leaky_relu(self.input_layer(csi), negative_slope=0.01)
        for layer, norm in zip(self.hidden_layers, self.norms):
            value = F.leaky_relu(norm(layer(value)), negative_slope=0.01)
        return torch.cat((self.phase_head(value), torch.softmax(self.power_head(value), dim=1)), dim=1)


def count_parameters(csi_dim, phase_control_dim, users, width):
    hidden = (HIDDEN_LAYERS - 1) * (width * width + width + 2 * width)
    return (csi_dim + 1) * width + hidden + (width + 1) * (phase_control_dim + users)


def width_for_budget(csi_dim, phase_control_dim, users, parameter_budget):
    width = 1
    while count_parameters(csi_dim, phase_control_dim, users, width + 1) <= parameter_budget:
        width += 1
    below = parameter_budget - count_parameters(csi_dim, phase_control_dim, users, width)
    above = count_parameters(csi_dim, phase_control_dim, users, width + 1) - parameter_budget
    return width if below <= above else width + 1

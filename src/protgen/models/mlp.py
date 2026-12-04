import torch
import torch.nn as nn


class MLP(nn.Module):
    def __init__(self, num_hidden_layers_down: int, num_hidden_layers_up: int, input_size: int, output_size: int , size_start: int):
        super(MLP, self).__init__()

        layers = [nn.Linear(input_size, size_start), nn.ReLU()]
        last_size = size_start

        for i in range(num_hidden_layers_down):
            layers.append(nn.Linear(last_size, last_size // 2))
            layers.append(nn.ReLU())
            last_size = last_size // 2

        print("low size", last_size)

        for i in range(num_hidden_layers_up):
            layers.append(nn.Linear(last_size, last_size * 2))
            layers.append(nn.ReLU())
            last_size = last_size * 2

        layers.append(nn.Linear(last_size, output_size))
        self.fully_connected = nn.Sequential(*layers)
    
    def forward(self, x):
        x = self.fully_connected(x)
        return x

"""
Network architectures, defined once so every notebook uses exactly the same design.

Used to build and train a model (model notebooks) and to rebuild a saved model with
training_utils.load_model() (e.g. for SHAP): the saved .pt file only holds the learned
weights and the settings, not the design of the network.

    FeedForward(n_inputs, n_hidden, n_layers)   the feedforward network of Oh et al. (2019)
"""

import torch.nn as nn


class FeedForward(nn.Module):
    """Feedforward network as in Oh et al. (2019): 5 hidden layers x 500 units with sigmoid
    activations, and 1 output (the logit for "depressed").

    Weights are initialised with Xavier (normal) instead of the paper's Gaussian N(0, 1):
    with N(0, 1) most sigmoid units start saturated, and the network learns far worse.

    Args:
        n_inputs:  number of input columns (145 for V1; 273 for V2, with missing indicators).
        n_hidden:  units per hidden layer.
        n_layers:  number of hidden layers.
    """

    def __init__(self, n_inputs: int, n_hidden: int = 500, n_layers: int = 5):
        super().__init__()
        layers = []
        size_in = n_inputs
        for _ in range(n_layers):
            layers += [nn.Linear(size_in, n_hidden), nn.Sigmoid()]
            size_in = n_hidden
        layers.append(nn.Linear(size_in, 1))      # output: 1 logit, no sigmoid (the loss applies it)
        self.net = nn.Sequential(*layers)

        # Initialisation: Xavier (normal) for the weights, 0 for the biases
        for layer in self.net:
            if isinstance(layer, nn.Linear):
                nn.init.xavier_normal_(layer.weight)
                nn.init.zeros_(layer.bias)

    def forward(self, x):
        return self.net(x).squeeze(-1)            # shape (n,) instead of (n, 1), to match y

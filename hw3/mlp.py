"""
Homework 3, Part B — MLPs in PyTorch.

CS 4771/5771, Python for Machine Learning, Fall 2026.

Chris Wilhelm - wilh4372@vandals.udidaho.edu

Implement every function/method that raises ``NotImplementedError``.
Do not change names or signatures — the autograder imports them directly.
Everything here must run on CPU in a few seconds.
"""

from __future__ import annotations

import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

# ----------------------------------------------------------------------------
# Fully implemented helpers — do NOT modify.
# ----------------------------------------------------------------------------

def make_two_moons(n_samples: int = 200, noise: float = 0.1, seed: int = 0):
    """Return a seeded synthetic two-moons dataset (X, y).

    X: float32 tensor of shape (n_samples, 2); y: int64 tensor of 0/1 labels.
    Generated with torch only (no sklearn), fully deterministic given seed.
    """
    g = torch.Generator().manual_seed(seed)
    n0 = n_samples // 2
    n1 = n_samples - n0
    t0 = torch.linspace(0, torch.pi, n0)
    t1 = torch.linspace(0, torch.pi, n1)
    x0 = torch.stack([torch.cos(t0), torch.sin(t0)], dim=1)
    x1 = torch.stack([1.0 - torch.cos(t1), 0.5 - torch.sin(t1)], dim=1)
    X = torch.cat([x0, x1], dim=0)
    X = X + noise * torch.randn(X.shape, generator=g)
    y = torch.cat([torch.zeros(n0, dtype=torch.long),
                   torch.ones(n1, dtype=torch.long)])
    perm = torch.randperm(n_samples, generator=g)
    return X[perm].float(), y[perm]


def make_loaders(n_samples: int = 200, batch_size: int = 32, seed: int = 0):
    """Return a deterministic (train_loader, test_loader) pair of two-moons data."""
    X, y = make_two_moons(n_samples=n_samples, seed=seed)
    n_train = int(0.8 * n_samples)
    train = TensorDataset(X[:n_train], y[:n_train])
    test = TensorDataset(X[n_train:], y[n_train:])
    train_loader = DataLoader(train, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test, batch_size=batch_size, shuffle=False)
    return train_loader, test_loader


# ----------------------------------------------------------------------------
# Task 4 — the model (10 points)
# ----------------------------------------------------------------------------

class MLP(nn.Module):
    """A fully-connected network with configurable layer sizes.

    ``layer_sizes`` lists every layer width, input and output included.
    ``MLP([2, 16, 8, 2])`` means: Linear(2->16), ReLU, Linear(16->8), ReLU,
    Linear(8->2). ReLU goes between Linear layers only — NO activation after
    the final layer (we output raw logits for CrossEntropyLoss).
    """

    def __init__(self, layer_sizes: list[int]):
        super().__init__()
        # Build the Linear/ReLU stack described in the class docstring.
        # Hint: nn.Sequential(*layers) keeps forward() to one line.
        layers = []

        for i in range(len(layer_sizes) - 1):                               #  do the layers in a loop
            layers.append(nn.Linear(layer_sizes[i], layer_sizes[i + 1]))    
            
            if i < len(layer_sizes) - 2:                                    # put a ReLU inbetween each linear layer
                layers.append(nn.ReLU())

        self.network = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Return logits of shape (batch, layer_sizes[-1])."""
        return self.network(x)


# ----------------------------------------------------------------------------
# Task 5 — one training epoch (10 points)
# ----------------------------------------------------------------------------

def train_one_epoch(model, loader, optimizer, loss_fn) -> float:
    """Train ``model`` for one pass over ``loader``; return the mean batch loss.

    For each batch (X, y):
    1. ``optimizer.zero_grad()``
    2. forward pass -> loss = loss_fn(model(X), y)
    3. ``loss.backward()``
    4. ``optimizer.step()``

    Put the model in train mode first. Return the plain-float mean of the
    per-batch losses (use ``loss.item()``).
    """
    model.train()
    running_loss = 0.0

    for X, y in loader:
        optimizer.zero_grad()   #  clear
        logits = model(X)   #  forward
        loss = loss_fn(logits, y)   #  calculate loss
        loss.backward()   #  calculate gradients
        optimizer.step()  #  update parameters
        running_loss += loss.item()  #  accumulate loss

    return running_loss / len(loader)  # return mean loss
    
# ----------------------------------------------------------------------------
# Task 6 — accuracy (5 points)
# ----------------------------------------------------------------------------

def accuracy(model, loader) -> float:
    """Return the fraction of correctly classified samples in ``loader``.

    Put the model in eval mode and compute under ``torch.no_grad()``.
    The predicted class is the argmax of the logits.
    """
    model.eval()
    correct = 0
    total = 0
    
    with torch.no_grad():
        for X, y in loader:
            logits = model(X)   #  generate predictions
            predictions = logits.argmax(dim=1)    #  identify predicted class
            correct += (predictions == y).sum().item()   #  count correct predictions
            total += y.size(0)   #   count total predictions

    return correct / total    # return "accuracy" score

# ----------------------------------------------------------------------------
# Task 7 — fit (10 points)
# ----------------------------------------------------------------------------

def fit(model, train_loader, epochs: int, lr: float) -> list[float]:
    """Train with Adam + CrossEntropyLoss; return per-epoch mean losses.

    Create ``torch.optim.Adam(model.parameters(), lr=lr)`` and
    ``nn.CrossEntropyLoss()``, then call :func:`train_one_epoch` once per
    epoch, collecting each returned mean loss.

    Returns:
        list[float] of length ``epochs`` (the loss history).
    """
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.CrossEntropyLoss()

    history = []   #  store avg loss for each epoch

    for epoch in range(epochs):
        epoch_loss = train_one_epoch(model, train_loader, optimizer, loss_fn)
        history.append(epoch_loss)

    return history

# ----------------------------------------------------------------------------
# Task 8 — parameter count (5 points)
# ----------------------------------------------------------------------------

def count_parameters(model) -> int:
    """Return the total number of trainable parameters (requires_grad=True)."""
    total = 0

    for p in model.parameters():
        if p.requires_grad:
            total += p.numel()    #  numel = number of elements, count the ones where requires_grad=True

    return total
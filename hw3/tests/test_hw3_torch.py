"""Autograder tests for Homework 3 Part B (mlp.py). Do not modify.

Skipped gracefully when torch is unavailable. CPU-only, seeded, and fast
(the training test finishes in well under 5 seconds).
"""

import importlib.util
import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

from torch import nn

# Load mlp.py under a unique module name so a repo-wide pytest run does
# not collide with other assignments' modules of the same file name.
_MLP_PATH = Path(__file__).resolve().parents[1] / "mlp.py"
_spec = importlib.util.spec_from_file_location("hw3_mlp", _MLP_PATH)
mlp = importlib.util.module_from_spec(_spec)
sys.modules["hw3_mlp"] = mlp
_spec.loader.exec_module(mlp)


@pytest.fixture(autouse=True)
def _seed_everything():
    torch.manual_seed(0)


@pytest.fixture()
def loaders():
    return mlp.make_loaders(n_samples=200, batch_size=32, seed=0)


class TestMLPModule:
    def test_is_nn_module(self):
        model = mlp.MLP([2, 8, 2])
        assert isinstance(model, nn.Module)

    def test_output_shape(self):
        model = mlp.MLP([2, 16, 8, 3])
        out = model(torch.randn(32, 2))
        assert out.shape == (32, 3)

    def test_linear_layer_count(self):
        model = mlp.MLP([2, 16, 8, 2])
        linears = [m for m in model.modules() if isinstance(m, nn.Linear)]
        assert len(linears) == 3

    def test_no_activation_after_last_layer(self):
        # Logits must be able to go negative; a trailing ReLU would clamp them.
        model = mlp.MLP([2, 8, 2])
        out = model(torch.randn(256, 2))
        assert (out < 0).any(), "output looks clamped — no ReLU after last layer"

    def test_count_parameters_exact(self):
        # [2, 8, 2]: (2*8 + 8) + (8*2 + 2) = 42
        assert mlp.count_parameters(mlp.MLP([2, 8, 2])) == 42
        # [2, 16, 8, 2]: 48 + 136 + 18 = 202
        assert mlp.count_parameters(mlp.MLP([2, 16, 8, 2])) == 202

    def test_count_parameters_respects_requires_grad(self):
        model = mlp.MLP([2, 8, 2])
        for p in model.parameters():
            p.requires_grad_(False)
        assert mlp.count_parameters(model) == 0


class TestTrainOneEpoch:
    def test_returns_float_mean_loss(self, loaders):
        train_loader, _ = loaders
        model = mlp.MLP([2, 8, 2])
        opt = torch.optim.SGD(model.parameters(), lr=0.1)
        loss = mlp.train_one_epoch(model, train_loader, opt, nn.CrossEntropyLoss())
        assert isinstance(loss, float)
        assert loss > 0

    def test_parameters_change(self, loaders):
        train_loader, _ = loaders
        model = mlp.MLP([2, 8, 2])
        before = [p.detach().clone() for p in model.parameters()]
        opt = torch.optim.SGD(model.parameters(), lr=0.1)
        mlp.train_one_epoch(model, train_loader, opt, nn.CrossEntropyLoss())
        after = list(model.parameters())
        assert any(not torch.allclose(b, a) for b, a in zip(before, after)), (
            "optimizer.step() never changed the weights")


class TestAccuracy:
    def test_range_and_type(self, loaders):
        _, test_loader = loaders
        model = mlp.MLP([2, 8, 2])
        acc = mlp.accuracy(model, test_loader)
        assert isinstance(acc, float)
        assert 0.0 <= acc <= 1.0

    def test_perfect_on_trivial_model(self):
        # A hand-set linear model that classifies by the sign of x0.
        X = torch.tensor([[-1.0, 0.0], [-2.0, 1.0], [1.0, 0.0], [2.0, -1.0]])
        y = torch.tensor([0, 0, 1, 1])
        loader = torch.utils.data.DataLoader(
            torch.utils.data.TensorDataset(X, y), batch_size=2)
        model = nn.Linear(2, 2)
        with torch.no_grad():
            model.weight.copy_(torch.tensor([[-1.0, 0.0], [1.0, 0.0]]))
            model.bias.zero_()
        assert mlp.accuracy(model, loader) == pytest.approx(1.0)


class TestFit:
    def test_loss_decreases_and_learns_moons(self, loaders):
        train_loader, test_loader = loaders
        model = mlp.MLP([2, 32, 16, 2])
        history = mlp.fit(model, train_loader, epochs=30, lr=0.01)
        assert isinstance(history, list)
        assert len(history) == 30
        assert all(isinstance(v, float) for v in history)
        assert history[-1] < history[0], "training loss must decrease"
        assert mlp.accuracy(model, train_loader) >= 0.85
        assert mlp.accuracy(model, test_loader) >= 0.80

    def test_history_deterministic_given_seed(self, loaders):
        train_loader, _ = loaders
        torch.manual_seed(123)
        m1 = mlp.MLP([2, 8, 2])
        h1 = mlp.fit(m1, train_loader, epochs=3, lr=0.01)
        torch.manual_seed(123)
        m2 = mlp.MLP([2, 8, 2])
        h2 = mlp.fit(m2, train_loader, epochs=3, lr=0.01)
        assert h1 == pytest.approx(h2)

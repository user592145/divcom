import pytest
import torch
import torch.nn as nn

from divcom.pruning.scheduler import AdaptivePruningSchedule
from divcom.pruning.scorer import DivergenceImportanceScorer


class TestAdaptivePruningSchedule:

    def test_initial_rate(self):
        schedule = AdaptivePruningSchedule(p0=0.05, T=10, alpha=1.5)
        rate = schedule.rate(1)
        expected = 0.05 * (1 + 1 / 10) ** 1.5
        assert abs(rate - expected) < 1e-6

    def test_monotonically_increasing(self):
        schedule = AdaptivePruningSchedule(p0=0.05, T=10, alpha=1.5)
        rates = [schedule.rate(t) for t in range(1, 11)]
        for i in range(1, len(rates)):
            assert rates[i] >= rates[i - 1]

    def test_never_exceeds_one(self):
        schedule = AdaptivePruningSchedule(p0=0.5, T=2, alpha=2.0)
        for t in range(1, 100):
            assert schedule.rate(t) <= 1.0

    def test_alpha_controls_curvature(self):
        low = AdaptivePruningSchedule(p0=0.05, T=10, alpha=0.5)
        high = AdaptivePruningSchedule(p0=0.05, T=10, alpha=2.0)
        assert high.rate(10) > low.rate(10)
        assert abs(high.rate(1) - low.rate(1)) < abs(high.rate(10) - low.rate(10))

    def test_invalid_p0_raises(self):
        with pytest.raises(AssertionError):
            AdaptivePruningSchedule(p0=0.0, T=10, alpha=1.5)
        with pytest.raises(AssertionError):
            AdaptivePruningSchedule(p0=1.0, T=10, alpha=1.5)


class TestDivergenceImportanceScorer:

    def test_scorer_returns_all_params(self):
        model = _make_simple_model()
        loader = _make_dummy_loader()
        scorer = DivergenceImportanceScorer(num_batches=1, device="cpu")
        scores = scorer.score(model, loader)
        param_names = {n for n, _ in model.named_parameters()}
        assert set(scores.keys()) == param_names

    def test_scores_nonnegative(self):
        model = _make_simple_model()
        loader = _make_dummy_loader()
        scorer = DivergenceImportanceScorer(num_batches=1, device="cpu")
        scores = scorer.score(model, loader)
        for name, s in scores.items():
            assert (s >= 0).all(), f"Negative scores found in {name}"


class _SimpleModelWithActivations(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(32, 64)
        self.fc2 = nn.Linear(64, 64)
        self.fc3 = nn.Linear(64, 10)

    def forward(self, x):
        return self.fc3(torch.relu(self.fc2(torch.relu(self.fc1(x)))))

    def forward_with_activations(self, x):
        acts = []
        h = x
        acts.append(h)
        h = torch.relu(self.fc1(h))
        acts.append(h)
        h = torch.relu(self.fc2(h))
        acts.append(h)
        h = self.fc3(h)
        acts.append(h)
        return h, acts


def _make_simple_model():
    return _SimpleModelWithActivations()


def _make_dummy_loader():
    from torch.utils.data import DataLoader, TensorDataset
    X = torch.randn(32, 32)
    y = torch.randint(0, 10, (32,))
    return DataLoader(TensorDataset(X, y), batch_size=8)

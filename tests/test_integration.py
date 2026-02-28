import pytest
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from divcom.divergence import FlowDivergence, DivergenceAligner
from divcom.pruning.scheduler import AdaptivePruningSchedule
from divcom.quantization.allocator import BitAllocator
from divcom.quantization.quantizer import UniformQuantizer
from divcom.evaluation.metrics import ModelEvaluator


class _TinyModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(32, 64), nn.ReLU(),
            nn.Linear(64, 64), nn.ReLU(),
            nn.Linear(64, 64), nn.ReLU(),
            nn.Linear(64, 10),
        )

    def forward(self, x):
        return self.layers(x)

    def forward_with_activations(self, x):
        acts = [x]
        h = x
        for i, layer in enumerate(self.layers):
            h = layer(h)
            if isinstance(layer, nn.ReLU) or i == len(self.layers) - 1:
                acts.append(h)
        return h, acts


def _make_loader(n=64, dim=32, num_classes=10):
    X = torch.randn(n, dim)
    y = torch.randint(0, num_classes, (n,))
    return DataLoader(TensorDataset(X, y), batch_size=16)


class TestEndToEnd:

    def test_divergence_to_quantization_flow(self):
        model = _TinyModel()
        loader = _make_loader()

        fd = FlowDivergence()
        inputs, _ = next(iter(loader))
        _, acts = model.forward_with_activations(inputs)
        divs = fd.compute_layer_divergence(acts)
        assert len(divs) > 0

        named_layers = []
        for name, module in model.named_modules():
            if isinstance(module, nn.Linear):
                named_layers.append(name)

        sensitivities = {}
        for i, name in enumerate(named_layers):
            div_key = min(divs.keys(), key=lambda k: abs(k - i))
            sensitivities[name] = abs(divs[div_key]) + 0.01

        allocator = BitAllocator(b_min=2, b_max=8)
        bit_config = allocator.allocate(sensitivities, target_bits=6)
        assert len(bit_config) == len(named_layers)

        quantizer = UniformQuantizer()
        quantizer.quantize(model, bit_config, sensitivities, mode="fake")

        out = model(torch.randn(4, 32))
        assert out.shape == (4, 10)
        assert not torch.isnan(out).any()

    def test_teacher_student_alignment(self):
        fd = FlowDivergence()
        aligner = DivergenceAligner(fd)

        teacher_divs = {1: 0.5, 2: 1.2, 3: 0.8, 4: 0.3, 5: 0.9}
        student_divs = {1: 0.6, 2: 1.0, 3: 0.7}

        t_profile = fd.cumulative_profile(teacher_divs)
        s_profile = fd.cumulative_profile(student_divs)

        alignment = aligner.compute_alignment(t_profile, s_profile)
        assert len(alignment) == len(s_profile)

        for s_idx, t_idx in alignment.items():
            assert 0 <= t_idx < len(t_profile)

    def test_evaluator_metrics(self):
        model = _TinyModel()
        loader = _make_loader()
        evaluator = ModelEvaluator(device="cpu")
        metrics = evaluator.evaluate(model, loader, input_shape=(1, 32))

        expected_keys = {
            "accuracy", "total_params", "nonzero_params",
            "sparsity", "memory_mb", "effective_bits", "latency_ms"
        }
        assert set(metrics.keys()) == expected_keys
        assert 0 <= metrics["accuracy"] <= 1
        assert metrics["sparsity"] >= 0
        assert metrics["memory_mb"] > 0

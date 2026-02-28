import pytest
import math
import torch
import torch.nn as nn

from divcom.quantization.allocator import BitAllocator
from divcom.quantization.quantizer import UniformQuantizer


class TestBitAllocator:

    def test_uniform_sensitivity_gives_target_bits(self):
        allocator = BitAllocator(b_min=2, b_max=8)
        sensitivities = {f"layer{i}": 1.0 for i in range(10)}
        bits = allocator.allocate(sensitivities, target_bits=6)
        for name, b in bits.items():
            assert b == 6

    def test_high_sensitivity_gets_more_bits(self):
        allocator = BitAllocator(b_min=2, b_max=8)
        sensitivities = {"sensitive": 1.0, "insensitive": 0.01}
        bits = allocator.allocate(sensitivities, target_bits=5)
        assert bits["sensitive"] >= bits["insensitive"]

    def test_bits_within_bounds(self):
        allocator = BitAllocator(b_min=3, b_max=7)
        sensitivities = {f"l{i}": 10 ** (i - 5) for i in range(10)}
        bits = allocator.allocate(sensitivities, target_bits=5)
        for b in bits.values():
            assert 3 <= b <= 7

    def test_empty_input(self):
        allocator = BitAllocator()
        assert allocator.allocate({}, target_bits=6) == {}

    def test_closed_form_formula(self):
        allocator = BitAllocator(b_min=1, b_max=16)
        sens = {"a": 1.0, "b": 4.0, "c": 16.0}
        bits = allocator.allocate(sens, target_bits=8)
        # geo_mean = (1 * 4 * 16)^(1/3) = 4
        # b_a = 8 + log2(1/4) = 8 - 2 = 6
        # b_b = 8 + log2(4/4) = 8
        # b_c = 8 + log2(16/4) = 8 + 2 = 10
        assert bits["a"] == 6
        assert bits["b"] == 8
        assert bits["c"] == 10


class TestUniformQuantizer:

    def test_fake_quantize_preserves_shape(self):
        model = nn.Sequential(nn.Linear(32, 64), nn.Linear(64, 10))
        quantizer = UniformQuantizer()
        bit_config = {"0": 8, "1": 4}
        quantizer.quantize(model, bit_config, mode="fake")
        assert model[0].weight.shape == (64, 32)
        assert model[1].weight.shape == (10, 64)

    def test_lower_bits_more_quantization_error(self):
        w = torch.randn(100, 100)

        q = UniformQuantizer()
        err_8bit = (w - q._fake_quantize(w.clone(), -3.0, 3.0, 6.0 / 255, 8)).abs().mean()
        err_2bit = (w - q._fake_quantize(w.clone(), -3.0, 3.0, 6.0 / 3, 2)).abs().mean()
        assert err_2bit > err_8bit

    def test_quantize_stores_config(self):
        model = nn.Sequential(nn.Linear(16, 16))
        q = UniformQuantizer()
        q.quantize(model, {"0": 6}, mode="fake")
        assert hasattr(model, "_quantization_config")
        assert "0" in model._quantization_config
        assert model._quantization_config["0"]["bits"] == 6

"""Unified DivCom compression pipeline."""

from __future__ import annotations

import copy
import logging
import os
import time
from pathlib import Path
from typing import Any, Dict, Optional

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from divcom.core.config import DivComConfig
from divcom.divergence import FlowDivergence
from divcom.pruning import IDAPPruner
from divcom.distillation import DADTrainer
from divcom.quantization import BitAllocator, LayerSensitivityProfiler, UniformQuantizer
from divcom.evaluation.metrics import ModelEvaluator

logger = logging.getLogger(__name__)


class DivComPipeline:
    """DivCom compression pipeline."""

    def __init__(self, device: str = "cuda") -> None:
        self.device = device if torch.cuda.is_available() else "cpu"
        self.flow_div = FlowDivergence()
        self.metrics_log: Dict[str, Any] = {}

    def run(
        self,
        teacher_model: nn.Module,
        student_model: Optional[nn.Module],
        train_loader: DataLoader,
        val_loader: DataLoader,
        config: DivComConfig,
    ) -> nn.Module:
        """Execute the full compression pipeline.

        Args:
            teacher_model: Original pretrained model.
            student_model: Student model for distillation (if None, uses pruned teacher).
            train_loader: Training data.
            val_loader: Validation data.
            config: Full pipeline configuration.

        Returns:
            Final compressed model.
        """
        output_dir = Path(config.get("output_dir", "./outputs"))
        output_dir.mkdir(parents=True, exist_ok=True)

        teacher_model = teacher_model.to(self.device)
        start_time = time.time()

        # Evaluate baseline
        logger.info("=" * 60)
        logger.info("DivCom Pipeline Starting")
        logger.info("=" * 60)
        evaluator = ModelEvaluator(device=self.device)
        baseline_metrics = evaluator.evaluate(teacher_model, val_loader)
        self.metrics_log["baseline"] = baseline_metrics
        logger.info(f"Baseline: {baseline_metrics}")

        # Compute initial divergence profile
        logger.info("\nComputing teacher divergence profile...")
        teacher_div = self._compute_divergence(teacher_model, val_loader)
        logger.info(f"Teacher divergence profile: {teacher_div}")

        current_model = copy.deepcopy(teacher_model)
        stages = config.get("stages", ["pruning", "distillation", "quantization"])

        # Stage 1: IDAP
        if "pruning" in stages and config.get("pruning", {}).get("enabled", True) is not False:
            logger.info("\n" + "=" * 60)
            logger.info("Stage 1: Iterative Divergence-Aware Pruning (IDAP)")
            logger.info("=" * 60)

            pruner = IDAPPruner(device=self.device)
            current_model = pruner.prune(
                current_model, train_loader, val_loader, config.pruning
            )

            pruned_metrics = evaluator.evaluate(current_model, val_loader)
            self.metrics_log["post_pruning"] = pruned_metrics
            logger.info(f"Post-pruning: {pruned_metrics}")

            if config.get("save_intermediate", False):
                torch.save(current_model.state_dict(), output_dir / "pruned_model.pt")

        # Stage 2: DAD
        if "distillation" in stages and config.get("distillation", {}).get("enabled", True) is not False:
            logger.info("\n" + "=" * 60)
            logger.info("Stage 2: Divergence-Aligned Knowledge Distillation (DAD)")
            logger.info("=" * 60)

            # Use student_model if provided, otherwise use pruned model as student
            if student_model is not None:
                student = student_model.to(self.device)
            else:
                student = current_model

            trainer = DADTrainer(device=self.device)
            current_model = trainer.train(
                teacher_model, student, train_loader, val_loader, config.distillation
            )

            distilled_metrics = evaluator.evaluate(current_model, val_loader)
            self.metrics_log["post_distillation"] = distilled_metrics
            logger.info(f"Post-distillation: {distilled_metrics}")

            if config.get("save_intermediate", False):
                torch.save(current_model.state_dict(), output_dir / "distilled_model.pt")

        # Stage 3: DAAQ
        if "quantization" in stages and config.get("quantization", {}).get("enabled", True) is not False:
            logger.info("\n" + "=" * 60)
            logger.info("Stage 3: Divergence-Aware Adaptive Quantization (DAAQ)")
            logger.info("=" * 60)

            profiler = LayerSensitivityProfiler(device=self.device)
            sensitivities = profiler.profile(current_model, val_loader)

            allocator = BitAllocator(
                b_min=config.quantization.get("b_min", 2),
                b_max=config.quantization.get("b_max", 8),
            )
            bit_config = allocator.allocate(
                sensitivities, config.quantization.target_bits
            )
            logger.info(f"Bit allocation: {bit_config}")

            quantizer = UniformQuantizer()
            current_model = quantizer.quantize(
                current_model, bit_config, sensitivities
            )

            quant_metrics = evaluator.evaluate(current_model, val_loader)
            self.metrics_log["post_quantization"] = quant_metrics
            logger.info(f"Post-quantization: {quant_metrics}")

        # Save final model
        torch.save(current_model.state_dict(), output_dir / "compressed_model.pt")

        elapsed = time.time() - start_time
        logger.info("\n" + "=" * 60)
        logger.info(f"DivCom Pipeline Complete ({elapsed:.1f}s)")
        logger.info(f"Metrics summary: {self.metrics_log}")
        logger.info("=" * 60)

        return current_model

    @torch.no_grad()
    def _compute_divergence(
        self, model: nn.Module, dataloader: DataLoader, max_batches: int = 5
    ) -> Dict[int, float]:
        model.eval()
        accumulated = {}
        count = 0
        for i, (inputs, _) in enumerate(dataloader):
            if i >= max_batches:
                break
            inputs = inputs.to(self.device)
            if hasattr(model, "forward_with_activations"):
                _, acts = model.forward_with_activations(inputs)
                if len(acts) >= 3:
                    divs = self.flow_div.compute_layer_divergence(acts)
                    for k, v in divs.items():
                        accumulated[k] = accumulated.get(k, 0.0) + v
                    count += 1
        for k in accumulated:
            accumulated[k] /= max(count, 1)
        return accumulated

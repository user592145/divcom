#!/usr/bin/env python3
"""Run the DivCom compression pipeline.

Usage:
    python scripts/run_pipeline.py --config configs/default.yaml
    python scripts/run_pipeline.py --config configs/default.yaml --pruning.p0 0.1
"""

import argparse
import logging
import sys

from divcom.core.config import load_config
from divcom.models.resnet import DivComResNet
from divcom.pipeline import DivComPipeline
from divcom.training.utils import set_seed
from divcom.utils.data import get_dataloader
from divcom.utils.logging import setup_logging


def main():
    parser = argparse.ArgumentParser(description="DivCom Compression Pipeline")
    parser.add_argument("--config", type=str, default="configs/default.yaml")
    args, remaining = parser.parse_known_args()

    # Load config with CLI overrides
    config = load_config(path=args.config, overrides=remaining)
    cfg = config

    # Setup
    setup_logging(log_dir=cfg.get("log_dir", "./logs"))
    logger = logging.getLogger("divcom")
    set_seed(cfg.get("seed", 42))

    logger.info(f"Config: {cfg.to_dict()}")

    # Data
    train_loader = get_dataloader(
        dataset=cfg.data.dataset, root=cfg.data.root,
        batch_size=cfg.data.batch_size, num_workers=cfg.data.num_workers, train=True
    )
    val_loader = get_dataloader(
        dataset=cfg.data.dataset, root=cfg.data.root,
        batch_size=cfg.data.batch_size, num_workers=cfg.data.num_workers, train=False
    )

    # Build model
    model_type = cfg.model.type.lower()
    if model_type == "resnet":
        teacher = DivComResNet(
            depth=cfg.model.depth,
            num_classes=cfg.model.num_classes,
            pretrained=cfg.model.get("pretrained", False),
        )
    else:
        raise ValueError(f"Unknown model type: {model_type}")

    logger.info(f"Teacher model: {model_type} with {sum(p.numel() for p in teacher.parameters()):,} params")

    # Run pipeline
    pipeline = DivComPipeline(device=cfg.get("device", "cuda"))
    compressed = pipeline.run(
        teacher_model=teacher,
        student_model=None,  # Use pruned teacher as student
        train_loader=train_loader,
        val_loader=val_loader,
        config=cfg.pipeline if hasattr(cfg, 'pipeline') else cfg,
    )

    logger.info("Done.")


if __name__ == "__main__":
    main()

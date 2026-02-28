# DivCom: Unified Divergence-Driven Compression Framework

DivCom measures the intensity of information transformation at each layer using flow divergence — a metric that captures acceleration, velocity, and directional coherence of the representation trajectory. This single signal drives all three compression stages:

- **IDAP** (Iterative Divergence-Aware Pruning): Remove weights that contribute least to information flow
- **DAD** (Divergence-Aligned Knowledge Distillation): Transfer knowledge by aligning internal transformation dynamics
- **DAAQ** (Divergence-Aware Adaptive Quantization): Allocate bit precision proportional to layer sensitivity

![divcom_1](images/divcom_1.png)

## Installation

```bash
pip install -e ".[dev]"
```

## Quick Start

```bash
# Run the full compression pipeline
python scripts/run_pipeline.py --config configs/default.yaml
```

## Architecture

```
divcom/
├── divergence/     # Flow divergence computation
├── pruning/        # IDAP: iterative divergence-aware pruning
├── distillation/   # DAD: divergence-aligned knowledge distillation
├── quantization/   # DAAQ: divergence-aware adaptive quantization
├── pipeline/       # Unified compression orchestrator
├── models/         # Model wrappers
├── training/       # Optimizer, scheduler, mixed precision
└── evaluation/     # Accuracy, FLOPs, sparsity, latency metrics
```

## Running Tests

```bash
pytest tests/ -v
```

## Configuration

All experiments are config-driven via YAML. See `configs/default.yaml` for the full specification.


## Results


## Citation

```bibtex
@article{divcom2026,
  title={DivCom: Unified Divergence-Driven Compression Framework},
  year={2026}
}
```

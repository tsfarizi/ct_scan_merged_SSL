"""Centralised configuration: paths, training hyperparameters, AMP flags."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Tuple

REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_ROOT = REPO_ROOT  # the 10 directories live at the repo root
DATA_INDEX_DIR = REPO_ROOT / "data_index"
CHECKPOINT_DIR = REPO_ROOT / "checkpoints"
CACHE_DIR = DATA_INDEX_DIR / "cache"

for _p in (DATA_INDEX_DIR, CHECKPOINT_DIR, CACHE_DIR):
    _p.mkdir(parents=True, exist_ok=True)


@dataclass
class Config:
    # ---- paths ----
    data_root: Path = DATA_ROOT
    data_index_dir: Path = DATA_INDEX_DIR
    cache_dir: Path = CACHE_DIR
    checkpoint_dir: Path = CHECKPOINT_DIR
    radimagenet_path: Path = CHECKPOINT_DIR / "radimagenet_resnet50.pt"
    dinov1_path: Path = CHECKPOINT_DIR / "dinov1_resnet50.pt"
    merged_backbone_path: Path = CHECKPOINT_DIR / "merged_backbone.pt"
    ssl_projection_path: Path = CHECKPOINT_DIR / "ssl_projection.pt"

    # ---- views (regex matches the directory prefix) ----
    view_aliases: dict = field(
        default_factory=lambda: {
            "axial": "Axial",
            "sagittal": "Sagital",  # spelling in the dataset folders
            "coronal": "Koronal",  # spelling in the dataset folders
        }
    )
    excluded_dirs: Tuple[str, ...] = ()

    # ---- image / preprocessing ----
    image_size: int = 224
    ct_window_center: float = 40.0
    ct_window_width: float = 80.0
    imagenet_mean: Tuple[float, float, float] = (0.485, 0.456, 0.406)
    imagenet_std: Tuple[float, float, float] = (0.229, 0.224, 0.225)
    num_channels: int = 3  # grayscale stacked to 3 channels for ImageNet nets

    # ---- dataset ----
    cache_size: int = 256
    use_disk_cache: bool = True

    # ---- GA ----
    ga_population: int = 8
    ga_generations: int = 20
    ga_sigma: float = 0.15
    ga_elitism: int = 1
    ga_calibration_tuples: int = 8
    ga_seed: int = 0

    # ---- SSL ----
    ssl_hidden_dim: int = 1024
    ssl_proj_dim: int = 256
    ssl_temperature: float = 0.1
    ssl_epochs: int = 50
    ssl_batch_size: int = 8
    ssl_lr: float = 3e-4
    ssl_weight_decay: float = 1e-4
    ssl_num_workers: int = 2

    # ---- eval ----
    eval_top_k: int = 4
    eval_grid: int = 7  # ResNet penultimate -> 7x7 spatial grid

    # ---- runtime ----
    seed: int = 0
    device: str = "cuda"  # pinned at runtime by runtime.force_cuda()
    amp_dtype: str = "float16"
    cudnn_benchmark: bool = True
    gpu_device_index: int = 0  # which CUDA device to pin

    @property
    def views(self) -> List[str]:
        return list(self.view_aliases.values())


CFG = Config()


@dataclass
class NotebookConfig:
    """Configuration for notebook execution, isolated from global namespace.
    
    This dataclass encapsulates all notebook-specific parameters that would
    otherwise pollute the global namespace. It provides a clean interface
    for configuring the pipeline execution.
    """
    
    # ---- Data Pipeline ----
    disk_cache_switch: bool = True
    """Enable disk caching for datasets"""
    
    image_size: int = 224
    """Image size for preprocessing (must be divisible by 32)"""
    
    cache_size: int = 256
    """LRU cache size for in-memory caching"""
    
    # ---- Phase 1: Expert Pretraining ----
    pretrain_epochs: int = 15
    """Number of epochs for expert pretraining"""
    
    pretrain_bs: int = 4
    """Batch size for pretraining"""
    
    pretrain_accum: int = 8
    """Gradient accumulation steps"""
    
    pretrain_lr: float = 3e-4
    """Learning rate for pretraining"""
    
    run_all_experts: bool = False
    """Force retrain all experts"""
    
    run_axial_only: bool = False
    """Retrain only axial expert"""
    
    run_sagittal_only: bool = False
    """Retrain only sagittal expert"""
    
    run_coronal_only: bool = False
    """Retrain only coronal expert"""
    
    # ---- Phase 2: Genetic Algorithm ----
    ga_generations: int = 12
    """Number of GA generations"""
    
    ga_population: int = 8
    """GA population size"""
    
    ga_sigma: float = 0.15
    """GA mutation sigma"""
    
    ga_cal_tuples: int = 24
    """Number of calibration tuples for GA"""
    
    # ---- Phase 4: SSL Fine-tuning ----
    ssl_finetune_epochs: int = 5
    """Number of epochs for SSL fine-tuning"""
    
    run_ssl_finetune: bool = False
    """Enable SSL fine-tuning"""
    
    # ---- Phase 4: Dashboard ----
    test_tuple_index: int = 10
    """Index of test tuple to visualize"""
    
    top_k: int = 4
    """Number of nearest neighbors to retrieve"""
    
    # ---- Phase 5: New Patient Evaluation ----
    selected_patient: str = "AX_HJ"
    """Patient ID to evaluate"""
    
    slice_index: int = 0
    """Slice index to visualize"""
    
    @property
    def effective_batch_size(self) -> int:
        """Calculate effective batch size from batch_size * accumulation"""
        return self.pretrain_bs * self.pretrain_accum
    
    def validate(self) -> None:
        """Validate configuration parameters"""
        assert self.image_size % 32 == 0, f"image_size must be divisible by 32, got {self.image_size}"
        assert self.pretrain_epochs > 0, "pretrain_epochs must be positive"
        assert self.pretrain_bs > 0, "pretrain_bs must be positive"
        assert self.pretrain_accum > 0, "pretrain_accum must be positive"
        assert self.ga_generations > 0, "ga_generations must be positive"
        assert self.ga_population > 0, "ga_population must be positive"
        assert 0 < self.ga_sigma <= 1, "ga_sigma must be in (0, 1]"
        assert self.ga_cal_tuples > 0, "ga_cal_tuples must be positive"
        assert self.test_tuple_index >= 0, "test_tuple_index must be non-negative"
        assert self.top_k > 0, "top_k must be positive"
        assert self.slice_index >= 0, "slice_index must be non-negative"
    
    def to_dict(self) -> dict:
        """Convert configuration to dictionary for logging"""
        return {
            "disk_cache_switch": self.disk_cache_switch,
            "image_size": self.image_size,
            "cache_size": self.cache_size,
            "pretrain_epochs": self.pretrain_epochs,
            "pretrain_bs": self.pretrain_bs,
            "pretrain_accum": self.pretrain_accum,
            "pretrain_lr": self.pretrain_lr,
            "effective_batch_size": self.effective_batch_size,
            "ga_generations": self.ga_generations,
            "ga_population": self.ga_population,
            "ga_sigma": self.ga_sigma,
            "ga_cal_tuples": self.ga_cal_tuples,
            "ssl_finetune_epochs": self.ssl_finetune_epochs,
            "run_ssl_finetune": self.run_ssl_finetune,
            "test_tuple_index": self.test_tuple_index,
            "top_k": self.top_k,
            "selected_patient": self.selected_patient,
            "slice_index": self.slice_index,
        }


# Default notebook configuration instance
NB_CFG = NotebookConfig()

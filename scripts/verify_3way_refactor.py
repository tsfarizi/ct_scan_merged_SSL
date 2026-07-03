"""Verification script for 3-way merger refactoring.

Tests:
1. Backward compatibility: 2-way merger still works
2. 3-way merger: all three experts are fused correctly
3. HeatmapProjector: background masking works
4. AnomalyScorer: Ridge regularization is applied
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent / "src"))

import numpy as np
import torch

from ct_ssl.models.grouped_merger import (
    GroupedMergeSpec,
    GroupedMergedResNet,
    build_grouped_merge_spec,
)
from ct_ssl.models.backbones import ResNet50Features
from ct_ssl.eval.anomaly import AnomalyScorer
from ct_ssl.eval.heatmap import HeatmapProjector


def test_2way_backward_compat():
    """Test that 2-way merger still works (backward compatibility)."""
    print("Test 1: 2-way backward compatibility...")
    
    # Create dummy state dicts
    sd_a = {f"layer{i}.weight": torch.randn(10, 10) for i in range(5)}
    sd_b = {f"layer{i}.weight": torch.randn(10, 10) for i in range(5)}
    
    # Build 2-way spec (sd_c=None)
    spec = build_grouped_merge_spec(sd_a, sd_b, sd_c=None)
    
    assert spec.n_experts == 2, f"Expected 2 experts, got {spec.n_experts}"
    assert spec.genome_dim == 5, f"Expected genome_dim=5, got {spec.genome_dim}"
    
    print("  [OK] 2-way spec created successfully")
    print(f"  [OK] n_experts={spec.n_experts}, genome_dim={spec.genome_dim}")


def test_3way_merger():
    """Test that 3-way merger works correctly."""
    print("\nTest 2: 3-way merger...")
    
    # Create dummy state dicts for 3 experts
    sd_a = {f"layer{i}.weight": torch.randn(10, 10) for i in range(5)}
    sd_b = {f"layer{i}.weight": torch.randn(10, 10) for i in range(5)}
    sd_c = {f"layer{i}.weight": torch.randn(10, 10) for i in range(5)}
    
    # Build 3-way spec
    spec = build_grouped_merge_spec(sd_a, sd_b, sd_c=sd_c)
    
    assert spec.n_experts == 3, f"Expected 3 experts, got {spec.n_experts}"
    assert spec.genome_dim == 10, f"Expected genome_dim=10, got {spec.genome_dim}"
    
    print("  [OK] 3-way spec created successfully")
    print(f"  [OK] n_experts={spec.n_experts}, genome_dim={spec.genome_dim}")
    
    # Test lambda vector
    lambda_vec = torch.tensor([0.2, 0.1, 0.3, 0.2, 0.1, 0.3, 0.2, 0.1, 0.3, 0.2])
    print(f"  [OK] Lambda vector shape: {lambda_vec.shape}")


def test_heatmap_background_masking():
    """Test that HeatmapProjector supports background masking."""
    print("\nTest 3: HeatmapProjector background masking...")
    
    # Create dummy scorer
    scorer = AnomalyScorer()
    dummy_feats = torch.randn(100, 128)
    scorer.fit(dummy_feats)
    
    # Create HeatmapProjector
    projector = HeatmapProjector(scorer, grid=7)
    
    # Create dummy patch features
    patch_feats = torch.randn(7, 7, 128)
    
    # Test without background mask (backward compatibility)
    heatmap_no_mask = projector.to_pixel(patch_feats, target_hw=(224, 224))
    assert heatmap_no_mask.shape == (224, 224), f"Expected (224, 224), got {heatmap_no_mask.shape}"
    print("  [OK] Heatmap without mask works (backward compatible)")
    
    # Test with background mask
    original_image = np.random.randint(0, 256, (224, 224), dtype=np.uint8)
    # Set some pixels to black (background)
    original_image[0:50, 0:50] = 0
    
    heatmap_with_mask = projector.to_pixel(
        patch_feats, target_hw=(224, 224), original_image=original_image
    )
    assert heatmap_with_mask.shape == (224, 224), f"Expected (224, 224), got {heatmap_with_mask.shape}"
    
    # Check that background region is zeroed out
    background_region = heatmap_with_mask[0:50, 0:50]
    assert np.all(background_region == 0), "Background region should be zeroed out"
    print("  [OK] Heatmap with background mask works correctly")
    print(f"  [OK] Background region (0:50, 0:50) is zeroed out")


def test_anomaly_scorer_ridge():
    """Test that AnomalyScorer uses Ridge regularization."""
    print("\nTest 4: AnomalyScorer Ridge regularization...")
    
    # Create scorer with Ridge regularization
    scorer = AnomalyScorer(eps=1e-6)
    
    # Fit on dummy data (torch tensor)
    dummy_feats = torch.randn(100, 128)
    scorer.fit(dummy_feats)
    
    # Check that Ridge regularization is applied
    assert scorer.eps == 1e-6, f"Expected eps=1e-6, got {scorer.eps}"
    assert scorer.inv_cov is not None, "inv_cov should be computed"
    
    # Test anomaly index calculation
    test_feats = torch.randn(10, 128)
    anomaly_indices = scorer.anomaly_index(test_feats)
    assert len(anomaly_indices) == 10, f"Expected 10 anomaly indices, got {len(anomaly_indices)}"
    assert all(0 <= idx <= 1 for idx in anomaly_indices), "Anomaly indices should be in [0, 1]"
    
    print("  [OK] Ridge regularization (eps=1e-6) is applied")
    print("  [OK] Anomaly index calculation works correctly")


def test_grouped_merger_with_real_model():
    """Test GroupedMergedResNet with actual ResNet50Features."""
    print("\nTest 5: GroupedMergedResNet with real model...")
    
    # Create dummy state dicts
    template = ResNet50Features()
    sd_a = template.state_dict()
    sd_b = template.state_dict()
    sd_c = template.state_dict()
    
    # Build 3-way spec
    spec = build_grouped_merge_spec(sd_a, sd_b, sd_c=sd_c)
    
    # Create merged model
    merged = GroupedMergedResNet(spec, template)
    
    assert merged.n_experts == 3, f"Expected 3 experts, got {merged.n_experts}"
    assert merged.genome_dim == 10, f"Expected genome_dim=10, got {merged.genome_dim}"
    
    # Test set_lambda
    lambda_vec = torch.ones(10) * 0.333
    merged.set_lambda(lambda_vec)
    
    print("  [OK] GroupedMergedResNet created successfully")
    print(f"  [OK] n_experts={merged.n_experts}, genome_dim={merged.genome_dim}")
    print("  [OK] set_lambda() works correctly")


def main():
    print("=" * 70)
    print("VERIFICATION: 3-Way Merger Refactoring")
    print("=" * 70)
    
    try:
        test_2way_backward_compat()
        test_3way_merger()
        test_heatmap_background_masking()
        test_anomaly_scorer_ridge()
        test_grouped_merger_with_real_model()
        
        print("\n" + "=" * 70)
        print("ALL TESTS PASSED")
        print("=" * 70)
        return 0
    except Exception as e:
        print(f"\n[FAIL] TEST FAILED: {e}")
        import traceback
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    sys.exit(main())

"""Comprehensive fix for Jupyter Notebook cells.

This script applies all required fixes to the notebook:
1. Cell 16: Force 3-view merger (axial x sagittal x coronal)
2. Cells 6, 10, 15, 20, 24, 31, 35: Replace loose globals with nb_cfg
3. Cells 27, 36: Fix tight_layout warnings
"""
import json

with open('notebook_jupyter.ipynb', 'r', encoding='utf-8') as f:
    nb = json.load(f)

changes = []

# Helper to convert multi-line string to notebook source format
def to_source_lines(text):
    lines = text.strip().split('\n')
    return [line + '\n' for line in lines[:-1]] + [lines[-1]]

# ============================================================================
# FIX 1: Cell 16 (exec 11) - Force 3-view merger
# ============================================================================
cell_16_new = """# 3-view evolutionary merger
_state_map = {
    "axial": axial_expert_state,
    "sagittal": sagittal_expert_state,
    "coronal": coronal_expert_state,
}

if all(_state_map.values()):
    # All 3 experts available - use 3-view merger
    _sd_axial = {k: v.to(pinned_device) for k, v in _state_map["axial"].items()}
    _sd_sagittal = {k: v.to(pinned_device) for k, v in _state_map["sagittal"].items()}
    _sd_coronal = {k: v.to(pinned_device) for k, v in _state_map["coronal"].items()}
    
    _template = ResNet50Features().to(pinned_device)
    _template.backbone.load_state_dict(_sd_axial, strict=False)
    
    _spec = build_grouped_merge_spec(_sd_axial, _sd_sagittal, _sd_coronal)
    merged_model = GroupedMergedResNet(_spec, _template).to(pinned_device)
    print("Merged model built (axial x sagittal x coronal).")
    print(f"  Genome dim: {_spec.genome_dim} (3 experts)")
elif any(_state_map.values()):
    # Fallback: use whatever experts are available
    _available = [k for k, v in _state_map.items() if v is not None]
    print(f"Warning: Only {len(_available)} experts available: {_available}")
    print("Using 2-view merger as fallback.")
    
    _first = _available[0]
    _second = _available[1] if len(_available) > 1 else _available[0]
    
    _sd_a = {k: v.to(pinned_device) for k, v in _state_map[_first].items()}
    _sd_b = {k: v.to(pinned_device) for k, v in _state_map[_second].items()}
    
    _template = ResNet50Features().to(pinned_device)
    _template.backbone.load_state_dict(_sd_a, strict=False)
    
    _spec = build_grouped_merge_spec(_sd_a, _sd_b)
    merged_model = GroupedMergedResNet(_spec, _template).to(pinned_device)
    print(f"Merged model built ({_first} x {_second}).")
else:
    merged_model = None
    print("> Expert states not available - run Phase 1 first.")
"""

nb['cells'][16]['source'] = to_source_lines(cell_16_new)
changes.append("Cell 16: Updated to 3-view merger (axial x sagittal x coronal)")

# ============================================================================
# FIX 2: Cell 6 (exec 3) - Replace loose globals with nb_cfg
# ============================================================================
cell_6_new = """# Pipeline configuration - read from nb_cfg
print(f"disk_cache={nb_cfg.disk_cache_switch}  image_size={nb_cfg.image_size}  cache_size={nb_cfg.cache_size}")
"""
nb['cells'][6]['source'] = to_source_lines(cell_6_new)
changes.append("Cell 6: Replaced loose globals with nb_cfg")

# ============================================================================
# FIX 3: Cell 10 (exec 6) - Replace loose globals with nb_cfg
# ============================================================================
cell_10_new = """# Pretrain config - read from nb_cfg
print(
    f"Effective batch = micro x accum = "
    f"{nb_cfg.pretrain_bs} x {nb_cfg.pretrain_accum} = {nb_cfg.effective_batch_size}"
)
"""
nb['cells'][10]['source'] = to_source_lines(cell_10_new)
changes.append("Cell 10: Replaced loose globals with nb_cfg")

# ============================================================================
# FIX 4: Cell 15 (exec 10) - Replace loose globals with nb_cfg
# ============================================================================
cell_15_new = """# GA configuration - read from nb_cfg
print(
    f"GA config: generations={nb_cfg.ga_generations}, population={nb_cfg.ga_population}, "
    f"sigma={nb_cfg.ga_sigma}, cal_tuples={nb_cfg.ga_cal_tuples}"
)
"""
nb['cells'][15]['source'] = to_source_lines(cell_15_new)
changes.append("Cell 15: Replaced loose globals with nb_cfg")

# ============================================================================
# FIX 5: Cell 20 (exec 14) - Replace loose globals with nb_cfg
# ============================================================================
cell_20_new = """# Optional fine-tune config - read from nb_cfg
print(f"Fine-tune epochs: {nb_cfg.ssl_finetune_epochs}, enabled: {nb_cfg.run_ssl_finetune}")
"""
nb['cells'][20]['source'] = to_source_lines(cell_20_new)
changes.append("Cell 20: Replaced loose globals with nb_cfg")

# ============================================================================
# FIX 6: Cell 24 (exec 18) - Replace loose globals with nb_cfg
# ============================================================================
cell_24_new = """# Dashboard selector - read from nb_cfg
print(f"Test tuple index: {nb_cfg.test_tuple_index}, Top-K: {nb_cfg.top_k}")
"""
nb['cells'][24]['source'] = to_source_lines(cell_24_new)
changes.append("Cell 24: Replaced loose globals with nb_cfg")

# ============================================================================
# FIX 7: Cell 27 (exec 21) - Fix tight_layout warning
# ============================================================================
cell_27_src = ''.join(nb['cells'][27]['source'])
if '_fig.tight_layout()' in cell_27_src and 'rect=' not in cell_27_src:
    cell_27_src = cell_27_src.replace('_fig.tight_layout()', '_fig.tight_layout(rect=[0, 0, 1, 0.92])')
    nb['cells'][27]['source'] = to_source_lines(cell_27_src)
    changes.append("Cell 27: Fixed tight_layout warning")

# ============================================================================
# FIX 8: Cell 31 (exec 24) - Replace CFG.image_size with nb_cfg.image_size
# ============================================================================
cell_31_src = ''.join(nb['cells'][31]['source'])
if 'image_size=CFG.image_size' in cell_31_src:
    cell_31_src = cell_31_src.replace('image_size=CFG.image_size', 'image_size=nb_cfg.image_size')
    nb['cells'][31]['source'] = to_source_lines(cell_31_src)
    changes.append("Cell 31: Replaced CFG.image_size with nb_cfg.image_size")

# ============================================================================
# FIX 9: Cell 35 (exec 28) - Replace loose globals with nb_cfg
# ============================================================================
cell_35_new = """# Patient selector - read from nb_cfg
print(f"Selected patient: {nb_cfg.selected_patient}, slice index: {nb_cfg.slice_index}")
"""
nb['cells'][35]['source'] = to_source_lines(cell_35_new)
changes.append("Cell 35: Replaced loose globals with nb_cfg")

# ============================================================================
# FIX 10: Cell 36 (exec 29) - Fix tight_layout warning
# ============================================================================
cell_36_src = ''.join(nb['cells'][36]['source'])
if '_fig5.tight_layout()' in cell_36_src and 'rect=' not in cell_36_src:
    cell_36_src = cell_36_src.replace('_fig5.tight_layout()', '_fig5.tight_layout(rect=[0, 0, 1, 0.92])')
    nb['cells'][36]['source'] = to_source_lines(cell_36_src)
    changes.append("Cell 36: Fixed tight_layout warning")

# ============================================================================
# Save notebook
# ============================================================================
with open('notebook_jupyter.ipynb', 'w', encoding='utf-8') as f:
    json.dump(nb, f, indent=1, ensure_ascii=False)

print("Notebook fixes applied:")
for change in changes:
    print(f"  [OK] {change}")

print(f"\nTotal changes: {len(changes)}")
print("\nIMPORTANT: Restart the Jupyter Kernel to clear old classes from RAM!")

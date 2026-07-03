"""Fix Jupyter Notebook cells to enforce 3-view merger and fix layout warnings."""
import json

# Load notebook
with open('notebook_jupyter.ipynb', 'r', encoding='utf-8') as f:
    nb = json.load(f)

# Fix Cell 11: Force 3-view merger
cell_11_new_source = """# 3-view evolutionary merger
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

# Fix Cell 21: Layout warning fix
cell_21_fix = {
    'old': '_fig.tight_layout()',
    'new': '_fig.tight_layout(rect=[0, 0, 1, 0.92])'
}

# Fix Cell 29: Layout warning fix
cell_29_fix = {
    'old': '_fig5.tight_layout()',
    'new': '_fig5.tight_layout(rect=[0, 0, 1, 0.92])'
}

# Apply fixes
changes_made = []

for i, cell in enumerate(nb['cells']):
    if cell['cell_type'] != 'code':
        continue
    
    source = ''.join(cell['source'])
    
    # Fix Cell 11 (index 10)
    if i == 10 and 'axial_expert_state' in source and 'coronal_expert_state' in source:
        nb['cells'][i]['source'] = cell_11_new_source.split('\n')
        nb['cells'][i]['source'] = [line + '\n' for line in nb['cells'][i]['source'][:-1]] + [nb['cells'][i]['source'][-1]]
        changes_made.append(f"Cell 11: Updated to 3-view merger")
    
    # Fix Cell 21 layout
    if '_fig.tight_layout()' in source and 'rect=' not in source:
        new_source = source.replace('_fig.tight_layout()', '_fig.tight_layout(rect=[0, 0, 1, 0.92])')
        nb['cells'][i]['source'] = [line + '\n' for line in new_source.split('\n')[:-1]] + [new_source.split('\n')[-1]]
        changes_made.append(f"Cell {i}: Fixed tight_layout warning")
    
    # Fix Cell 29 layout
    if '_fig5.tight_layout()' in source and 'rect=' not in source:
        new_source = source.replace('_fig5.tight_layout()', '_fig5.tight_layout(rect=[0, 0, 1, 0.92])')
        nb['cells'][i]['source'] = [line + '\n' for line in new_source.split('\n')[:-1]] + [new_source.split('\n')[-1]]
        changes_made.append(f"Cell {i}: Fixed tight_layout warning")

# Save notebook
with open('notebook_jupyter.ipynb', 'w', encoding='utf-8') as f:
    json.dump(nb, f, indent=1, ensure_ascii=False)

print("Notebook fixes applied:")
for change in changes_made:
    print(f"  [OK] {change}")

if not changes_made:
    print("  No changes needed (already fixed)")

"""Dump notebook cell structure to understand what needs fixing."""
import json

with open('notebook_jupyter.ipynb', 'r', encoding='utf-8') as f:
    nb = json.load(f)

print(f"Total cells: {len(nb['cells'])}\n")

for i, cell in enumerate(nb['cells']):
    if cell['cell_type'] != 'code':
        continue
    src = ''.join(cell['source'])
    # Show first 120 chars of each code cell
    preview = src[:120].replace('\n', ' | ')
    exec_count = cell.get('execution_count', '?')
    exec_str = str(exec_count) if exec_count is not None else '?'
    print(f"Cell {i:2d} (exec {exec_str:>3s}): {preview}")

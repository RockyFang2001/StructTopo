import builtins
import json
import sys
import typing
from pathlib import Path

builtins.typing = typing
root = Path(__file__).resolve().parent
sys.path.insert(0, str(root / 'src'))

from mmcv import Config
from mmcv.parallel import scatter
from mmdet3d.datasets import build_dataset, build_dataloader

cfg = Config.fromfile(str(root / 'configs' / 'structtopo_24e.py'))
dataset = build_dataset(cfg.data.val)
loader = build_dataloader(
    dataset, samples_per_gpu=2, workers_per_gpu=0,
    dist=False, shuffle=False, num_gpus=1, seed=0)

counts = []
for batch in loader:
    batch = scatter(batch, [0])[0]
    counts.extend(int(graph.shape[0]) for graph in batch['map_graph'])
    if len(counts) >= 128:
        break

summary = {
    'samples_checked': len(counts),
    'min_sdmap_nodes': min(counts),
    'max_sdmap_nodes': max(counts),
    'distinct_counts': len(set(counts)),
}
assert summary['distinct_counts'] > 1, summary
print(json.dumps(summary, indent=2))

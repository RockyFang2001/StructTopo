import argparse
from pathlib import Path

from mmcv import Config, dump
from mmcv.parallel import scatter
from mmdet3d.datasets import build_dataset, build_dataloader
from mmdet3d.models import build_model
from openlanev2.centerline.evaluation.evaluate import evaluate
import torch

root = Path(__file__).resolve().parents[1]
parser = argparse.ArgumentParser()
parser.add_argument(
    '--config', default=str(root / 'configs' / 'structtopo_24e.py'))
parser.add_argument(
    '--checkpoint',
    default=str(root / 'checkpoints' / 'structtopo.pth'))
parser.add_argument(
    '--out', default=str(root / 'work_dirs' / 'structtopo_predictions.pkl'))
args = parser.parse_args()
checkpoint = Path(args.checkpoint)
if not checkpoint.is_file():
    parser.error(
        f'checkpoint not found: {checkpoint}. Download structtopo.pth '
        'from the repository Releases page or pass --checkpoint.')
cfg = Config.fromfile(args.config)
decoder_cfg = cfg.model.lane_head.transformer.decoder
if not decoder_cfg.get('use_directional_skeleton_attention', False):
    raise ValueError('The release evaluation requires DSA to be enabled')
dataset = build_dataset(cfg.data.test)
loader = build_dataloader(dataset, samples_per_gpu=1, workers_per_gpu=3,
                          dist=False, shuffle=False, num_gpus=1, seed=0)
model = build_model(cfg.model, test_cfg=cfg.get('test_cfg'))
model.load_state_dict(torch.load(str(checkpoint), map_location='cpu')['state_dict'], strict=True)
model.CLASSES = dataset.CLASSES
model.cuda().eval()
outputs = []
with torch.no_grad():
    for index, batch in enumerate(loader, 1):
        outputs.extend(model(return_loss=False, rescale=True, **scatter(batch, [0])[0]))
        if index % 100 == 0 or index == len(loader):
            print(f'inference {index}/{len(loader)}', flush=True)
ground_truth = dataset.format_openlanev2_gt()
prediction = dataset.format_results(outputs)
raw = evaluate(ground_truth, prediction, verbose=False)
score = raw['OpenLane-V2 Score']
metrics = {
    'DET_l': float(score['DET_l']),
    'DET_t': float(score['DET_t']),
    'TOP_ll': float(score['TOP_ll']),
    'TOP_lt': float(score['TOP_lt']),
    'OLS': float(score['score']),
    'F-score': float(raw['F-Score for 3D Lane']['score']),
}
print(metrics)
output_path = Path(args.out)
output_path.parent.mkdir(parents=True, exist_ok=True)
dump({'metrics': metrics, 'predictions': prediction}, str(output_path))

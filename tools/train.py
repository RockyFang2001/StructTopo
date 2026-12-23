import argparse
import os
import time
from pathlib import Path

import torch
import torch.distributed as dist
from mmcv import Config
from mmcv.runner import init_dist
from mmdet.apis import set_random_seed, train_detector
from mmdet3d.datasets import build_dataset
from mmdet3d.models import build_model


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('config')
    parser.add_argument('--work-dir')
    parser.add_argument('--local-rank', '--local_rank', type=int)
    args = parser.parse_args()
    cfg = Config.fromfile(args.config)
    decoder = cfg.model.lane_head.transformer.decoder
    if not decoder.get('use_directional_skeleton_attention', False):
        raise ValueError('StructTopo training requires DSA to be enabled')
    if args.local_rank is not None:
        os.environ.setdefault('LOCAL_RANK', str(args.local_rank))
    world_size = int(os.environ.get('WORLD_SIZE', 1))
    local_size = int(os.environ.get('LOCAL_WORLD_SIZE', world_size))
    if world_size != cfg.world_size or local_size != world_size:
        parser.error(f'Use torchrun --standalone --nproc_per_node={cfg.world_size} '
                     'on a single node.')
    if torch.cuda.device_count() < world_size:
        parser.error(f'Expected at least {world_size} visible CUDA devices.')

    init_dist('pytorch', **cfg.dist_params)
    try:
        cfg.gpu_ids = list(range(dist.get_world_size()))
        cfg.work_dir = args.work_dir or cfg.work_dir
        Path(cfg.work_dir).mkdir(parents=True, exist_ok=True)
        cfg.load_from = cfg.resume_from = None
        set_random_seed(cfg.seed)
        dataset = build_dataset(cfg.data.train)
        model = build_model(cfg.model, train_cfg=cfg.get('train_cfg'),
                            test_cfg=cfg.get('test_cfg'))
        model.init_weights()
        model.CLASSES = dataset.CLASSES
        batch = cfg.data.samples_per_gpu
        meta = dict(CLASSES=dataset.CLASSES, seed=cfg.seed,
                    DSA=decoder.use_directional_skeleton_attention,
                    device=torch.cuda.get_device_name(), world_size=world_size,
                    batch_per_device=batch, global_batch=batch * world_size,
                    accumulation_steps=cfg.accumulation_steps,
                    effective_batch=batch * world_size * cfg.accumulation_steps,
                    max_epochs=cfg.runner.max_epochs)
        train_detector(model, [dataset], cfg, distributed=True, validate=True,
                       timestamp=time.strftime('%Y%m%d_%H%M%S'), meta=meta)
    finally:
        dist.destroy_process_group()


if __name__ == '__main__':
    main()

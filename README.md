# StructTopo

StructTopo predicts lane geometry and directed lane connectivity from multi-camera images and structured SDMap input. SDMap polylines are encoded as node and pair-state features; lane queries use the map representation as an anchor, and Directional Skeleton Attention (DSA) supports directed topology decoding.

## OpenLane-V2 Results

With **Sim + Dis** scoring, the released checkpoint achieves **51.57 OLS** on all 4,806 validation frames of OpenLane-V2 Subset A. Scores are reported on a 0-100 scale.

| Method | OLS | DET_l | DET_t | TOP_ll | TOP_lt | F-score |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| StructTopo | **51.57** | 36.96 | 54.83 | 33.52 | 32.03 | 15.43 |

## Release Contents

- `src/projects/topologic/`: model, SDMap encoder, and dataset pipeline.
- `configs/structtopo_24e.py`: the only training configuration, with DSA enabled and a 24-epoch schedule.
- `tools/train.py`: single-node, four-GPU distributed training entry point.
- `tools/test.py`: evaluation entry point using the lane head's native `Sim + Dis` scores.
- `test_dynamic.py`: checks the per-sample SDMap node counts produced by the evaluation pipeline.
- `checkpoints/structtopo.pth`: [download the checkpoint](https://github.com/RockyFang2001/StructTopo/releases/download/v0.1.0/structtopo.pth) separately from GitHub Releases.

## Environment

Use the compatible TopoLogic stack: Python 3.8, PyTorch 1.13.1, MMCV 1.7.0, and the corresponding MMDetection3D/OpenLane-V2 dependencies. This repository does not vendor those dependencies or the dataset.

Set `OPENLANE_ROOT` to the OpenLane-V2 Subset A data directory. The expected files are:

```text
$OPENLANE_ROOT/data_dict_subset_A_train.pkl
$OPENLANE_ROOT/data_dict_subset_A_val.pkl
$OPENLANE_ROOT/sd_map_graph_all/
```

## Training

The reference recipe uses 4 NVIDIA GeForce RTX 4090 GPUs on one Linux host for 24 epochs. Each GPU processes one seven-camera sample per iteration. Gradients accumulate over 8 iterations, giving an effective batch of 32 samples per optimizer update. DSA is enabled. Only the ResNet-50 image backbone uses ImageNet initialization. Training does not load a StructTopo checkpoint.

```bash
export OPENLANE_ROOT=/path/to/OpenLane-V2/raw
export PYTHONPATH=src${PYTHONPATH:+:$PYTHONPATH}
CUDA_VISIBLE_DEVICES=0,1,2,3 torchrun --standalone --nproc_per_node=4 \
    tools/train.py configs/structtopo_24e.py --work-dir work_dirs/structtopo_24e
```

The launcher starts one NCCL process per GPU. With 22,477 training frames and a padded final batch, expect 5,620 iterations per epoch. Accumulation continues across epoch boundaries: 134,880 iterations correspond to 16,860 optimizer updates, including 500 warmup updates. The runner uses the actual dataloader length. Validation and checkpointing run every epoch; the three most recent checkpoints are kept. Validation uses the same `Sim + Dis` rule as the test entry point.

The **24-epoch** schedule is the reference training recipe (`meta.training_recipe`). The result above was measured with the separately trained evaluation weights, whose original checkpoint is identified in `meta.source`.

## Evaluation

Place [the release checkpoint](https://github.com/RockyFang2001/StructTopo/releases/download/v0.1.0/structtopo.pth) at `checkpoints/structtopo.pth`.

SHA-256: `e3cf7eaefc27b72d96b0328f7d2a0c3c25c2166f8096e625048d97ff1c626d32`

```bash
export OPENLANE_ROOT=/path/to/OpenLane-V2/raw
export PYTHONPATH=src${PYTHONPATH:+:$PYTHONPATH}
python test_dynamic.py
python tools/test.py
```

Evaluation uses one sample per batch. SDMap inputs retain their sample-specific number of polylines; the decoder pads only to the largest map in the current batch and carries a validity mask. There is no fixed 200-node SDMap limit.

DSA guides the decoder. The lane head computes the final connectivity score as $S_{\mathrm{final}} = \sigma(Z) + D_{\mathrm{geo}}$. The logits $Z$ include the geometry and map-edge residuals. The distance term $D_{\mathrm{geo}}$ measures proximity from the source lane's end to the target lane's start.

The test entry point prints the raw metrics on a 0-1 scale and saves them with the formatted predictions to `work_dirs/structtopo_predictions.pkl`.

## License

This artifact is provided for research use. Check the licenses of OpenLane-V2 and the OpenMMLab dependencies before redistribution.

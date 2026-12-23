import copy
import torch

from mmcv.runner import force_fp32, auto_fp16
from mmdet.models import DETECTORS
from mmdet.models.builder import build_head, build_neck
from mmdet3d.models.detectors.mvx_two_stage import MVXTwoStageDetector

from ...utils.builder import build_bev_constructor


@DETECTORS.register_module()
class TopoLogic(MVXTwoStageDetector):

    def __init__(self,
                 bev_constructor=None,
                 bbox_head=None,
                 lane_head=None,
                 video_test_mode=False,
                 map_encoder=None,
                 bev_constructor_feature_indices=None,
                 **kwargs):

        super(TopoLogic, self).__init__(**kwargs)

        self.bev_constructor_feature_indices = bev_constructor_feature_indices
        self.map_encoder = None
        if map_encoder is not None:
            self.map_encoder_type = map_encoder['type']
            self.map_encoder = build_neck(map_encoder)

        if bev_constructor is not None:
            self.bev_constructor = build_bev_constructor(bev_constructor)
        if bbox_head is not None:
            bbox_head.update(train_cfg=self.train_cfg.bbox)
            self.bbox_head = build_head(bbox_head)
        else:
            self.bbox_head = None

        if lane_head is not None:
            lane_head.update(train_cfg=self.train_cfg.lane)
            self.pts_bbox_head = build_head(lane_head)
        else:
            self.pts_bbox_head = None

        self.fp16_enabled = False

        # temporal
        self.video_test_mode = video_test_mode
        self.prev_frame_info = {
            'prev_bev': None,
            'scene_token': None,
            'prev_pos': 0,
            'prev_angle': 0,
        }

    def _select_bev_constructor_feats(self, img_feats):
        if self.bev_constructor_feature_indices is None:
            return img_feats
        if isinstance(self.bev_constructor_feature_indices, int):
            indices = [self.bev_constructor_feature_indices]
        else:
            indices = list(self.bev_constructor_feature_indices)
        return [img_feats[idx] for idx in indices]

    def extract_img_feat(self, img, img_metas, len_queue=None):
        """Extract features of images."""
        B = img.size(0)
        if img is not None:

            if img.dim() == 5 and img.size(0) == 1:
                img = img[0]
            elif img.dim() == 5 and img.size(0) > 1:
                B, N, C, H, W = img.size()
                img = img.reshape(B * N, C, H, W)
            img_feats = self.img_backbone(img)

            if isinstance(img_feats, dict):
                img_feats = list(img_feats.values())
        else:
            return None
        if self.with_img_neck:
            img_feats = self.img_neck(img_feats)

        img_feats_reshaped = []
        for img_feat in img_feats:
            BN, C, H, W = img_feat.size()
            if len_queue is not None:
                img_feats_reshaped.append(img_feat.view(int(B/len_queue), len_queue, int(BN / B), C, H, W))
            else:
                img_feats_reshaped.append(img_feat.view(B, int(BN / B), C, H, W))
        return img_feats_reshaped

    def extract_map_embedding(self, map_img, len_queue=None):
        # map should have 2 channels: lane type category, number of lanes
        # map_img: B x H x W x 2
        map_embed = self.map_embedding(map_img)
        # permute to be: B x 1 x 2 x H x W
        map_embed = [me.permute(0, 3, 1, 2).unsqueeze(1) for me in map_embed]
        return map_embed   

    @auto_fp16(apply_to=('img'))
    def extract_feat(self, img, img_metas=None, len_queue=None):
        img_feats = self.extract_img_feat(img, img_metas, len_queue=len_queue)
        return img_feats

    def extract_map_feat(self, map_graph, **kwargs):
        if self.map_encoder is None or map_graph is None:
            return None, None
        device = next(self.map_encoder.parameters()).device
        if isinstance(map_graph, (list, tuple)):
            map_graph = [item.to(device=device, non_blocking=True) for item in map_graph]
        elif torch.is_tensor(map_graph):
            map_graph = map_graph.to(device=device, non_blocking=True)
        onehot_category = kwargs.get('onehot_category')
        if isinstance(onehot_category, (list, tuple)):
            kwargs['onehot_category'] = [
                item.to(device=device, non_blocking=True) for item in onehot_category]
        elif torch.is_tensor(onehot_category):
            kwargs['onehot_category'] = onehot_category.to(
                device=device, non_blocking=True)
        return self.map_encoder(map_graph, **kwargs)

    def forward_dummy(self, img):
        dummy_metas = None
        return self.forward_test(img=img, img_metas=[[dummy_metas]])

    def _build_trt_img_metas(self,
                             img,
                             lidar2img,
                             can_bus=None,
                             lidar2global_rotation=None,
                             front_img=None):
        """Build a minimal img_metas structure for ONNX/TensorRT export."""
        batch_size, num_cams, _, img_h, img_w = img.shape
        device = img.device
        dtype = img.dtype

        if lidar2img is None:
            lidar2img = torch.eye(4, device=device, dtype=dtype).view(
                1, 1, 4, 4).repeat(batch_size, num_cams, 1, 1)
        if can_bus is None:
            can_bus = torch.zeros(batch_size, 18, device=device, dtype=dtype)
        else:
            can_bus = can_bus.to(device=device, dtype=dtype)
            if not getattr(self, "trust_zero_trt_can_bus", False):
                mask = can_bus.new_ones(18)
                mask[:3] = 0
                mask[-1] = 0
                can_bus = can_bus * mask
        if lidar2global_rotation is None:
            lidar2global_rotation = torch.eye(
                3, device=device, dtype=dtype).view(1, 3, 3).repeat(
                    batch_size, 1, 1)
        else:
            lidar2global_rotation = lidar2global_rotation.to(
                device=device, dtype=dtype)

        img_metas = []
        for batch_idx in range(batch_size):
            if img_h == 800 and img_w == 1024:
                img_shape = [(775, 775, 3)] + [(775, 1024, 3) for _ in range(num_cams - 1)]
                scale_factor = [0.5 for _ in range(num_cams)]
                crop_shape = [(0, 356)] + [(0, 0) for _ in range(num_cams - 1)]
            else:
                img_shape = [(img_h, img_w, 3) for _ in range(num_cams)]
                scale_factor = [1.0 for _ in range(num_cams)]
                crop_shape = [(0, 0) for _ in range(num_cams)]
            img_metas.append(
                dict(
                    scene_token='trt_export',
                    sample_idx=batch_idx,
                    can_bus=can_bus[batch_idx],
                    img_shape=img_shape,
                    scale_factor=scale_factor,
                    crop_shape=crop_shape,
                    lidar2img=lidar2img[batch_idx],
                    cam_intrinsic=[torch.eye(3, device=device, dtype=dtype)
                                   for _ in range(num_cams)],
                    prev_bev=False,
                    lidar2global_rotation=lidar2global_rotation[batch_idx],
                ))
            if front_img is not None:
                if front_img.dim() == 5:
                    front_h, front_w = front_img.shape[-2:]
                else:
                    front_h, front_w = front_img.shape[-2:]
                img_metas[-1]['front_img_shape'] = (front_h, front_w, 3)
                img_metas[-1]['front_scale_factor'] = 1.0
                img_metas[-1]['front_crop_shape'] = crop_shape[0]
        return img_metas

    def forward_trt(self,
                    img,
                    lidar2img,
                    map_graph,
                    onehot_category,
                    can_bus=None,
                    lidar2global_rotation=None,
                    front_img=None,
                    prev_bev=None,
                    **kwargs):
        """
        TRT-compatible forward for ONNX export.

        Args:
            img: [B, N, C, H, W] - input images
            lidar2img: [B, N, 4, 4] - camera projection matrices
            map_graph: [B, M, P, 2] or list([M, P, 2]) - polyline coordinates
            onehot_category: [B, M, C] or list([M, C]) - one-hot categories
            can_bus: [B, 18] - can bus state, optional
            lidar2global_rotation: [B, 3, 3] - ego rotation, optional
            front_img: [B, 1, C, H, W] or [B, C, H, W] high-res FV image, optional
            prev_bev: previous BEV features (optional)

        Returns:
            Tensor outputs that are directly serializable to ONNX.
        """
        img_metas = self._build_trt_img_metas(
            img=img,
            lidar2img=lidar2img,
            can_bus=can_bus,
            lidar2global_rotation=lidar2global_rotation,
            front_img=front_img)

        # Extract image features (ResNet + FPN)
        img_feats = self.extract_feat(img=img, img_metas=img_metas)

        # Extract map features (MapGraphTransformer)
        map_graph_feats, map_pair_reprs = self.extract_map_feat(
            map_graph=map_graph, onehot_category=onehot_category)

        # Get TE features from bbox_head.  For front1_main05 configs, TE was
        # trained on the dedicated high-resolution FV branch while BEV/Lane
        # still consumes the low-resolution all-view tensor.
        if front_img is not None:
            if front_img.dim() == 4:
                front_img = front_img.unsqueeze(1)
            front_img_feats = self.extract_feat(
                img=front_img.contiguous(), img_metas=img_metas)
            front_view_img_feats = [lvl[:, 0] for lvl in front_img_feats]
            batch_input_shape = tuple(front_img[0, 0].size()[-2:])
        else:
            front_view_img_feats = [lvl[:, 0] for lvl in img_feats]
            batch_input_shape = tuple(img[0, 0].size()[-2:])
        bbox_img_metas = []
        for img_meta in img_metas:
            img_shape = img_meta.get('front_img_shape', img_meta['img_shape'][0])
            scale_factor = img_meta.get('front_scale_factor', img_meta['scale_factor'][0])
            crop_shape = img_meta.get('front_crop_shape', img_meta['crop_shape'][0])
            bbox_img_metas.append(
                dict(
                    batch_input_shape=batch_input_shape,
                    img_shape=img_shape,
                    scale_factor=scale_factor,
                    crop_shape=crop_shape))
        bbox_outs = self.bbox_head(front_view_img_feats, bbox_img_metas)
        te_feats = bbox_outs['history_states']
        te_cls_scores = bbox_outs['all_cls_scores']

        # Build BEV features
        bev_img_feats = self._select_bev_constructor_feats(img_feats)
        bev_feats = self.bev_constructor(
            bev_img_feats,
            img_metas,
            prev_bev=prev_bev
        )

        # Final detection head
        outs = self.pts_bbox_head(
            img_feats,
            bev_feats,
            img_metas,
            te_feats,
            te_cls_scores,
            map_node=map_graph_feats,
            map_pair_reprs=map_pair_reprs,
            map_pos=map_graph
        )

        return (
            bev_feats,
            bbox_outs['all_cls_scores'],
            bbox_outs['all_bbox_preds'],
            outs['all_cls_scores'],
            outs['all_lanes_preds'],
            outs['all_lclc_preds'],
            outs['all_lcte_preds'],
        )

    def forward(self, return_loss=True, **kwargs):
        if return_loss:
            return self.forward_train(**kwargs)
        else:
            return self.forward_test(**kwargs)
    
    def obtain_history_bev(self, imgs_queue, img_metas_list):
        """Obtain history BEV features iteratively. To save GPU memory, gradients are not calculated.
        """
        self.eval()

        with torch.no_grad():
            prev_bev = None
            bs, len_queue, num_cams, C, H, W = imgs_queue.shape
            imgs_queue = imgs_queue.reshape(bs*len_queue, num_cams, C, H, W)
            img_feats_list = self.extract_feat(img=imgs_queue, len_queue=len_queue)
            for i in range(len_queue):
                img_metas = [each[i] for each in img_metas_list]
                img_feats = [each_scale[:, i] for each_scale in img_feats_list]
                bev_img_feats = self._select_bev_constructor_feats(img_feats)
                prev_bev = self.bev_constructor(bev_img_feats, img_metas, prev_bev)
            self.train()
            return prev_bev

    @auto_fp16(apply_to=('img'))
    def forward_train(self,
                      img=None,
                      front_img=None,
                      map_graph=None,
                      img_metas=None,
                      gt_labels=None,
                      gt_bboxes=None,
                      gt_lanes_3d=None,
                      gt_lane_labels_3d=None,
                      gt_lane_adj=None,
                      gt_lane_lcte_adj=None,
                      gt_bboxes_ignore=None,
                      
                      **kwargs
                      ):

        len_queue = img.size(1)
        prev_img = img[:, :-1, ...]
        img = img[:, -1, ...]
        if front_img is not None and front_img.dim() == 5:
            front_img = front_img[:, -1, ...]
        
        if self.video_test_mode:
            prev_img_metas = copy.deepcopy(img_metas)
            prev_bev = self.obtain_history_bev(prev_img, prev_img_metas)
        else:
            prev_bev = None

        img_metas = [each[len_queue-1] for each in img_metas]
        img_feats = self.extract_feat(img=img, img_metas=img_metas)
        front_view_img_feats = [lvl[:, 0] for lvl in img_feats]

        batch_input_shape = tuple(img[0, 0].size()[-2:])
        bbox_img_metas = []
        for img_meta in img_metas:
            img_shape = img_meta.get('front_img_shape', img_meta['img_shape'][0])
            scale_factor = img_meta.get('front_scale_factor', img_meta['scale_factor'][0])
            crop_shape = img_meta.get('front_crop_shape', img_meta['crop_shape'][0])
            bbox_img_metas.append(
                dict(
                    batch_input_shape=batch_input_shape,
                    img_shape=img_shape,
                    scale_factor=scale_factor,
                    crop_shape=crop_shape))
            img_meta['batch_input_shape'] = batch_input_shape

        te_losses = {}
        bbox_outs = self.bbox_head(front_view_img_feats, bbox_img_metas)
        bbox_losses, te_assign_result = self.bbox_head.loss(
            bbox_outs, gt_bboxes, gt_labels, bbox_img_metas, gt_bboxes_ignore)
        te_feats = bbox_outs['history_states']
        te_cls_scores = bbox_outs['all_cls_scores']

        for loss in bbox_losses:
            te_losses['bbox_head.' + loss] = bbox_losses[loss]
    
        num_gt_bboxes = sum([len(gt) for gt in gt_labels])
        if num_gt_bboxes == 0:
            for loss in te_losses:
                te_losses[loss] *= 0

        losses = dict()
        # get bev features of SD map raster
        map_graph_feats, map_pair_reprs = self.extract_map_feat(map_graph=map_graph, **kwargs)
        bev_img_feats = self._select_bev_constructor_feats(img_feats)
        bev_feats = self.bev_constructor(bev_img_feats, img_metas, prev_bev=prev_bev)
        outs = self.pts_bbox_head(
            img_feats,
            bev_feats,
            img_metas,
            te_feats,
            te_cls_scores,
            map_node=map_graph_feats,
            map_pair_reprs=map_pair_reprs,
            map_pos=map_graph)
        loss_inputs = [outs, gt_lanes_3d, gt_lane_labels_3d, gt_lane_adj, gt_lane_lcte_adj, te_assign_result]
        lane_losses = self.pts_bbox_head.loss(*loss_inputs, img_metas=img_metas)
        for loss in lane_losses:
            losses['lane_head.' + loss] = lane_losses[loss]

        losses.update(te_losses)

        return losses

    def forward_test(self, img_metas, img=None, map_graph=None, **kwargs):
        for var, name in [(img_metas, 'img_metas')]:
            if not isinstance(var, list):
                raise TypeError('{} must be a list, but got {}'.format(
                    name, type(var)))
        img = [img] if img is None else img
        
        if img_metas[0]['scene_token'] != self.prev_frame_info['scene_token']:
            # the first sample of each scene is truncated
            self.prev_frame_info['prev_bev'] = None
        # update idx
        self.prev_frame_info['scene_token'] = img_metas[0]['scene_token']

        # do not use temporal information
        if not self.video_test_mode:
            self.prev_frame_info['prev_bev'] = None

        # Get the delta of ego position and angle between two timestamps.
        tmp_pos = copy.deepcopy(img_metas[0]['can_bus'][:3])
        tmp_angle = copy.deepcopy(img_metas[0]['can_bus'][-1])
        if self.prev_frame_info['prev_bev'] is not None:
            img_metas[0]['can_bus'][:3] -= self.prev_frame_info['prev_pos']
            img_metas[0]['can_bus'][-1] -= self.prev_frame_info['prev_angle']
        else:
            img_metas[0]['can_bus'][-1] = 0
            img_metas[0]['can_bus'][:3] = 0

        new_prev_bev, results_list = self.simple_test(
            img_metas, img, map_graph, prev_bev=self.prev_frame_info['prev_bev'], **kwargs)
        # During inference, we save the BEV features and ego motion of each timestamp.
        self.prev_frame_info['prev_pos'] = tmp_pos
        self.prev_frame_info['prev_angle'] = tmp_angle
        self.prev_frame_info['prev_bev'] = new_prev_bev
        return results_list

    def simple_test_pts(self, x, img_metas, img=None, prev_bev=None, rescale=False,
                        map_graph_feats=None, map_pair_reprs=None, map_pos=None,
                        front_view_img_feats=None, front_img=None):
        """Test function"""
        batchsize = len(img_metas)

        if front_view_img_feats is None:
            front_view_img_feats = [lvl[:, 0] for lvl in x]
        if front_img is not None:
            batch_input_shape = tuple(front_img[0].size()[-2:])
        else:
            batch_input_shape = tuple(img[0, 0].size()[-2:])
        bbox_img_metas = []
        for img_meta in img_metas:
            img_shape = img_meta.get('front_img_shape', img_meta['img_shape'][0])
            scale_factor = img_meta.get('front_scale_factor', img_meta['scale_factor'][0])
            crop_shape = img_meta.get('front_crop_shape', img_meta['crop_shape'][0])
            bbox_img_metas.append(
                dict(
                    batch_input_shape=batch_input_shape,
                    img_shape=img_shape,
                    scale_factor=scale_factor,
                    crop_shape=crop_shape))
            img_meta['batch_input_shape'] = batch_input_shape
        bbox_outs = self.bbox_head(front_view_img_feats, bbox_img_metas)
        bbox_results = self.bbox_head.get_bboxes(bbox_outs, bbox_img_metas, rescale=rescale)
        te_feats = bbox_outs['history_states']
        te_cls_scores = bbox_outs['all_cls_scores']
        bev_x = self._select_bev_constructor_feats(x)
        bev_feats = self.bev_constructor(bev_x, img_metas, prev_bev=prev_bev )
        # bev_feats = self.bev_constructor(x, img_metas, prev_bev)
        # self.bev_constructor(img_feats, img_metas, map_graph_feats=map_graph_feats, prev_bev=prev_bev)
        # outs = self.pts_bbox_head(x, bev_feats, img_metas, te_feats, te_cls_scores, map_pair_reprs=map_pair_reprs)
        outs = self.pts_bbox_head(
            x,
            bev_feats,
            img_metas,
            te_feats,
            te_cls_scores,
            map_node=map_graph_feats,
            map_pair_reprs=map_pair_reprs,
            map_pos=map_pos)
        lane_results, lclc_results, lcte_results = self.pts_bbox_head.get_lanes(
            outs, img_metas, rescale=rescale)

        return bev_feats, bbox_results, lane_results, lclc_results, lcte_results

    def simple_test(self, img_metas, img=None,  map_graph=None, prev_bev=None, rescale=False, **kwargs):
        """Test function without augmentaiton."""
        front_img = kwargs.pop('front_img', None)
        img_feats = self.extract_feat(img=img, img_metas=img_metas)
        front_view_img_feats = None
        if front_img is not None:
            if isinstance(front_img, list):
                front_img = front_img[0]
            if front_img.dim() == 5:
                front_img = front_img[:, -1, ...]
            front_img_feats = self.extract_feat(
                img=front_img.contiguous(), img_metas=img_metas)
            front_view_img_feats = [lvl[:, 0] for lvl in front_img_feats]
        map_graph_feats, map_pair_reprs = self.extract_map_feat(map_graph=map_graph, **kwargs)
        results_list = [dict() for i in range(len(img_metas))]
        new_prev_bev, bbox_results, lane_results, lclc_results, lcte_results = self.simple_test_pts(
            img_feats, img_metas, img, prev_bev, rescale=rescale,
            map_graph_feats=map_graph_feats, map_pair_reprs=map_pair_reprs,
            map_pos=map_graph, front_view_img_feats=front_view_img_feats,
            front_img=front_img)
        for result_dict, bbox, lane, lclc, lcte in zip(results_list, bbox_results, lane_results, lclc_results, lcte_results):
            result_dict['bbox_results'] = bbox
            result_dict['lane_results'] = lane
            result_dict['lclc_results'] = lclc
            result_dict['lcte_results'] = lcte
            if len(lane) > 3 and isinstance(lane[3], dict):
                result_dict['map_token_debug'] = lane[3]
        return new_prev_bev, results_list

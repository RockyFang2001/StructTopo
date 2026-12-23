import numpy as np
from numpy import random
import mmcv
from mmdet.datasets.builder import PIPELINES
from mmcv.parallel import DataContainer as DC

from shapely.geometry import LineString
from geopandas import GeoSeries
import torch.nn.functional as F
@PIPELINES.register_module()
class PadMultiViewImage(object):
    """Pad the multi-view image.
    There are two padding modes: (1) pad to a fixed size and (2) pad to the
    minimum size that is divisible by some number.
    Added keys are "pad_shape", "pad_fixed_size", "pad_size_divisor",
    Args:
        size (tuple, optional): Fixed padding size.
        size_divisor (int, optional): The divisor of padded size.
        pad_val (float, optional): Padding value, 0 by default.
    """

    def __init__(self, size=None, size_divisor=None, pad_val=0):
        self.size = size
        self.size_divisor = size_divisor
        self.pad_val = pad_val
        # only one of size and size_divisor should be valid
        assert size is not None or size_divisor is not None
        assert size is None or size_divisor is None

    def _pad_img(self, results):
        """Pad images according to ``self.size``."""
        if self.size is not None:
            padded_img = [mmcv.impad(
                img, shape=self.size, pad_val=self.pad_val) for img in results['img']]
        elif self.size_divisor is not None:
            padded_img = [mmcv.impad_to_multiple(
                img, self.size_divisor, pad_val=self.pad_val) for img in results['img']]
        
        results['ori_shape'] = [img.shape for img in results['img']]
        results['img'] = padded_img
        results['img_shape'] = [img.shape for img in padded_img]
        results['pad_shape'] = [img.shape for img in padded_img]
        results['pad_fixed_size'] = self.size
        results['pad_size_divisor'] = self.size_divisor

    def __call__(self, results):
        """Call function to pad images, masks, semantic segmentation maps.
        Args:
            results (dict): Result dict from loading pipeline.
        Returns:
            dict: Updated result dict.
        """
        self._pad_img(results)
        return results

    def __repr__(self):
        repr_str = self.__class__.__name__
        repr_str += f'(size={self.size}, '
        repr_str += f'size_divisor={self.size_divisor}, '
        repr_str += f'pad_val={self.pad_val})'
        return repr_str


@PIPELINES.register_module()
class PadMultiViewImageSame2Max(object):

    def __init__(self, size_divisor=None, pad_val=0):
        self.size_divisor = size_divisor
        self.pad_val = pad_val

    def _pad_img(self, results):
        """Pad images according to ``self.size``."""
        max_h = max([img.shape[0] for img in results['img']])
        max_w = max([img.shape[1] for img in results['img']])
        padded_img = [mmcv.impad(img, shape=(max_h, max_w), pad_val=self.pad_val) for img in results['img']]
        if self.size_divisor is not None:
            padded_img = [mmcv.impad_to_multiple(
                img, self.size_divisor, pad_val=self.pad_val) for img in padded_img]
        
        results['img'] = padded_img
        results['pad_shape'] = [img.shape for img in padded_img]
        results['pad_fixed_size'] = None
        results['pad_size_divisor'] = self.size_divisor
        if 'front_img' in results:
            front_img = results['front_img']
            if self.size_divisor is not None:
                front_img = mmcv.impad_to_multiple(
                    front_img, self.size_divisor, pad_val=self.pad_val)
            results['front_img'] = front_img
            results['front_pad_shape'] = front_img.shape

    def __call__(self, results):
        """Call function to pad images, masks, semantic segmentation maps.
        Args:
            results (dict): Result dict from loading pipeline.
        Returns:
            dict: Updated result dict.
        """
        self._pad_img(results)
        return results

    def __repr__(self):
        repr_str = self.__class__.__name__
        repr_str += f'size_divisor={self.size_divisor}, '
        repr_str += f'pad_val={self.pad_val})'
        return repr_str


@PIPELINES.register_module()
class NormalizeMultiviewImage(object):
    """Normalize the image.
    Added key is "img_norm_cfg".
    Args:
        mean (sequence): Mean values of 3 channels.
        std (sequence): Std values of 3 channels.
        to_rgb (bool): Whether to convert the image from BGR to RGB,
            default is true.
    """

    def __init__(self, mean, std, to_rgb=True):
        self.mean = np.array(mean, dtype=np.float32)
        self.std = np.array(std, dtype=np.float32)
        self.to_rgb = to_rgb


    def __call__(self, results):
        """Call function to normalize images.
        Args:
            results (dict): Result dict from loading pipeline.
        Returns:
            dict: Normalized results, 'img_norm_cfg' key is added into
                result dict.
        """

        results['img'] = [mmcv.imnormalize(img, self.mean, self.std, self.to_rgb) for img in results['img']]
        if 'front_img' in results:
            results['front_img'] = mmcv.imnormalize(
                results['front_img'], self.mean, self.std, self.to_rgb)
        results['img_norm_cfg'] = dict(
            mean=self.mean, std=self.std, to_rgb=self.to_rgb)
        return results

    def __repr__(self):
        repr_str = self.__class__.__name__
        repr_str += f'(mean={self.mean}, std={self.std}, to_rgb={self.to_rgb})'
        return repr_str


@PIPELINES.register_module()
class PhotoMetricDistortionMultiViewImage:
    """Apply photometric distortion to image sequentially, every transformation
    is applied with a probability of 0.5. The position of random contrast is in
    second or second to last.
    1. random brightness
    2. random contrast (mode 0)
    3. convert color from BGR to HSV
    4. random saturation
    5. random hue
    6. convert color from HSV to BGR
    7. random contrast (mode 1)
    8. randomly swap channels
    Args:
        brightness_delta (int): delta of brightness.
        contrast_range (tuple): range of contrast.
        saturation_range (tuple): range of saturation.
        hue_delta (int): delta of hue.
    """

    def __init__(self,
                 brightness_delta=32,
                 contrast_range=(0.5, 1.5),
                 saturation_range=(0.5, 1.5),
                 hue_delta=18):
        self.brightness_delta = brightness_delta
        self.contrast_lower, self.contrast_upper = contrast_range
        self.saturation_lower, self.saturation_upper = saturation_range
        self.hue_delta = hue_delta

    def __call__(self, results):
        """Call function to perform photometric distortion on images.
        Args:
            results (dict): Result dict from loading pipeline.
        Returns:
            dict: Result dict with images distorted.
        """
        imgs = results['img']
        new_imgs = []
        for img in imgs:
            assert img.dtype == np.float32, \
                'PhotoMetricDistortion needs the input image of dtype np.float32,'\
                ' please set "to_float32=True" in "LoadImageFromFile" pipeline'
            # random brightness
            if random.randint(2):
                delta = random.uniform(-self.brightness_delta,
                                    self.brightness_delta)
                img += delta

            # mode == 0 --> do random contrast first
            # mode == 1 --> do random contrast last
            mode = random.randint(2)
            if mode == 1:
                if random.randint(2):
                    alpha = random.uniform(self.contrast_lower,
                                        self.contrast_upper)
                    img *= alpha

            # convert color from BGR to HSV
            img = mmcv.bgr2hsv(img)

            # random saturation
            if random.randint(2):
                img[..., 1] *= random.uniform(self.saturation_lower,
                                            self.saturation_upper)

            # random hue
            if random.randint(2):
                img[..., 0] += random.uniform(-self.hue_delta, self.hue_delta)
                img[..., 0][img[..., 0] > 360] -= 360
                img[..., 0][img[..., 0] < 0] += 360

            # convert color from HSV to BGR
            img = mmcv.hsv2bgr(img)

            # random contrast
            if mode == 0:
                if random.randint(2):
                    alpha = random.uniform(self.contrast_lower,
                                        self.contrast_upper)
                    img *= alpha

            # randomly swap channels
            if random.randint(2):
                img = img[..., random.permutation(3)]
            new_imgs.append(img)
        results['img'] = new_imgs
        return results

    def __repr__(self):
        repr_str = self.__class__.__name__
        repr_str += f'(\nbrightness_delta={self.brightness_delta},\n'
        repr_str += 'contrast_range='
        repr_str += f'{(self.contrast_lower, self.contrast_upper)},\n'
        repr_str += 'saturation_range='
        repr_str += f'{(self.saturation_lower, self.saturation_upper)},\n'
        repr_str += f'hue_delta={self.hue_delta})'
        return repr_str


@PIPELINES.register_module()
class CustomCollect3D(object):
    """Collect data from the loader relevant to the specific task.
    This is usually the last stage of the data loader pipeline. Typically keys
    is set to some subset of "img", "proposals", "gt_bboxes",
    "gt_bboxes_ignore", "gt_labels", and/or "gt_masks".
    The "img_meta" item is always populated.  The contents of the "img_meta"
    dictionary depends on "meta_keys". By default this includes:
        - 'img_shape': shape of the image input to the network as a tuple \
            (h, w, c).  Note that images may be zero padded on the \
            bottom/right if the batch tensor is larger than this shape.
        - 'scale_factor': a float indicating the preprocessing scale
        - 'flip': a boolean indicating if image flip transform was used
        - 'filename': path to the image file
        - 'ori_shape': original shape of the image as a tuple (h, w, c)
        - 'pad_shape': image shape after padding
        - 'lidar2img': transform from lidar to image
        - 'depth2img': transform from depth to image
        - 'cam2img': transform from camera to image
        - 'pcd_horizontal_flip': a boolean indicating if point cloud is \
            flipped horizontally
        - 'pcd_vertical_flip': a boolean indicating if point cloud is \
            flipped vertically
        - 'box_mode_3d': 3D box mode
        - 'box_type_3d': 3D box type
        - 'img_norm_cfg': a dict of normalization information:
            - mean: per channel mean subtraction
            - std: per channel std divisor
            - to_rgb: bool indicating if bgr was converted to rgb
        - 'pcd_trans': point cloud transformations
        - 'sample_idx': sample index
        - 'pcd_scale_factor': point cloud scale factor
        - 'pcd_rotation': rotation applied to point cloud
        - 'pts_filename': path to point cloud file.
    Args:
        keys (Sequence[str]): Keys of results to be collected in ``data``.
        meta_keys (Sequence[str], optional): Meta keys to be converted to
            ``mmcv.DataContainer`` and collected in ``data[img_metas]``.
            Default: ('filename', 'ori_shape', 'img_shape', 'lidar2img',
            'depth2img', 'cam2img', 'pad_shape', 'scale_factor', 'flip',
            'pcd_horizontal_flip', 'pcd_vertical_flip', 'box_mode_3d',
            'box_type_3d', 'img_norm_cfg', 'pcd_trans',
            'sample_idx', 'pcd_scale_factor', 'pcd_rotation', 'pts_filename')
    """

    def __init__(self,
                 keys,
                 meta_keys=('filename', 'ori_shape', 'img_shape', 'lidar2img',
                            'depth2img', 'cam2img', 'pad_shape', 'crop_shape',
                            'front_img_shape', 'front_pad_shape',
                            'front_scale_factor', 'front_crop_shape',
                            'cam_names', 'num_cams',
                            'scale_factor', 'flip', 'pcd_horizontal_flip',
                            'pcd_vertical_flip', 'box_mode_3d', 'box_type_3d',
                            'img_norm_cfg', 'pcd_trans', 'sample_idx', 'prev_idx', 'next_idx',
                            'pcd_scale_factor', 'pcd_rotation', 'pts_filename',
                            'transformation_3d_flow', 'scene_token',
                            'can_bus', 'lidar2global_rotation'
                            )):
        self.keys = keys
        self.meta_keys = meta_keys

    def __call__(self, results):
        """Call function to collect keys in results. The keys in ``meta_keys``
        will be converted to :obj:`mmcv.DataContainer`.
        Args:
            results (dict): Result dict contains the data to collect.
        Returns:
            dict: The result dict contains the following keys
                - keys in ``self.keys``
                - ``img_metas``
        """
       
        data = {}
        img_metas = {}
      
        for key in self.meta_keys:
            if key in results:
                img_metas[key] = results[key]

        data['img_metas'] = DC(img_metas, cpu_only=True)
        for key in self.keys:
            data[key] = results[key]
        return data

    def __repr__(self):
        """str: Return a string that describes the module."""
        return self.__class__.__name__ + \
            f'(keys={self.keys}, meta_keys={self.meta_keys})'


@PIPELINES.register_module()
class RandomScaleImageMultiViewImage(object):
    """Random scale the image
    Args:
        scales
    """

    def __init__(self, scales=[]):
        self.scales = scales
        assert len(self.scales) == 1

    def __resize_bboxes(self, results, scale_factor):
        """Resize bboxes according to the scale factor.
        Args:
            results (dict): Result dict from loading pipeline.
        Returns:
            dict: Updated result dict.
        """
        if 'gt_bboxes' in results.keys():
            results['gt_bboxes'] *= scale_factor
        return results

    def __call__(self, results):
        """Call function to pad images, masks, semantic segmentation maps.
        Args:
            results (dict): Result dict from loading pipeline.
        Returns:
            dict: Updated result dict.
        """
        rand_scale = np.random.choice(self.scales)

        y_size = [int(img.shape[0] * rand_scale) for img in results['img']]
        x_size = [int(img.shape[1] * rand_scale) for img in results['img']]
        scale_factor = np.eye(4)
        scale_factor[0, 0] *= rand_scale
        scale_factor[1, 1] *= rand_scale
        results['img'] = [mmcv.imresize(img, (x_size[idx], y_size[idx]), return_scale=False) for idx, img in
                          enumerate(results['img'])]
        lidar2img = [scale_factor @ l2i for l2i in results['lidar2img']]
        cam_intrinsic = [scale_factor @ c2i for c2i in results['cam_intrinsic']]
        results['lidar2img'] = lidar2img
        results['cam_intrinsic'] = cam_intrinsic
        results['img_shape'] = [img.shape for img in results['img']]
        results['ori_shape'] = [img.shape for img in results['img']]
        results['scale_factor'] = [rand_scale for _ in results['img']]

        self.__resize_bboxes(results, rand_scale)
        return results


    def __repr__(self):
        repr_str = self.__class__.__name__
        repr_str += f'(size={self.scales}, '
        return repr_str


@PIPELINES.register_module()
class SelectCameraViews(object):
    """Select a fixed subset of camera views and keep camera metadata aligned."""

    def __init__(self, selected_cams=None, selected_indices=None):
        if selected_cams is None and selected_indices is None:
            raise ValueError('selected_cams or selected_indices must be set')
        self.selected_cams = tuple(selected_cams) if selected_cams is not None else None
        self.selected_indices = (
            tuple(int(idx) for idx in selected_indices)
            if selected_indices is not None else None)

    def _resolve_indices(self, results):
        if self.selected_cams is not None and 'cam_names' in results:
            cam_to_idx = {name: idx for idx, name in enumerate(results['cam_names'])}
            missing = [name for name in self.selected_cams if name not in cam_to_idx]
            if missing:
                raise KeyError(f'SelectCameraViews missing cameras: {missing}')
            return [cam_to_idx[name] for name in self.selected_cams]
        return list(self.selected_indices)

    @staticmethod
    def _select_list_like(values, indices):
        if values is None:
            return values
        if len(values) <= max(indices):
            return values
        return [values[idx] for idx in indices]

    def __call__(self, results):
        indices = self._resolve_indices(results)
        list_keys = [
            'img_filename', 'filename', 'cam_names', 'lidar2img',
            'cam_intrinsic', 'lidar2cam', 'img', 'img_shape', 'ori_shape',
            'pad_shape', 'crop_shape', 'scale_factor'
        ]
        for key in list_keys:
            if key in results:
                results[key] = self._select_list_like(results[key], indices)
        results['num_cams'] = len(indices)
        return results

    def __repr__(self):
        repr_str = self.__class__.__name__
        repr_str += f'(selected_cams={self.selected_cams}, '
        repr_str += f'selected_indices={self.selected_indices})'
        return repr_str


@PIPELINES.register_module()
class ScaleFrontViewImageMultiViewImage(object):
    """Scale FV and non-FV views with different factors.

    TE only consumes FV; this keeps FV high resolution while non-FV views
    follow the original BEV scale.
    """

    def __init__(self, front_scale=1.0, other_scale=0.5, front_view_ids=(0,)):
        self.front_scale = float(front_scale)
        self.other_scale = float(other_scale)
        self.front_view_ids = set(front_view_ids)

    def __resize_bboxes(self, results, scale_factor):
        if 'gt_bboxes' in results.keys():
            results['gt_bboxes'] *= scale_factor
        return results

    def __call__(self, results):
        new_imgs = []
        new_lidar2img = []
        new_cam_intrinsic = []
        scale_factors = []

        for idx, img in enumerate(results['img']):
            cur_scale = self.front_scale if idx in self.front_view_ids else self.other_scale
            y_size = int(img.shape[0] * cur_scale)
            x_size = int(img.shape[1] * cur_scale)

            scale_factor = np.eye(4)
            scale_factor[0, 0] *= cur_scale
            scale_factor[1, 1] *= cur_scale

            new_imgs.append(mmcv.imresize(img, (x_size, y_size), return_scale=False))
            new_lidar2img.append(scale_factor @ results['lidar2img'][idx])
            new_cam_intrinsic.append(scale_factor @ results['cam_intrinsic'][idx])
            scale_factors.append(cur_scale)

        results['img'] = new_imgs
        results['lidar2img'] = new_lidar2img
        results['cam_intrinsic'] = new_cam_intrinsic
        results['img_shape'] = [img.shape for img in results['img']]
        results['ori_shape'] = [img.shape for img in results['img']]
        results['scale_factor'] = scale_factors

        # 2D TE labels are FV labels, so only FV scaling should affect bboxes.
        self.__resize_bboxes(results, self.front_scale)
        return results

    def __repr__(self):
        repr_str = self.__class__.__name__
        repr_str += f'(front_scale={self.front_scale}, '
        repr_str += f'other_scale={self.other_scale}, '
        repr_str += f'front_view_ids={sorted(self.front_view_ids)})'
        return repr_str


@PIPELINES.register_module()
class ScaleImageWithHighResFrontView(object):
    """Keep main multi-view image low-res and provide a high-res FV tensor.

    Main ``img`` is used by BEV/Lane. ``front_img`` is used by TE when
    ``split_img_grad_for_te=True``. This avoids padding all non-FV views to the
    high-res FV size.
    """

    def __init__(self, main_scale=0.5, front_scale=1.0, front_view_id=0):
        self.main_scale = float(main_scale)
        self.front_scale = float(front_scale)
        self.front_view_id = int(front_view_id)

    def __resize_bboxes(self, results, scale_factor):
        if 'gt_bboxes' in results.keys():
            results['gt_bboxes'] *= scale_factor
        return results

    def __call__(self, results):
        front_src = results['img'][self.front_view_id]
        front_y = int(front_src.shape[0] * self.front_scale)
        front_x = int(front_src.shape[1] * self.front_scale)
        front_scale_mat = np.eye(4)
        front_scale_mat[0, 0] *= self.front_scale
        front_scale_mat[1, 1] *= self.front_scale

        results['front_img'] = mmcv.imresize(
            front_src, (front_x, front_y), return_scale=False)
        results['front_img_shape'] = results['front_img'].shape
        results['front_scale_factor'] = self.front_scale
        results['front_crop_shape'] = results['crop_shape'][self.front_view_id].copy()

        main_y_size = [int(img.shape[0] * self.main_scale) for img in results['img']]
        main_x_size = [int(img.shape[1] * self.main_scale) for img in results['img']]
        main_scale_mat = np.eye(4)
        main_scale_mat[0, 0] *= self.main_scale
        main_scale_mat[1, 1] *= self.main_scale

        results['img'] = [
            mmcv.imresize(img, (main_x_size[idx], main_y_size[idx]), return_scale=False)
            for idx, img in enumerate(results['img'])
        ]
        results['lidar2img'] = [main_scale_mat @ l2i for l2i in results['lidar2img']]
        results['cam_intrinsic'] = [main_scale_mat @ c2i for c2i in results['cam_intrinsic']]
        results['img_shape'] = [img.shape for img in results['img']]
        results['ori_shape'] = [img.shape for img in results['img']]
        results['scale_factor'] = [self.main_scale for _ in results['img']]

        # TE boxes are supervised on the high-res FV branch.
        self.__resize_bboxes(results, self.front_scale)
        return results

    def __repr__(self):
        repr_str = self.__class__.__name__
        repr_str += f'(main_scale={self.main_scale}, '
        repr_str += f'front_scale={self.front_scale}, '
        repr_str += f'front_view_id={self.front_view_id})'
        return repr_str


@PIPELINES.register_module()
class CropFrontViewImageForAv2(object):

    def __init__(self, crop_h=(356, 1906)):
        self.crop_h = crop_h

    def _crop_img(self, results):
        results['ori_shape'] = [img.shape for img in results['img']]
        results['img'][0] = results['img'][0][self.crop_h[0]:self.crop_h[1]]
        results['img_shape'] = [img.shape for img in results['img']]
        results['crop_shape'][0] = np.array([0, self.crop_h[0]])

    def _crop_cam_intrinsic(self, results):
        results['cam_intrinsic'][0][1, 2] -= self.crop_h[0]
        results['lidar2img'][0] = results['cam_intrinsic'][0] @ results['lidar2cam'][0]

    def _crop_bbox(self, results):
        if 'gt_bboxes' in results.keys():
            results['gt_bboxes'][:, 1] -= self.crop_h[0]
            results['gt_bboxes'][:, 3] -= self.crop_h[0]

            mask = results['gt_bboxes'][:, 3] > 0
            results['gt_bboxes'] = results['gt_bboxes'][mask]
            results['gt_labels'] = results['gt_labels'][mask]
            if 'gt_lane_lcte_adj' in results.keys():
                results['gt_lane_lcte_adj'] = results['gt_lane_lcte_adj'][:, mask]

    def __call__(self, results):
        """Call function to pad images, masks, semantic segmentation maps.
        Args:
            results (dict): Result dict from loading pipeline.
        Returns:
            dict: Updated result dict.
        """
        self._crop_img(results)
        self._crop_cam_intrinsic(results)
        self._crop_bbox(results)
        return results

@PIPELINES.register_module()
class CustomParametrizeSDMapGraph:
    def __init__(self, method, method_para, x_range=None, min_points=2):
        self.method = method
        self.method_para = method_para
        self.x_range = x_range
        self.min_points = min_points
        self.max_len = 0
        # define some category mappings
        self.category2id = {
            'road': 0,        # from openlanev2
            'cross_walk': 1,  # from openlanev2
            'side_walk': 1,   # from openlanev2
            'pedestrian': 1,  # set to be sidewalk
            'truck_road': 2, 
            'highway': 3, 
            'residential': 4, 
            'service': 5, 
            'bus_way': 6, 
            'other': 7,
        }

    def _clip_polyline_by_x_range(self, polyline):
        if self.x_range is None:
            return polyline

        pts = np.asarray(polyline, dtype=np.float32)
        if pts.ndim != 2 or pts.shape[0] == 0:
            return None

        x_min, x_max = self.x_range
        eps = 1e-6

        def inside(point):
            return x_min - eps <= point[0] <= x_max + eps

        out = []
        if pts.shape[0] == 1:
            return pts if inside(pts[0]) else None

        for i in range(pts.shape[0] - 1):
            p0 = pts[i]
            p1 = pts[i + 1]
            dx = p1[0] - p0[0]
            candidates = []

            if inside(p0):
                candidates.append((0.0, p0))

            if abs(dx) > eps:
                for boundary in (x_min, x_max):
                    t = (boundary - p0[0]) / dx
                    if eps < t < 1.0 - eps:
                        point = p0 + t * (p1 - p0)
                        if inside(point):
                            candidates.append((float(t), point.astype(np.float32)))

            if inside(p1):
                candidates.append((1.0, p1))

            for _, point in sorted(candidates, key=lambda item: item[0]):
                if len(out) == 0 or not np.allclose(out[-1], point, atol=1e-4):
                    out.append(point.astype(np.float32))

        if len(out) < self.min_points:
            return None
        return np.stack(out, axis=0).astype(np.float32)

    def _filter_polylines_by_x_range(self, polylines):
        filtered = []
        for polyline in polylines:
            clipped = self._clip_polyline_by_x_range(polyline)
            if clipped is not None and LineString(clipped).length > 1e-3:
                filtered.append(clipped)
        return filtered

    def __call__(self, results):
        sd_map = results['sd_map']
        sd_map_graph, map_meta = getattr(self, self.method)(sd_map, **self.method_para)
        
        # sd_map_graph: num_polylines x max_num_points x 3
        results["map_graph"] = sd_map_graph
        for key, value in map_meta.items():
            results[key] = value
        # results["map_num_poly_pnts"] = max_num_vec_per_polyline
        return results
    
    def fit_bezier_Endpointfixed(self, points, n_control):
        n_points = len(points)
        A = np.zeros((n_points, n_control))
        t = np.arange(n_points) / (n_points - 1)
        for i in range(n_points):
            for j in range(n_control):
                A[i, j] = self.comb(n_control - 1, j) * np.power(1 - t[i], n_control - 1 - j) * np.power(t[i], j)
        A_BE = A[1:-1, 1:-1]
        _points = points[1:-1]
        _points = _points - A[1:-1, 0].reshape(-1, 1) @ points[0].reshape(1, -1) - A[1:-1, -1].reshape(-1, 1) @ points[-1].reshape(1, -1)

        conts = np.linalg.lstsq(A_BE, _points, rcond=None)

        control_points = np.zeros((n_control, points.shape[1]))
        control_points[0] = points[0]
        control_points[-1] = points[-1]
        control_points[1:-1] = conts[0]

        return control_points
    
    def bezier_Endpointfixed(self, sd_map, n_control=2):
        sd_map_graph = []
        for category, polylines in sd_map.items():
            for polyline in polylines:
                res = self.fit_bezier_Endpointfixed(polyline, n_control)
                coeffs = res.flatten()  # n_control * 2, 
                sd_map_graph.append(np.concatenate([coeffs, 
                                                    [self.category2id[category]]], 
                                                    axis=0))
        sd_map_graph = np.concatenate(sd_map_graph, axis=0)
        return sd_map_graph, None
    
    def points_all_with_type(self, sd_map):
        sd_map_graph = []
        num_pnt_per_segment = []
        for category, polylines in sd_map.items():
            # polyline: list npoints, 2
            # category: str
            if len(polylines) > 0:
                for segment in polylines:
                    num_pnt_per_segment.append(segment.shape[0])
                    # segment: npoints, 2
                    sd_map_graph.append(np.concatenate([segment.astype(np.float32), 
                                                        np.ones([segment.shape[0], 1], dtype=np.float32) * self.category2id[category]], 
                                                        axis=1))
        if len(num_pnt_per_segment) == 0:
            num_pnt_per_segment = np.empty([0], dtype=np.int64)
        else:
            num_pnt_per_segment = np.array(num_pnt_per_segment)  # num_polylines, 
        max_num_points = num_pnt_per_segment.max() if len(num_pnt_per_segment) > 0 else 0

        # list of segments: num_polylines, num_points x 3
        # pad at the end
        sd_map_graph = [np.pad(map_graph, ((0, max_num_points - map_graph.shape[0]), (0, 0)), 'constant') for map_graph in sd_map_graph]
        # list of segments: num_polylines, max_num_points x 3

        # then stack: num_polylines x max_num_points x 3
        sd_map_graph = np.stack(sd_map_graph, axis=0) if len(sd_map_graph) > 0 else np.zeros([0, max_num_points, 3], dtype=np.float32)
        map_meta = dict(map_num_poly_pnts=num_pnt_per_segment)
        return sd_map_graph, map_meta
    
    def points_onehot_type(self, sd_map):
        num_categories = max(self.category2id.values()) + 1

        sd_map_graph = []
        num_pnt_per_segment = []
        # TODO: polylines can potentially belong to 2 categories, need to re-map it back to the same polyline
        for category, polylines in sd_map.items():
            # polyline: list npoints, 2
            # category: str
            if len(polylines) > 0:
                for segment in polylines:
                    # segment: npoints, 2
                    num_pnt_per_segment.append(segment.shape[0])
                    
                    lane_category_onehot = np.zeros([num_categories], dtype=np.float32)
                    lane_category_onehot[self.category2id[category]] = 1.0
                    sd_map_graph.append(np.concatenate([segment.astype(np.float32),
                                                        lane_category_onehot.reshape(1, -1).repeat(segment.shape[0], axis=0)],
                                                        axis=1))
        if len(num_pnt_per_segment) == 0:
            num_pnt_per_segment = np.empty([0], dtype=np.int64)
        else:
            num_pnt_per_segment = np.array(num_pnt_per_segment)  # num_polylines, 
        max_num_points = num_pnt_per_segment.max() if len(num_pnt_per_segment) > 0 else 0

        # list of segments: num_polylines, num_points x (2 + num_categories)
        # pad at the end
        sd_map_graph = [np.pad(map_graph, ((0, max_num_points - map_graph.shape[0]), (0, 0)), 'constant') for map_graph in sd_map_graph]
        # list of segments: num_polylines, max_num_points x (2 + num_categories)

        # then stack: num_polylines x max_num_points x (2 + num_categories)
        sd_map_graph = np.stack(sd_map_graph, axis=0) if len(sd_map_graph) > 0 else np.zeros([0, max_num_points, num_categories + 2], dtype=np.float32)
        map_meta = dict(map_num_poly_pnts=num_pnt_per_segment)
        return sd_map_graph, map_meta
    
    @staticmethod
    def interpolate_line(line, n_points):
        # interpolates a shapely line to n_points
        distances = np.linspace(0, line.length, n_points)
        points = [line.interpolate(distance) for distance in distances]
        return np.stack([point.coords.xy for point in points]).squeeze(-1)

    
    def even_points_onehot_type(self, sd_map, n_points=11):
        num_categories = max(self.category2id.values()) + 1

        sd_map_graph = []
        onehot_category = []

        for category, polylines in sd_map.items():
            # polyline: list, npoints * 2
            # category: str
            polylines = self._filter_polylines_by_x_range(polylines)
            if len(polylines) > 0:
                lane_category_onehot = np.zeros([num_categories], dtype=np.float32)
                lane_category_onehot[self.category2id[category]] = 1.0
                # onehot_category: num_polylines * num_categories
                onehot_category.append(lane_category_onehot.reshape(1, -1).repeat(len(polylines), axis=0))

                # interpolate the lines
                lines = GeoSeries(map(LineString, polylines))

                np_lines = [CustomParametrizeSDMapGraph.interpolate_line(line, n_points=n_points).astype(np.float32) \
                             for line in list(lines)]
                sd_map_graph.extend(np_lines)

        # then stack: num_polylines x n_points x 2
        sd_map_graph = np.stack(sd_map_graph, axis=0) if len(sd_map_graph) > 0 \
            else np.zeros([0, n_points, 2], dtype=np.float32)
        onehot_category = np.concatenate(onehot_category, axis=0) if len(onehot_category) > 0 \
            else np.zeros([0, num_categories], dtype=np.float32)
        
        assert sd_map_graph.shape[0] == onehot_category.shape[0]
        map_meta = dict(onehot_category=onehot_category)
        return sd_map_graph, map_meta
    
    def even_points_by_type(self, sd_map, n_points=11, lane_types=[0, 1], include_category=True):
        # num_categories = max(self.category2id.values()) + 1
        num_categories = len(lane_types)
        lane_old_to_new = {old: new for new, old in enumerate(lane_types)}        

        sd_map_graph = []
        onehot_category = []

        for category, polylines in sd_map.items():
            # polyline: list, npoints * 2
            # category: str
            lanetype_num = self.category2id[category]

            if len(polylines) > 0 and (lanetype_num in lane_types):

                if include_category:
                    lane_category_onehot = np.zeros([num_categories], dtype=np.float32)
                    # lane_category_onehot[lanetype_num] = 1.0
                    lane_category_onehot[lane_old_to_new[lanetype_num]] = 1.0
                    # onehot_category: num_polylines * num_categories
                    onehot_category.append(lane_category_onehot.reshape(1, -1).repeat(len(polylines), axis=0))

                # interpolate the lines
                lines = GeoSeries(map(LineString, polylines))

                np_lines = [CustomParametrizeSDMapGraph.interpolate_line(line, n_points=n_points).astype(np.float32) \
                             for line in list(lines)]
                sd_map_graph.extend(np_lines)

        # then stack: num_polylines x n_points x 2
        sd_map_graph = np.stack(sd_map_graph, axis=0) if len(sd_map_graph) > 0 \
            else np.zeros([0, n_points, 2], dtype=np.float32)
        
        if include_category:
            onehot_category = np.concatenate(onehot_category, axis=0) if len(onehot_category) > 0 \
                else np.zeros([0, num_categories], dtype=np.float32)
        else:
            onehot_category = np.zeros([0, 0], dtype=np.float32)
        map_meta = dict(onehot_category=onehot_category)
        return sd_map_graph, map_meta

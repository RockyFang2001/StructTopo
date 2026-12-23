#---------------------------------------------------------------------------------------#
# Graph-based Topology Reasoning for Driving Scenes (https://arxiv.org/abs/2304.05277)  #
# Source code: https://github.com/OpenDriveLab/TopoNet                                  #
# Copyright (c) OpenDriveLab. All rights reserved.                                      #
#---------------------------------------------------------------------------------------#

import numpy as np
from mmcv.parallel import DataContainer as DC

from mmdet.datasets.builder import PIPELINES
from mmdet.datasets.pipelines import to_tensor
from mmdet3d.datasets.pipelines import DefaultFormatBundle3D


@PIPELINES.register_module()
class CustomFormatBundle3DLane(DefaultFormatBundle3D):
    """Custom formatting bundle for 3D Lane.
    """

    def __init__(self, class_names, **kwargs):
        super(CustomFormatBundle3DLane, self).__init__(class_names, **kwargs)

    def __call__(self, results):
        """Call function to transform and format common fields in results.

        Args:
            results (dict): Result dict contains the data to convert.

        Returns:
            dict: The result dict contains the data that is formatted with
                default bundle.
        """
        if 'map_graph' in results:
            results['map_graph'] = DC(to_tensor(results['map_graph']), cpu_only=True)
        if 'onehot_category' in results:
            results['onehot_category'] = DC(to_tensor(results['onehot_category']), cpu_only=True)
        if 'gt_lanes_3d' in results:
            results['gt_lanes_3d'] = DC(
                to_tensor(results['gt_lanes_3d']))
        if 'gt_lane_labels_3d' in results:
            results['gt_lane_labels_3d'] = DC(
                to_tensor(results['gt_lane_labels_3d']))
        if 'gt_lane_adj' in results:
            results['gt_lane_adj'] = DC(
                to_tensor(results['gt_lane_adj']))
        if 'gt_lane_lcte_adj' in results:
            results['gt_lane_lcte_adj'] = DC(
                to_tensor(results['gt_lane_lcte_adj']))
        if 'front_img' in results:
            front_img = results['front_img']
            if len(front_img.shape) < 3:
                front_img = np.expand_dims(front_img, -1)
            front_img = np.ascontiguousarray(front_img.transpose(2, 0, 1))
            results['front_img'] = DC(to_tensor(front_img), stack=True)

        results = super(CustomFormatBundle3DLane, self).__call__(results)
        return results

    def __repr__(self):
        """str: Return a string that describes the module."""
        repr_str = self.__class__.__name__
        repr_str += f'(class_names={self.class_names}, '
        repr_str += f'with_gt={self.with_gt}, with_label={self.with_label})'
        return repr_str

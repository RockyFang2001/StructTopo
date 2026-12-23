import copy
import warnings
import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import mmcv

from mmcv.cnn import Linear, build_activation_layer
from mmcv.cnn.bricks.drop import build_dropout
from mmcv.cnn.bricks.registry import (
    TRANSFORMER_LAYER,
    FEEDFORWARD_NETWORK,
    TRANSFORMER_LAYER_SEQUENCE,
)

from mmcv.cnn.bricks.transformer import BaseTransformerLayer, TransformerLayerSequence
from mmcv.runner.base_module import BaseModule, ModuleList, Sequential
from mmdet.models.utils.transformer import inverse_sigmoid


# ════════════════════════════════════════════════════════════════════════
# NEW — SDMap Top-K Token Padding
# ════════════════════════════════════════════════════════════════════════


from sd_final_edge import FinalMapEdge


class DirectionalSkeletonAttention(BaseModule):
    """Convert selected undirected map pairs into ordered soft relations."""

    def __init__(self, embed_dims=256, pos_dim=2, hidden_dims=256,
                 init_gate=-2.0, init_cfg=None):
        super().__init__(init_cfg)
        self.source_proj = nn.Linear(embed_dims, hidden_dims, bias=False)
        self.target_proj = nn.Linear(embed_dims, hidden_dims, bias=False)
        self.edge_proj = nn.Linear(embed_dims, hidden_dims, bias=False)
        self.geometry_proj = nn.Sequential(
            nn.Linear(9, hidden_dims),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dims, hidden_dims),
        )
        self.score = nn.Linear(hidden_dims, 1)
        self.gate = nn.Parameter(torch.tensor(float(init_gate)))

    def forward(self, node_feat, pair_feat, map_pos):
        bs, num_nodes, _ = node_feat.shape
        if not getattr(self, '_debug_printed', False):
            print('[DirectionalSkeletonAttention] ACTIVE', tuple(node_feat.shape),
                  tuple(pair_feat.shape) if pair_feat is not None else None,
                  tuple(map_pos.shape) if map_pos is not None else None,
                  flush=True)
            self._debug_printed = True
        source = self.source_proj(node_feat).unsqueeze(2)
        target = self.target_proj(node_feat).unsqueeze(1)
        edge = self.edge_proj(pair_feat)
        relation = source + target + edge

        if map_pos is not None and map_pos.dim() == 4 and map_pos.size(-1) >= 2:
            start = map_pos[:, :, 0, :2]
            end = map_pos[:, :, -1, :2]
            delta = end.unsqueeze(1) - start.unsqueeze(2)
            distance = torch.norm(delta, dim=-1, keepdim=True)
            tangent_src = end - start
            tangent_src = tangent_src / tangent_src.norm(dim=-1, keepdim=True).clamp_min(1e-4)
            tangent_tgt = tangent_src
            tangent_src = tangent_src.unsqueeze(1).expand(-1, num_nodes, -1, -1)
            tangent_tgt = tangent_tgt.unsqueeze(2).expand(-1, -1, num_nodes, -1)
            direction = delta / distance.clamp_min(1e-4)
            alignment_src = (tangent_src * direction).sum(-1, keepdim=True)
            alignment_tgt = (tangent_tgt * direction).sum(-1, keepdim=True)
            geometry = torch.cat([
                delta, distance, tangent_src, tangent_tgt,
                alignment_src, alignment_tgt,
            ], dim=-1)
            relation = relation + self.geometry_proj(geometry)

        logits = self.score(torch.tanh(relation)).squeeze(-1)
        return logits

class MapLaneTopKAlign(BaseModule):
    """Compute lane-map similarity and sparse lane-map alignment.

    This module is only used before the decoder loop to select top-K sdmap
    nodes and to initialize topology residual blocks.

    After selected sdmap nodes are padded to query, they are treated as normal
    lane-query tokens and are updated by the original TopoLogicSGNNDecoder
    structure.
    """

    def __init__(self, embed_dims=256, topk=4, temperature=1.0, init_cfg=None):
        super().__init__(init_cfg)
        self.topk = topk
        self.scale = embed_dims ** -0.5

        self.lane_proj = nn.Linear(embed_dims, embed_dims, bias=False)
        self.map_proj = nn.Linear(embed_dims, embed_dims, bias=False)

        self.log_temp = nn.Parameter(torch.tensor(math.log(temperature)))

    def forward(self, lane_query, map_node, map_valid_mask=None, return_sim=False):
        """Forward.

        Args:
            lane_query: [bs, N_lane, D]
            map_node: [bs, N_map, D]
            map_valid_mask: [bs, N_map], bool, True means valid.
            return_sim: Whether to return dense lane-map similarity.

        Returns:
            sparse_attn: [bs, N_lane, N_map]
            topk_indices: [bs, N_lane, K]
            topk_weights: [bs, N_lane, K]
            sim(optional): [bs, N_lane, N_map]
        """
        K = min(self.topk, map_node.shape[1])
        tau = self.log_temp.exp().clamp(min=1e-2)

        q = self.lane_proj(lane_query)
        k = self.map_proj(map_node)

        sim = torch.bmm(q, k.transpose(1, 2)) * self.scale / tau

        if map_valid_mask is not None:
            sim = sim.masked_fill(~map_valid_mask.unsqueeze(1), float("-inf"))

        _, topk_indices = torch.topk(sim, k=K, dim=-1)

        topk_mask = torch.zeros_like(sim, dtype=torch.bool)
        topk_mask = topk_mask.scatter(
            2, topk_indices, torch.ones_like(topk_indices, dtype=torch.bool))

        sparse_attn = torch.softmax(
            sim.masked_fill(~topk_mask, float("-inf")),
            dim=-1,
        )
        topk_weights = sparse_attn.gather(2, topk_indices)

        if return_sim:
            return sparse_attn, topk_indices, topk_weights, sim

        return sparse_attn, topk_indices, topk_weights


# ════════════════════════════════════════════════════════════════════════
# MODIFIED — TopoLogicSGNNDecoder
# ════════════════════════════════════════════════════════════════════════

@TRANSFORMER_LAYER_SEQUENCE.register_module()
class TopoLogicSGNNDecoder(TransformerLayerSequence):
    """TopoLogic SGNN Decoder with sdmap top-K tokens padded into query.

    Design principle:
        Selected sdmap top-K node tokens are padded to the original lane query.
        After padding, all tokens are semantically treated as lane queries.

    Therefore, all following tensors are enlarged from N_lane to N_total:

        N_total = N_lane + K_sdmap

        query / output:      [N_total, bs, D]
        reference_points:    [bs, N_total, ...]
        prev_lclc_adj:       [bs, N_total, N_total]
        prev_lcte_adj:       [bs, N_total, N_te]
        lclc_rel_out:        [bs, N_total, N_total, 1]
        lcte_rel_out:        [bs, N_total, N_te, 1]
        outputs_coord:       [bs, N_total, ...]

    No extra attention/update branch is introduced.
    The padded tokens are updated by the original SGNNDecoderLayer, FFN_SGNN
    and GCN layers.

    The native sdmap structure is only used as an adjacency residual/bias.
    """

    def __init__(
        self,
        pc_range,
        *args,
        return_intermediate=False,
        embed_dims=256,
        map_topk=30,
        use_hybrid_decoder=True,
        use_sdmap_adj_residual=True,
        use_directional_skeleton_attention=False,
        use_directional_skeleton_auxiliary=False,
        directional_attention_gate_init=-2.0,
        sdmap_adj_gate_init=-2.0,
        use_sdmap_offset=False,
        sdmap_offset_scale=5.0,
        sdmap_offset_blend_init=-4.0,
        sdmap_anchor_topk=3,
        detach_sdmap_anchor=True,
        use_dynamic_sdmap_offset_gate=False,
        dynamic_gate_init=-4.0,
        use_geometry_aware_edge_refiner=False,
        use_direct_sdmap_anchor=False,
        use_topk_token_anchor_bank=False,
        use_anchor_conditioned_sdmap_offset=False,
        use_pure_sdmap_coord=False,
        sdmap_coord_fusion='weighted',
        use_learnable_sdmap_gate_prior=False,
        sdmap_gate_prior_bias_init=0.0,
        use_sdmap_token_gate_prior=False,
        use_learnable_sdmap_token_gate_prior=False,
        sdmap_token_gate_prior_bias_init=0.0,
        sdmap_token_gate_value=0.7,
        train_legacy_sdmap_offset_branches=False,
        sdmap_pointwise_num_pts=7,
        sdmap_pointwise_coord_dim=3,
        sdmap_gate_log_interval=50,
        **kwargs,
    ):
        super(TopoLogicSGNNDecoder, self).__init__(*args, **kwargs)

        self.return_intermediate = return_intermediate
        self.pc_range = pc_range
        self.fp16_enabled = False

        self.w = nn.Parameter(torch.tensor([10], dtype=torch.float32))
        self.lamda_1 = nn.Parameter(torch.tensor([1], dtype=torch.float32))
        self.lamda_2 = nn.Parameter(torch.tensor([1], dtype=torch.float32))
        self.P = nn.Parameter(torch.tensor([2], dtype=torch.float32))

        self.embed_dims = embed_dims
        self.map_topk = map_topk
        self.use_hybrid_decoder = use_hybrid_decoder
        self.use_sdmap_adj_residual = use_sdmap_adj_residual
        self.use_directional_skeleton_attention = use_directional_skeleton_attention
        self.use_directional_skeleton_auxiliary = (
            use_directional_skeleton_auxiliary)
        self.last_directional_logits = None
        self.last_directional_support = None
        self.last_directional_pos = None
        self.use_sdmap_offset = use_sdmap_offset
        self.sdmap_offset_scale = sdmap_offset_scale
        self.sdmap_anchor_topk = sdmap_anchor_topk
        self.detach_sdmap_anchor = detach_sdmap_anchor
        self.use_dynamic_sdmap_offset_gate = use_dynamic_sdmap_offset_gate
        self.dynamic_gate_init = dynamic_gate_init
        self.use_geometry_aware_edge_refiner = use_geometry_aware_edge_refiner
        self.use_direct_sdmap_anchor = use_direct_sdmap_anchor
        self.use_topk_token_anchor_bank = use_topk_token_anchor_bank
        self.use_anchor_conditioned_sdmap_offset = use_anchor_conditioned_sdmap_offset
        self.use_pure_sdmap_coord = use_pure_sdmap_coord
        if sdmap_coord_fusion not in ('absolute', 'relative', 'weighted'):
            raise ValueError('Unknown SDMap coordinate fusion mode: {}'.format(
                sdmap_coord_fusion))
        self.sdmap_coord_fusion = sdmap_coord_fusion
        self.use_learnable_sdmap_gate_prior = use_learnable_sdmap_gate_prior
        self.use_sdmap_token_gate_prior = use_sdmap_token_gate_prior
        self.use_learnable_sdmap_token_gate_prior = (
            use_learnable_sdmap_token_gate_prior)
        self.sdmap_token_gate_value = sdmap_token_gate_value
        self.train_legacy_sdmap_offset_branches = train_legacy_sdmap_offset_branches
        self.sdmap_pointwise_num_pts = sdmap_pointwise_num_pts
        self.sdmap_pointwise_coord_dim = sdmap_pointwise_coord_dim
        self.sdmap_gate_log_interval = sdmap_gate_log_interval
        self.sdmap_gate_prior_bias = nn.Parameter(
            torch.tensor([sdmap_gate_prior_bias_init], dtype=torch.float32)
        )
        self.sdmap_token_gate_prior_bias = nn.Parameter(
            torch.tensor(
                [sdmap_token_gate_prior_bias_init], dtype=torch.float32)
        )
        self.sdmap_offset_blend = nn.Parameter(
            torch.tensor([sdmap_offset_blend_init], dtype=torch.float32)
        )

        if use_hybrid_decoder:
            self.map_lane_align = MapLaneTopKAlign(embed_dims, topk=map_topk)
            self.map_edge_to_adj = nn.Linear(embed_dims, 1)
            self.final_map_edge = FinalMapEdge(embed_dims)
            if (use_directional_skeleton_attention
                    or use_directional_skeleton_auxiliary):
                self.directional_skeleton_attention = DirectionalSkeletonAttention(
                    embed_dims=embed_dims, init_gate=directional_attention_gate_init)
            self.sdmap_adj_gate = nn.Parameter(
                torch.tensor(float(sdmap_adj_gate_init), dtype=torch.float32)
            )

        
        
        self.sdmap_offset_branches = ModuleList([
            nn.Sequential(
                nn.Linear(embed_dims, embed_dims),
                nn.ReLU(inplace=True),
                nn.Dropout(0.1),
                nn.Linear(embed_dims, embed_dims),
                nn.ReLU(inplace=True),
                nn.Linear(embed_dims, 3),
            )
            for _ in range(len(self.layers))
        ])

        
        self.sdmap_offset_gate_branches = ModuleList([
            nn.Sequential(
                nn.Linear(embed_dims * 2, embed_dims),
                nn.ReLU(inplace=True),
                nn.Dropout(0.1),
                nn.Linear(embed_dims, 1),
            )
            for _ in range(len(self.layers))
        ])

        
        
        pointwise_out_dim = sdmap_pointwise_num_pts * sdmap_pointwise_coord_dim
        self.sdmap_anchor_conditioned_offset_branches = ModuleList([
            nn.Sequential(
                nn.Linear(embed_dims * 2, embed_dims),
                nn.ReLU(inplace=True),
                nn.Dropout(0.1),
                nn.Linear(embed_dims, embed_dims),
                nn.ReLU(inplace=True),
                nn.Linear(embed_dims, pointwise_out_dim),
            )
            for _ in range(len(self.layers))
        ])

        
        self.edge_extra_delta_branch = nn.Sequential(
            nn.Linear(3, embed_dims),
            nn.ReLU(inplace=True),
            nn.Dropout(0.1),
            nn.Linear(embed_dims, 1),
        )
        self.edge_extra_delta_weight = nn.Parameter(
            torch.tensor([-4.0], dtype=torch.float32)
        )
        self._init_sdmap_a_branches()
        self._set_sdmap_a_requires_grad()

    def _set_module_requires_grad(self, module, enabled):
        for param in module.parameters():
            param.requires_grad = enabled

    def _set_sdmap_a_requires_grad(self):
        
        anchor_cond_enabled = bool(
            self.use_sdmap_offset
            and self.use_direct_sdmap_anchor
            and self.use_anchor_conditioned_sdmap_offset)
        offset_enabled = bool(
            self.use_sdmap_offset
            and (not anchor_cond_enabled
                 or self.train_legacy_sdmap_offset_branches))
        dynamic_gate_enabled = bool(
            self.use_sdmap_offset
            and self.use_dynamic_sdmap_offset_gate
            and not self.use_pure_sdmap_coord)
        blend_enabled = bool(
            self.use_sdmap_offset
            and not self.use_dynamic_sdmap_offset_gate
            and not self.use_pure_sdmap_coord)
        edge_enabled = bool(self.use_geometry_aware_edge_refiner)

        self._set_module_requires_grad(self.sdmap_offset_branches, offset_enabled)
        self._set_module_requires_grad(
            self.sdmap_offset_gate_branches, dynamic_gate_enabled)
        self.sdmap_gate_prior_bias.requires_grad = bool(
            self.use_learnable_sdmap_gate_prior
            and dynamic_gate_enabled)
        self.sdmap_token_gate_prior_bias.requires_grad = bool(
            self.use_sdmap_token_gate_prior
            and self.use_learnable_sdmap_token_gate_prior
            and dynamic_gate_enabled)
        self.sdmap_offset_blend.requires_grad = (
            blend_enabled or self.train_legacy_sdmap_offset_branches)
        self._set_module_requires_grad(
            self.sdmap_anchor_conditioned_offset_branches, anchor_cond_enabled)
        self._set_module_requires_grad(self.edge_extra_delta_branch, edge_enabled)
        self.edge_extra_delta_weight.requires_grad = edge_enabled

    def _init_sdmap_a_branches(self):
        
        for branch in self.sdmap_offset_branches:
            last_layer = branch[-1]
            nn.init.zeros_(last_layer.weight)
            nn.init.zeros_(last_layer.bias)

        for branch in self.sdmap_offset_gate_branches:
            last_layer = branch[-1]
            nn.init.zeros_(last_layer.weight)
            nn.init.constant_(last_layer.bias, self.dynamic_gate_init)

        for branch in self.sdmap_anchor_conditioned_offset_branches:
            last_layer = branch[-1]
            nn.init.zeros_(last_layer.weight)
            nn.init.zeros_(last_layer.bias)

        last_layer = self.edge_extra_delta_branch[-1]
        nn.init.zeros_(last_layer.weight)
        nn.init.zeros_(last_layer.bias)

    def init_weights(self):
        super().init_weights()
        self._init_sdmap_a_branches()
        self._set_sdmap_a_requires_grad()

    def _normalize_map_node(self, map_node, bs):
        """Normalize map nodes and create a batch-valid mask."""
        if isinstance(map_node, (list, tuple)):
            if len(map_node) != bs:
                raise ValueError('map_node batch length does not match query batch')
            max_num = max((x.shape[0] for x in map_node), default=0)
            dim = map_node[0].shape[-1]
            output = map_node[0].new_zeros((bs, max_num, dim))
            valid = torch.zeros((bs, max_num), dtype=torch.bool, device=map_node[0].device)
            for index, row in enumerate(map_node):
                count = row.shape[0]
                output[index, :count] = row
                valid[index, :count] = True
            return output, valid
        if map_node.dim() == 3 and map_node.shape[0] != bs:
            map_node = map_node.permute(1, 0, 2)
        return map_node, torch.ones(
            map_node.shape[:2], dtype=torch.bool, device=map_node.device)

    def _normalize_map_pair_reprs(self, map_pair_reprs, bs):
        """Normalize pair representations to a padded batch tensor."""
        if isinstance(map_pair_reprs, (list, tuple)):
            if len(map_pair_reprs) != bs:
                raise ValueError('map_pair_reprs batch length does not match query batch')
            max_num = max((x.shape[0] for x in map_pair_reprs), default=0)
            dim = map_pair_reprs[0].shape[-1]
            output = map_pair_reprs[0].new_zeros((bs, max_num, max_num, dim))
            for index, row in enumerate(map_pair_reprs):
                count = row.shape[0]
                output[index, :count, :count] = row
            return output
        if map_pair_reprs.dim() == 4 and map_pair_reprs.shape[0] != bs:
            return map_pair_reprs.permute(2, 0, 1, 3)
        return map_pair_reprs

    def _normalize_map_pos(self, map_pos, bs, dtype, device, target_num=None):
        """Normalize raw SDMap polyline points to [bs, N_map, C/P/C]."""
        if isinstance(map_pos, list):
            max_num = target_num or max(pos.shape[0] for pos in map_pos)
            padded_pos = []
            for pos in map_pos:
                pos = pos.to(device=device, dtype=dtype)
                num = min(pos.shape[0], max_num)
                padded = pos.new_zeros((max_num,) + pos.shape[1:])
                padded[:num] = pos[:num]
                padded_pos.append(padded)
            return torch.stack(padded_pos, dim=0)

        if isinstance(map_pos, tuple):
            return self._normalize_map_pos(
                list(map_pos), bs, dtype, device, target_num=target_num)

        map_pos = map_pos.to(device=device, dtype=dtype)
        if map_pos.dim() == 2 and bs == 1:
            return map_pos.unsqueeze(0)
        if map_pos.dim() == 3 and map_pos.shape[0] != bs:
            if map_pos.shape[1] == bs:
                return map_pos.permute(1, 0, 2)
            if bs == 1:
                return map_pos.unsqueeze(0)
        if map_pos.dim() == 4 and map_pos.shape[0] != bs:
            if map_pos.shape[1] == bs:
                return map_pos.permute(1, 0, 2, 3)
            if bs == 1:
                return map_pos.unsqueeze(0)
        return map_pos

    def _align_anchor_to_target(self, anchor, target_coord):
        """Align SDMap anchor point count and coord dim to coord_abs."""
        if anchor.size(2) != target_coord.size(2):
            if anchor.size(2) == 1:
                anchor = anchor.expand(-1, -1, target_coord.size(2), -1)
            else:
                bs, num_query, src_pts, coord_dim = anchor.shape
                anchor_flat = anchor.permute(0, 1, 3, 2).reshape(
                    bs * num_query, coord_dim, src_pts)
                anchor_flat = F.interpolate(
                    anchor_flat,
                    size=target_coord.size(2),
                    mode='linear',
                    align_corners=True)
                anchor = anchor_flat.reshape(
                    bs, num_query, coord_dim, target_coord.size(2)).permute(0, 1, 3, 2)

        coord_dim = target_coord.size(-1)
        if anchor.size(-1) > coord_dim:
            anchor = anchor[..., :coord_dim]
        elif anchor.size(-1) < coord_dim:
            
            anchor = torch.cat(
                [anchor, target_coord[..., anchor.size(-1):]], dim=-1)
        return anchor

    def _build_total_attn_lm_for_offset(self, attn_lm, global_topk, num_total):
        
        if attn_lm is None or global_topk is None or num_total == attn_lm.size(1):
            return attn_lm

        bs, _, num_map = attn_lm.shape
        num_extra = num_total - attn_lm.size(1)
        map_attn = attn_lm.new_zeros(bs, num_extra, num_map)
        map_idx = global_topk[:, :num_extra].unsqueeze(-1)
        map_attn = map_attn.scatter(
            2, map_idx, torch.ones_like(map_idx, dtype=map_attn.dtype))
        return torch.cat([attn_lm, map_attn], dim=1)

    def _gather_topk_map_pos(self, map_pos, global_topk, bs, dtype, device):
        
        if map_pos is None or global_topk is None:
            return None

        map_pos = self._normalize_map_pos(
            map_pos, bs, dtype, device, target_num=global_topk.max().item() + 1)
        if map_pos is None or map_pos.dim() not in (3, 4):
            return None

        num_map = map_pos.size(1)
        safe_topk = global_topk.clamp(min=0, max=max(num_map - 1, 0))
        if map_pos.dim() == 3:
            gather_idx = safe_topk.unsqueeze(-1).expand(
                -1, -1, map_pos.size(-1))
        else:
            gather_idx = safe_topk[:, :, None, None].expand(
                -1, -1, map_pos.size(2), map_pos.size(3))
        return map_pos.gather(1, gather_idx)

    def _gather_topk_token_anchor_attn(self,
                                       dense_sim,
                                       global_topk,
                                       selected_valid_mask=None):
        
        if dense_sim is None or global_topk is None:
            return None

        bs, num_lane, _ = dense_sim.shape
        gather_idx = global_topk.unsqueeze(1).expand(-1, num_lane, -1)
        score = dense_sim.gather(2, gather_idx)

        if selected_valid_mask is not None:
            valid = selected_valid_mask.to(device=score.device, dtype=torch.bool)
            if valid.dim() == 2 and valid.shape[0] != bs:
                valid = valid.permute(1, 0)
            empty_mask = ~valid.any(dim=1)
            first_valid = torch.arange(
                valid.size(1), device=valid.device).eq(0).unsqueeze(0)
            valid = valid | (empty_mask.unsqueeze(1) & first_valid.expand_as(valid))
            score = score.masked_fill(~valid.unsqueeze(1), float('-inf'))

        score = torch.nan_to_num(score, nan=0.0, posinf=1e4, neginf=-1e4)
        attn = torch.softmax(score, dim=-1)
        if selected_valid_mask is not None:
            valid = selected_valid_mask.to(device=attn.device, dtype=torch.bool)
            if valid.dim() == 2 and valid.shape[0] != bs:
                valid = valid.permute(1, 0)
            attn = attn.masked_fill(~valid.unsqueeze(1), 0.0)
            attn = attn / attn.sum(dim=-1, keepdim=True).clamp(min=1e-6)
        return attn

    def _build_total_topk_token_anchor_attn(self, lane_attn, num_total):
        
        if lane_attn is None:
            return None
        bs, num_lane, num_anchor = lane_attn.shape
        num_extra = num_total - num_lane
        if num_extra <= 0:
            return lane_attn

        token_attn = lane_attn.new_zeros(bs, num_extra, num_anchor)
        diag_num = min(num_extra, num_anchor)
        diag_idx = torch.arange(diag_num, device=lane_attn.device)
        token_attn[:, diag_idx, diag_idx] = 1.0
        return torch.cat([lane_attn, token_attn], dim=1)

    def _build_sdmap_agg_for_offset(self,
                                    attn_lm,
                                    map_node_bs,
                                    target_num,
                                    map_valid_mask=None):
        
        if attn_lm is None or map_node_bs is None:
            return None

        bs, _, num_map = attn_lm.shape
        num_map = min(num_map, map_node_bs.size(1))
        if num_map <= 0:
            return None

        attn = attn_lm[..., :num_map].to(
            dtype=map_node_bs.dtype, device=map_node_bs.device)
        map_node_bs = map_node_bs[:, :num_map]

        if map_valid_mask is not None:
            valid = map_valid_mask.to(device=attn.device, dtype=torch.bool)
            if valid.dim() == 2 and valid.shape[0] != bs:
                valid = valid.permute(1, 0)
            valid = valid[:, :num_map]
            attn = attn.masked_fill(~valid.unsqueeze(1), 0.0)

        attn = attn / attn.sum(-1, keepdim=True).clamp(min=1e-6)
        if self.detach_sdmap_anchor:
            attn = attn.detach()
            map_node_bs = map_node_bs.detach()

        sdmap_agg = torch.einsum('bnm,bmd->bnd', attn, map_node_bs)
        if sdmap_agg.size(1) != target_num:
            sdmap_agg = sdmap_agg[:, :target_num]
        return sdmap_agg

    def _build_sdmap_anchor(self, attn_lm, map_pos, target_coord, map_valid_mask=None):
        
        if attn_lm is None or map_pos is None:
            return None

        bs, _, num_map = attn_lm.shape
        map_pos = self._normalize_map_pos(
            map_pos, bs, target_coord.dtype, target_coord.device,
            target_num=num_map)

        if map_pos.dim() not in (3, 4):
            return None

        num_map = min(num_map, map_pos.size(1))
        attn = attn_lm[..., :num_map].to(
            dtype=target_coord.dtype, device=target_coord.device)
        map_pos = map_pos[:, :num_map]

        if map_valid_mask is not None:
            valid = map_valid_mask.to(device=attn.device, dtype=torch.bool)
            if valid.dim() == 2 and valid.shape[0] != bs:
                valid = valid.permute(1, 0)
            valid = valid[:, :num_map]
            attn = attn.masked_fill(~valid.unsqueeze(1), 0.0)

        
        if self.sdmap_anchor_topk > 0 and self.sdmap_anchor_topk < num_map:
            _, topk_idx = torch.topk(attn, k=self.sdmap_anchor_topk, dim=-1)
            topk_mask = torch.zeros_like(attn, dtype=torch.bool)
            topk_mask = topk_mask.scatter(
                2, topk_idx, torch.ones_like(topk_idx, dtype=torch.bool))
            attn = attn.masked_fill(~topk_mask, 0.0)

        attn_sum = attn.sum(-1, keepdim=True)
        has_anchor = attn_sum > 1e-6
        attn = attn / attn_sum.clamp(min=1e-6)

        if self.detach_sdmap_anchor:
            attn = attn.detach()
            map_pos = map_pos.detach()

        if map_pos.dim() == 3:
            anchor = torch.einsum('bnm,bmc->bnc', attn, map_pos)
            anchor = anchor.unsqueeze(2).expand(
                -1, -1, target_coord.size(2), -1)
        else:
            anchor = torch.einsum('bnm,bmpc->bnpc', attn, map_pos)

        anchor = self._align_anchor_to_target(anchor, target_coord)
        if self.detach_sdmap_anchor:
            anchor = anchor.detach()
        return torch.where(has_anchor.unsqueeze(-1), anchor, target_coord)

    def _build_direct_sdmap_anchor(self,
                                   attn_lm,
                                   map_pos,
                                   target_coord,
                                   map_node_bs=None,
                                   map_valid_mask=None):
        
        if attn_lm is None or map_pos is None:
            return None, None

        bs, num_query, num_map = attn_lm.shape
        map_pos = self._normalize_map_pos(
            map_pos, bs, target_coord.dtype, target_coord.device,
            target_num=num_map)
        if map_pos is None or map_pos.dim() not in (3, 4):
            return None, None

        num_map = min(num_map, map_pos.size(1))
        if map_node_bs is not None:
            num_map = min(num_map, map_node_bs.size(1))
        if num_map <= 0:
            return None, None

        score = attn_lm[..., :num_map].to(
            dtype=target_coord.dtype, device=target_coord.device)
        map_pos = map_pos[:, :num_map]

        if map_valid_mask is not None:
            valid = map_valid_mask.to(device=score.device, dtype=torch.bool)
            if valid.dim() == 2 and valid.shape[0] != bs:
                valid = valid.permute(1, 0)
            valid = valid[:, :num_map]
            has_valid = valid.any(dim=1, keepdim=True)
            safe_valid = valid.clone()
            empty_mask = ~safe_valid.any(dim=1)
            first_valid = torch.arange(
                safe_valid.size(1), device=safe_valid.device).eq(0).unsqueeze(0)
            safe_valid = safe_valid | (
                empty_mask.unsqueeze(1) & first_valid.expand_as(safe_valid))
            score = score.masked_fill(~safe_valid.unsqueeze(1), float('-inf'))
        else:
            has_valid = score.new_ones(bs, 1, dtype=torch.bool)

        anchor_idx = torch.argmax(score, dim=-1)
        batch_idx = torch.arange(bs, device=target_coord.device)[:, None]

        if map_pos.dim() == 4:
            map_pos_anchor = map_pos.mean(dim=2)
        else:
            map_pos_anchor = map_pos
        anchor = map_pos_anchor[batch_idx, anchor_idx].unsqueeze(2)
        anchor = self._align_anchor_to_target(anchor, target_coord)

        anchor_feat = None
        if map_node_bs is not None:
            map_node_bs = map_node_bs[:, :num_map].to(
                dtype=target_coord.dtype, device=target_coord.device)
            anchor_feat = map_node_bs[batch_idx, anchor_idx]

        if self.detach_sdmap_anchor:
            anchor = anchor.detach()
            if anchor_feat is not None:
                anchor_feat = anchor_feat.detach()

        has_anchor = has_valid.expand(-1, num_query).unsqueeze(-1).unsqueeze(-1)
        anchor = torch.where(has_anchor, anchor, target_coord)
        return anchor, anchor_feat

    def _align_delta_to_target(self, delta, target_coord):
        
        if delta.size(2) != target_coord.size(2):
            if delta.size(2) == 1:
                delta = delta.expand(-1, -1, target_coord.size(2), -1)
            else:
                bs, num_query, src_pts, coord_dim = delta.shape
                delta_flat = delta.permute(0, 1, 3, 2).reshape(
                    bs * num_query, coord_dim, src_pts)
                delta_flat = F.interpolate(
                    delta_flat,
                    size=target_coord.size(2),
                    mode='linear',
                    align_corners=True)
                delta = delta_flat.reshape(
                    bs, num_query, coord_dim, target_coord.size(2)).permute(0, 1, 3, 2)

        coord_dim = target_coord.size(-1)
        if delta.size(-1) > coord_dim:
            delta = delta[..., :coord_dim]
        elif delta.size(-1) < coord_dim:
            delta_pad = delta.new_zeros(
                delta.shape[:-1] + (coord_dim - delta.size(-1),))
            delta = torch.cat([delta, delta_pad], dim=-1)
        return delta

    def _build_sdmap_delta(self, lid, output, coord_abs):
        
        coord_dim = coord_abs.shape[-1]
        delta = self.sdmap_offset_branches[lid](output)
        delta = torch.tanh(delta) * self.sdmap_offset_scale
        delta = delta[..., :coord_dim]

        if delta.size(-1) < coord_dim:
            delta_pad = delta.new_zeros(
                delta.shape[:-1] + (coord_dim - delta.size(-1),))
            delta = torch.cat([delta, delta_pad], dim=-1)

        return delta.unsqueeze(2).expand_as(coord_abs)

    def _build_anchor_conditioned_sdmap_delta(self,
                                             lid,
                                             output,
                                             anchor_feat,
                                             coord_abs):
        
        if anchor_feat is None or anchor_feat.size(1) != output.size(1):
            anchor_feat = output.new_zeros(output.shape)
        anchor_feat = anchor_feat.to(dtype=output.dtype, device=output.device)
        offset_input = torch.cat([output, anchor_feat], dim=-1)
        bs, num_query, _ = output.shape
        delta = self.sdmap_anchor_conditioned_offset_branches[lid](offset_input)
        delta = delta.view(
            bs,
            num_query,
            self.sdmap_pointwise_num_pts,
            self.sdmap_pointwise_coord_dim)
        delta = torch.tanh(delta) * self.sdmap_offset_scale
        return self._align_delta_to_target(delta, coord_abs)

    def _maybe_log_dynamic_gate(self, gate):
        
        if (not self.training or self.sdmap_gate_log_interval <= 0
                or gate is None):
            return

        counter = getattr(self, '_sdmap_gate_log_counter', 0) + 1
        self._sdmap_gate_log_counter = counter
        if counter % self.sdmap_gate_log_interval != 0:
            return

        gate_detached = gate.detach()
        msg = (
            'sdmap_offset_gate '
            f'mean={gate_detached.mean().item():.6f} '
            f'min={gate_detached.min().item():.6f} '
            f'max={gate_detached.max().item():.6f}')
        mmcv.print_log(msg, logger='mmdet')

    def _build_sdmap_offset_gate(self, lid, output, sdmap_agg, coord_abs):
        
        if self.use_dynamic_sdmap_offset_gate:
            if sdmap_agg is None or sdmap_agg.size(1) != output.size(1):
                sdmap_agg = output.new_zeros(output.shape)
            sdmap_agg = sdmap_agg.to(dtype=output.dtype, device=output.device)
            gate_input = torch.cat([output, sdmap_agg], dim=-1)
            gate = torch.sigmoid(self.sdmap_offset_gate_branches[lid](gate_input))
            gate = gate.to(dtype=coord_abs.dtype, device=coord_abs.device).unsqueeze(2)
            if self.use_learnable_sdmap_gate_prior:
                gate = self._apply_gate_logit_bias(
                    gate, self.sdmap_gate_prior_bias)
            self._maybe_log_dynamic_gate(gate)
            return gate

        return torch.sigmoid(self.sdmap_offset_blend).to(
            dtype=coord_abs.dtype, device=coord_abs.device)

    def _apply_gate_logit_bias(self, gate, bias):
        gate = gate.clamp(min=1e-4, max=1.0 - 1e-4)
        bias = bias.to(dtype=gate.dtype, device=gate.device).view(1, 1, 1, 1)
        return torch.sigmoid(torch.logit(gate) + bias)

    def _build_geometry_extra_edge_delta(self,
                                         coord,
                                         coord_abs,
                                         coord_sdmap,
                                         prev_lclc_adj,
                                         sdmap_adj):
        
        coord_detached = coord.detach()
        bs, num_query = coord_detached.shape[:2]

        end_i = coord_detached[:, :, -1, :]
        start_j = coord_detached[:, :, 0, :]
        dist_ij = torch.norm(
            end_i.unsqueeze(2) - start_j.unsqueeze(1),
            dim=-1,
            keepdim=True)
        dist_feat = (dist_ij / 20.0).clamp(max=5.0)

        if sdmap_adj is not None:
            map_prior_feat = sdmap_adj.detach().to(
                dtype=coord_detached.dtype, device=coord_detached.device).unsqueeze(-1)
        else:
            map_prior_feat = coord_detached.new_zeros(bs, num_query, num_query, 1)

        if coord_sdmap is not None:
            corr_mag = torch.norm(
                (coord_sdmap - coord_abs).detach(),
                dim=-1).mean(-1)
            corr_pair = 0.5 * (
                corr_mag.unsqueeze(2) + corr_mag.unsqueeze(1)).unsqueeze(-1)
        else:
            corr_pair = coord_detached.new_zeros(bs, num_query, num_query, 1)

        extra_edge_feat = torch.cat(
            [dist_feat, map_prior_feat, corr_pair],
            dim=-1)
        extra_delta = self.edge_extra_delta_branch(extra_edge_feat).squeeze(-1)
        alpha = torch.sigmoid(self.edge_extra_delta_weight).to(
            dtype=extra_delta.dtype, device=extra_delta.device)
        return alpha * extra_delta

    def _gather_topk_map_tokens_and_edges(
        self,
        sparse_attn,
        dense_sim,
        map_node_bs,
        map_pair_reprs_bs,
        map_valid_mask=None,
    ):
        """Select global top-K sdmap nodes and gather their native edge prior.

        Global top-K is selected by dense lane-map similarity, while sparse_attn
        is used as lane-map adjacency block after top-K nodes are selected.

        Returns:
            selected_map: [bs, K, D]
            selected_sparse_attn: [bs, N_lane, K]
            selected_map_adj: [bs, K, K]
            selected_valid_mask: [bs, K]
            global_topk: [bs, K]
        """
        bs, num_lane, num_map = sparse_attn.shape
        K = min(self.map_topk, num_map)

        global_scores = dense_sim.max(dim=1).values  # [bs, N_map]

        if map_valid_mask is not None:
            global_scores = global_scores.masked_fill(~map_valid_mask, float("-inf"))

        _, global_topk = torch.topk(global_scores, k=K, dim=-1)  # [bs, K]

        node_idx = global_topk.unsqueeze(-1).expand(-1, -1, map_node_bs.shape[-1])
        selected_map = map_node_bs.gather(1, node_idx)  # [bs, K, D]

        attn_idx = global_topk.unsqueeze(1).expand(-1, num_lane, -1)
        selected_sparse_attn = sparse_attn.gather(2, attn_idx)  # [bs, N_lane, K]
        selected_sparse_attn = selected_sparse_attn / selected_sparse_attn.sum(
            dim=-1,
            keepdim=True,
        ).clamp(min=1e-6)

        batch_idx = torch.arange(bs, device=map_node_bs.device)[:, None, None]
        row_idx = global_topk[:, :, None]
        col_idx = global_topk[:, None, :]

        selected_map_edges = map_pair_reprs_bs[batch_idx, row_idx, col_idx, :]
        selected_map_adj = self.map_edge_to_adj(selected_map_edges).squeeze(-1).sigmoid()

        if map_valid_mask is not None:
            selected_valid_mask = map_valid_mask.gather(1, global_topk)
        else:
            selected_valid_mask = torch.ones(
                (bs, K),
                dtype=torch.bool,
                device=map_node_bs.device,
            )

        return (
            selected_map,
            selected_sparse_attn,
            selected_map_adj,
            selected_valid_mask,
            global_topk,
            selected_map_edges,
        )

    def _build_sdmap_total_adj(
        self,
        bs,
        num_lane,
        num_total,
        selected_sparse_attn=None,
        selected_map_adj=None,
        dtype=None,
        device=None,
    ):
        """Build sdmap residual adjacency in total-token space.

        Blocks:
            lane-lane: zeros
            lane-map: selected lane-map alignment
            map-lane: transpose alignment
            map-map: selected sdmap native edge adjacency
        """
        sdmap_adj = torch.zeros(
            (bs, num_total, num_total),
            dtype=dtype,
            device=device,
        )

        if selected_sparse_attn is None or selected_map_adj is None:
            return sdmap_adj

        K = selected_sparse_attn.size(-1)
        gate = self.sdmap_adj_gate.sigmoid()

        sdmap_adj[:, :num_lane, num_lane:num_lane + K] = gate * selected_sparse_attn
        sdmap_adj[:, num_lane:num_lane + K, :num_lane] = (
            gate * selected_sparse_attn.transpose(1, 2)
        )
        sdmap_adj[:, num_lane:num_lane + K, num_lane:num_lane + K] = (
            gate * selected_map_adj
        )

        return sdmap_adj

    def _gather_map_reference_points(self, map_reference_points, global_topk, bs):
        """Gather top-K map reference points if provided by caller."""
        map_ref_bs, _ = self._normalize_map_node(map_reference_points, bs)
        ref_idx = global_topk.unsqueeze(-1).expand(-1, -1, map_ref_bs.shape[-1])
        return map_ref_bs.gather(1, ref_idx)

    def _make_total_reference_points(
        self,
        reference_points,
        selected_map_ref_points,
        selected_sparse_attn,
    ):
        
        if selected_map_ref_points is not None:
            map_reference_points = selected_map_ref_points

            if map_reference_points.dim() == 3 and reference_points.dim() == 4:
                map_reference_points = map_reference_points.unsqueeze(2)

            if reference_points.dim() == 4 and map_reference_points.size(2) == 1:
                map_reference_points = map_reference_points.repeat(
                    1,
                    1,
                    reference_points.size(2),
                    1,
                )

            if map_reference_points.size(-1) != reference_points.size(-1):
                map_reference_points = map_reference_points[
                    ..., :reference_points.size(-1)
                ]

            return torch.cat([reference_points, map_reference_points], dim=1)

        if reference_points.dim() == 4:
            map_ref = torch.einsum(
                "bkn,bnpd->bkpd",
                selected_sparse_attn.transpose(1, 2),
                reference_points,
            )
        else:
            map_ref = torch.einsum(
                "bkn,bnd->bkd",
                selected_sparse_attn.transpose(1, 2),
                reference_points,
            )

        return torch.cat([reference_points, map_ref], dim=1)

    def _pad_query_pos(self, query_pos, selected_map, selected_sparse_attn):
        """Pad query_pos from N_lane to N_total.

        The original attention module adds query + query_pos.
        After sdmap tokens are padded to query, query_pos must be padded too,
        otherwise shapes become [N_total, bs, D] vs [N_lane, bs, D].

        Preferred simple semantics:
            Use selected_map features as positional/additive embedding for
            the padded sdmap tokens, because these tokens are already projected
            to D.

        Fallback:
            If layout is batch-first, handle [bs, N_lane, D] as well.
        """
        if query_pos is None or selected_map is None:
            return query_pos

        # query_pos: [N_lane, bs, D], selected_map: [bs, K, D]
        if query_pos.dim() == 3 and query_pos.shape[1] == selected_map.shape[0]:
            map_query_pos = selected_map.permute(1, 0, 2).to(
                dtype=query_pos.dtype,
                device=query_pos.device,
            )
            return torch.cat([query_pos, map_query_pos], dim=0)

        # query_pos: [bs, N_lane, D]
        if query_pos.dim() == 3 and query_pos.shape[0] == selected_map.shape[0]:
            map_query_pos = selected_map.to(
                dtype=query_pos.dtype,
                device=query_pos.device,
            )
            return torch.cat([query_pos, map_query_pos], dim=1)

        return query_pos

    def forward(
        self,
        query,
        *args,
        reference_points=None,
        lclc_branches=None,
        lcte_branches=None,
        reg_branches=None,
        pts_num=3,
        key_padding_mask=None,
        te_feats=None,
        te_cls_scores=None,
        map_node=None,
        map_pair_reprs=None,
        map_valid_mask=None,
        map_reference_points=None,
        map_pos=None,
        **kwargs,
    ):
        
        output = query  # [N_lane, bs, D]

        bs = query.size(1)
        num_lane = query.size(0)
        num_te_query = te_feats.size(2)

        selected_sparse_attn = None
        selected_map_adj = None
        selected_map_valid_mask = None
        selected_map_ref_points = None
        selected_map = None
        global_topk = None
        attn_lm_for_offset = None
        map_node_bs_for_offset = None
        sdmap_agg_for_offset = None
        map_pos_for_offset = map_pos
        map_valid_mask_for_offset = map_valid_mask
        selected_anchor_attn_for_offset = None
        selected_map_pos_for_offset = None

        # ── 1. Select sdmap top-K nodes and pad them into query ───────
        if self.use_hybrid_decoder and map_node is not None:
            q_bs = output.permute(1, 0, 2)  # [bs, N_lane, D]

            map_node_bs, inferred_valid_mask = self._normalize_map_node(map_node, bs)
            if map_valid_mask is None:
                map_valid_mask = inferred_valid_mask
            map_node_bs_for_offset = map_node_bs
            if map_node_bs.size(1) > 0:
                need_sdmap_align = (
                    map_pair_reprs is not None
                    or (self.use_sdmap_offset and map_pos is not None)
                )

                if need_sdmap_align:
                    sparse_attn, _, _, dense_sim = self.map_lane_align(
                        q_bs,
                        map_node_bs,
                        map_valid_mask,
                        return_sim=True,
                    )
                    attn_lm_for_offset = sparse_attn

                if map_pair_reprs is not None:
                    map_pair_reprs_bs = self._normalize_map_pair_reprs(
                        map_pair_reprs, bs)

                    (
                        selected_map,
                        selected_sparse_attn,
                        selected_map_adj,
                        selected_map_valid_mask,
                        global_topk,
                        selected_map_edges,
                    ) = self._gather_topk_map_tokens_and_edges(
                        sparse_attn=sparse_attn,
                        dense_sim=dense_sim,
                        map_node_bs=map_node_bs,
                        map_pair_reprs_bs=map_pair_reprs_bs,
                        map_valid_mask=map_valid_mask,
                    )

                    if (self.use_directional_skeleton_attention
                            or self.use_directional_skeleton_auxiliary):
                        selected_map_pos_for_offset = self._gather_topk_map_pos(
                            map_pos=map_pos,
                            global_topk=global_topk,
                            bs=bs,
                            dtype=query.dtype,
                            device=query.device)
                        if selected_map_pos_for_offset is not None:
                            directional_logits = self.directional_skeleton_attention(
                                selected_map, selected_map_edges,
                                selected_map_pos_for_offset)
                            # Preserve the pre-fusion relation for the optional
                            # geometry-based directional consistency loss.
                            self.last_directional_logits = directional_logits
                            self.last_directional_support = selected_map_adj.detach()
                            self.last_directional_pos = selected_map_pos_for_offset
                            if self.use_directional_skeleton_attention:
                                directional_adj = directional_logits.sigmoid()
                                direction_gate = self.directional_skeleton_attention.gate.sigmoid()
                                selected_map_adj = (
                                    (1.0 - direction_gate) * selected_map_adj
                                    + direction_gate * directional_adj)

                    if (self.use_topk_token_anchor_bank
                            and self.use_direct_sdmap_anchor):
                        
                        
                        
                        selected_anchor_attn_for_offset = \
                            self._gather_topk_token_anchor_attn(
                                dense_sim=dense_sim,
                                global_topk=global_topk,
                                selected_valid_mask=selected_map_valid_mask)
                        selected_map_pos_for_offset = self._gather_topk_map_pos(
                            map_pos=map_pos,
                            global_topk=global_topk,
                            bs=bs,
                            dtype=query.dtype,
                            device=query.device)

                    # After padding, selected sdmap tokens are normal lane-query tokens.
                    output_bs = torch.cat([q_bs, selected_map], dim=1)  # [bs, N_total, D]
                    output = output_bs.permute(1, 0, 2)  # [N_total, bs, D]

                    if map_reference_points is not None:
                        selected_map_ref_points = self._gather_map_reference_points(
                            map_reference_points,
                            global_topk,
                            bs,
                        )

                    # query_pos is usually passed through **kwargs from the transformer.
                    # Once query is padded to N_total, query_pos must be padded as well.
                    if "query_pos" in kwargs and kwargs["query_pos"] is not None:
                        kwargs["query_pos"] = self._pad_query_pos(
                            kwargs["query_pos"],
                            selected_map,
                            selected_sparse_attn,
                        )

        # ─────────────────────────────────────────────────────────────
        num_total = output.size(0)
        num_map_token = num_total - num_lane
        if (self.use_topk_token_anchor_bank and self.use_direct_sdmap_anchor
                and selected_anchor_attn_for_offset is not None
                and selected_map is not None
                and selected_map_pos_for_offset is not None):
            attn_lm_for_offset = self._build_total_topk_token_anchor_attn(
                selected_anchor_attn_for_offset, num_total)
            map_node_bs_for_offset = selected_map
            map_pos_for_offset = selected_map_pos_for_offset
            map_valid_mask_for_offset = selected_map_valid_mask
        else:
            attn_lm_for_offset = self._build_total_attn_lm_for_offset(
                attn_lm_for_offset, global_topk, num_total)
            map_valid_mask_for_offset = map_valid_mask

        sdmap_agg_for_offset = self._build_sdmap_agg_for_offset(
            attn_lm=attn_lm_for_offset,
            map_node_bs=map_node_bs_for_offset,
            target_num=num_total,
            map_valid_mask=map_valid_mask_for_offset)

        # ── 2. Pad reference points, masks and graph states to N_total ─
        if num_map_token > 0:
            reference_points = self._make_total_reference_points(
                reference_points=reference_points,
                selected_map_ref_points=selected_map_ref_points,
                selected_sparse_attn=selected_sparse_attn,
            )

        if key_padding_mask is not None and num_map_token > 0:
            if selected_map_valid_mask is not None:
                map_padding_mask = ~selected_map_valid_mask
            else:
                map_padding_mask = torch.zeros(
                    (bs, num_map_token),
                    dtype=torch.bool,
                    device=query.device,
                )

            key_padding_mask = torch.cat([key_padding_mask, map_padding_mask], dim=1)

        sdmap_adj = self._build_sdmap_total_adj(
            bs=bs,
            num_lane=num_lane,
            num_total=num_total,
            selected_sparse_attn=selected_sparse_attn,
            selected_map_adj=selected_map_adj,
            dtype=query.dtype,
            device=query.device,
        )

        prev_lclc_adj = sdmap_adj.clone()
        prev_lcte_adj = torch.zeros(
            (bs, num_total, num_te_query),
            dtype=query.dtype,
            device=query.device,
        )

        intermediate = []
        intermediate_reference_points = []
        intermediate_lclc_rel = []
        intermediate_lcte_rel = []
        outputs_coords = []

        # ── 3. Original TopoLogic decoder loop on N_total tokens ──────
        for lid, layer in enumerate(self.layers):
            reference_points_input = reference_points[..., :2].unsqueeze(2)

            output = layer(
                output,
                *args,
                reference_points=reference_points_input,
                key_padding_mask=key_padding_mask,
                te_query=te_feats[lid],
                te_cls_scores=te_cls_scores[lid],
                lclc_adj=prev_lclc_adj,
                lcte_adj=prev_lcte_adj,
                **kwargs,
            )

            output = output.permute(1, 0, 2)  # [bs, N_total, D]

            # All tokens are now lane-query tokens. The original heads operate on
            # the enlarged query set directly.
            tmp = reg_branches[lid](output)

            bs_cur, num_q, _ = tmp.shape
            tmp = tmp.view(bs_cur, num_q, -1, pts_num)

            reference = inverse_sigmoid(reference_points)
            tmp = tmp + reference.unsqueeze(2)
            tmp = tmp.sigmoid()

            coord_abs = tmp.clone()
            coord_abs[..., 0] = (
                coord_abs[..., 0] * (self.pc_range[3] - self.pc_range[0])
                + self.pc_range[0]
            )
            coord_abs[..., 1] = (
                coord_abs[..., 1] * (self.pc_range[4] - self.pc_range[1])
                + self.pc_range[1]
            )

            if pts_num == 3:
                coord_abs[..., 2] = (
                    coord_abs[..., 2] * (self.pc_range[5] - self.pc_range[2])
                    + self.pc_range[2]
                )

            coord = coord_abs
            coord_sdmap = None

            
            
            if (self.use_sdmap_offset and map_pos_for_offset is not None
                    and attn_lm_for_offset is not None):
                sdmap_agg_for_gate = sdmap_agg_for_offset

                if self.use_direct_sdmap_anchor:
                    anchor, anchor_feat = self._build_direct_sdmap_anchor(
                        attn_lm=attn_lm_for_offset,
                        map_pos=map_pos_for_offset,
                        target_coord=coord_abs,
                        map_node_bs=map_node_bs_for_offset,
                        map_valid_mask=map_valid_mask_for_offset)
                    if anchor is not None:
                        if self.use_anchor_conditioned_sdmap_offset:
                            delta = self._build_anchor_conditioned_sdmap_delta(
                                lid=lid,
                                output=output,
                                anchor_feat=anchor_feat,
                                coord_abs=coord_abs)
                        else:
                            delta = self._build_sdmap_delta(lid, output, coord_abs)
                        coord_sdmap = anchor + delta
                        if anchor_feat is not None:
                            sdmap_agg_for_gate = anchor_feat
                else:
                    delta = self._build_sdmap_delta(lid, output, coord_abs)
                    anchor = self._build_sdmap_anchor(
                        attn_lm=attn_lm_for_offset,
                        map_pos=map_pos_for_offset,
                        target_coord=coord_abs,
                        map_valid_mask=map_valid_mask_for_offset)
                    if anchor is not None:
                        coord_sdmap = anchor + delta

                if coord_sdmap is not None:
                    if self.sdmap_coord_fusion == 'absolute':
                        coord = coord_abs
                    elif (self.use_pure_sdmap_coord
                          or self.sdmap_coord_fusion == 'relative'):
                        # Pure SDMap-coordinate ablation: keep reg_branches for
                        # checkpoint compatibility, but final coord uses only
                        # anchor + learned relative offset.
                        coord = coord_sdmap
                    else:
                        beta = self._build_sdmap_offset_gate(
                            lid=lid,
                            output=output,
                            sdmap_agg=sdmap_agg_for_gate,
                            coord_abs=coord_abs)
                        if (self.use_sdmap_token_gate_prior
                                and num_map_token > 0):
                            # Reused SDMap tokens already come from a selected
                            # SD node, so their anchor is more reliable than a
                            # free learnable query's matched anchor.
                            lane_beta = beta[:, :num_lane]
                            token_beta = beta[:, num_lane:]
                            if self.use_learnable_sdmap_token_gate_prior:
                                token_beta = self._apply_gate_logit_bias(
                                    token_beta,
                                    self.sdmap_token_gate_prior_bias)
                            else:
                                token_beta = token_beta.new_full(
                                    token_beta.shape,
                                    float(self.sdmap_token_gate_value))
                            beta = torch.cat([lane_beta, token_beta], dim=1)
                        coord = (1.0 - beta) * coord_abs + beta * coord_sdmap

            outputs_coord = coord.view(bs_cur, num_q, -1).contiguous()

            o1 = coord.detach().unsqueeze(2).repeat(1, 1, num_total, 1, 1)
            o2 = coord.detach().unsqueeze(1).repeat(1, num_total, 1, 1, 1)

            topo = torch.sum(
                torch.abs(o1[:, :, :, -1, :] - o2[:, :, :, 0, :]),
                dim=3,
            )

            topo_mask = 1 - torch.eye(num_total, device=topo.device)
            topo = torch.exp(-torch.pow(topo, self.P) / self.w) * topo_mask

            lclc_rel_out = lclc_branches[lid](output, output)
            if self.use_geometry_aware_edge_refiner:
                extra_delta = self._build_geometry_extra_edge_delta(
                    coord=coord,
                    coord_abs=coord_abs,
                    coord_sdmap=coord_sdmap,
                    prev_lclc_adj=prev_lclc_adj,
                    sdmap_adj=sdmap_adj)
                lclc_rel_out = lclc_rel_out + extra_delta.unsqueeze(-1)
            if lid == len(self.layers) - 1 and selected_map is not None:
                positions = self._gather_topk_map_pos(
                    map_pos, global_topk, bs, query.dtype, query.device)
                edge_delta = self.final_map_edge(
                    selected_map, selected_map_edges, positions,
                    selected_map_valid_mask, selected_sparse_attn, coord)
                lclc_rel_out = lclc_rel_out + edge_delta.unsqueeze(-1)
            lclc_rel_adj = lclc_rel_out.squeeze(-1).sigmoid()

            prev_lclc_adj = self.lamda_1 * lclc_rel_adj.detach() + self.lamda_2 * topo

            if self.use_hybrid_decoder and self.use_sdmap_adj_residual:
                prev_lclc_adj = prev_lclc_adj + sdmap_adj

            lcte_rel_out = lcte_branches[lid](output, te_feats[lid])
            lcte_rel_adj = lcte_rel_out.squeeze(-1).sigmoid()
            prev_lcte_adj = lcte_rel_adj.detach()

            output = output.permute(1, 0, 2)  # [N_total, bs, D]

            if self.return_intermediate:
                intermediate.append(output)
                intermediate_reference_points.append(reference_points)
                intermediate_lclc_rel.append(lclc_rel_out)
                intermediate_lcte_rel.append(lcte_rel_out)
                outputs_coords.append(outputs_coord)

        if self.return_intermediate:
            map_token_mask = torch.arange(
                num_total, device=output.device).view(1, num_total) >= num_lane
            map_token_mask = map_token_mask.expand(bs, num_total)
            if num_map_token <= 0:
                map_token_mask = torch.zeros(
                    (bs, num_total),
                    dtype=torch.bool,
                    device=output.device,
                )
            debug_info = dict(
                map_token_mask=map_token_mask,
                num_base_lane_query=output.new_tensor(num_lane, dtype=torch.long),
                selected_map_indices=None,
            )
            if self.last_directional_logits is not None:
                debug_info['directional_logits'] = self.last_directional_logits
                debug_info['directional_support'] = self.last_directional_support
                debug_info['directional_pos'] = self.last_directional_pos
            if global_topk is not None:
                debug_info['selected_map_indices'] = global_topk
            return (
                torch.stack(intermediate),
                torch.stack(intermediate_reference_points),
                torch.stack(intermediate_lclc_rel),
                torch.stack(intermediate_lcte_rel),
                torch.stack(outputs_coords),
                debug_info,
            )

        map_token_mask = torch.arange(
            num_total, device=output.device).view(1, num_total) >= num_lane
        map_token_mask = map_token_mask.expand(bs, num_total)
        if num_map_token <= 0:
            map_token_mask = torch.zeros(
                (bs, num_total),
                dtype=torch.bool,
                device=output.device,
            )
        debug_info = dict(
            map_token_mask=map_token_mask,
            num_base_lane_query=output.new_tensor(num_lane, dtype=torch.long),
            selected_map_indices=None,
        )
        if self.last_directional_logits is not None:
            debug_info['directional_logits'] = self.last_directional_logits
            debug_info['directional_support'] = self.last_directional_support
            debug_info['directional_pos'] = self.last_directional_pos
        if global_topk is not None:
            debug_info['selected_map_indices'] = global_topk

        return (
            output,
            reference_points,
            lclc_rel_out,
            lcte_rel_out,
            outputs_coords,
            debug_info,
        )


# ════════════════════════════════════════════════════════════════════════
# ORIGINAL — SGNNDecoderLayer, FFN_SGNN, GCN layers
# ════════════════════════════════════════════════════════════════════════

@TRANSFORMER_LAYER.register_module()
class SGNNDecoderLayer(BaseTransformerLayer):

    def __init__(
        self,
        attn_cfgs,
        ffn_cfgs,
        operation_order=None,
        norm_cfg=dict(type="LN"),
        **kwargs,
    ):
        super(SGNNDecoderLayer, self).__init__(
            attn_cfgs=attn_cfgs,
            ffn_cfgs=ffn_cfgs,
            operation_order=operation_order,
            norm_cfg=norm_cfg,
            **kwargs,
        )

        assert len(operation_order) == 6
        assert set(operation_order) == set(
            ["self_attn", "norm", "cross_attn", "ffn"]
        )

    def forward(
        self,
        query,
        key=None,
        value=None,
        query_pos=None,
        key_pos=None,
        attn_masks=None,
        query_key_padding_mask=None,
        key_padding_mask=None,
        te_query=None,
        te_cls_scores=None,
        lclc_adj=None,
        lcte_adj=None,
        **kwargs,
    ):
        norm_index = 0
        attn_index = 0
        ffn_index = 0
        identity = query

        if attn_masks is None:
            attn_masks = [None for _ in range(self.num_attn)]
        elif isinstance(attn_masks, torch.Tensor):
            attn_masks = [copy.deepcopy(attn_masks) for _ in range(self.num_attn)]
            warnings.warn(
                f"Use same attn_mask in all attentions in {self.__class__.__name__} "
            )
        else:
            assert len(attn_masks) == self.num_attn

        for layer in self.operation_order:
            if layer == "self_attn":
                temp_key = temp_value = query

                query = self.attentions[attn_index](
                    query,
                    temp_key,
                    temp_value,
                    identity if self.pre_norm else None,
                    query_pos=query_pos,
                    key_pos=query_pos,
                    attn_mask=attn_masks[attn_index],
                    key_padding_mask=query_key_padding_mask,
                    **kwargs,
                )

                attn_index += 1
                identity = query

            elif layer == "norm":
                query = self.norms[norm_index](query)
                norm_index += 1

            elif layer == "cross_attn":
                query = self.attentions[attn_index](
                    query,
                    key,
                    value,
                    identity if self.pre_norm else None,
                    query_pos=query_pos,
                    key_pos=key_pos,
                    attn_mask=attn_masks[attn_index],
                    key_padding_mask=key_padding_mask,
                    **kwargs,
                )

                attn_index += 1
                identity = query

            elif layer == "ffn":
                query = self.ffns[ffn_index](
                    query,
                    te_query,
                    lclc_adj,
                    lcte_adj,
                    te_cls_scores,
                    identity=identity if self.pre_norm else None,
                )

                ffn_index += 1

        return query


@FEEDFORWARD_NETWORK.register_module()
class FFN_SGNN(BaseModule):

    def __init__(
        self,
        embed_dims=256,
        feedforward_channels=256,
        num_fcs=2,
        act_cfg=dict(type="ReLU", inplace=True),
        ffn_drop=0.1,
        dropout_layer=None,
        add_identity=True,
        init_cfg=None,
        edge_weight=0.5,
        num_te_classes=13,
        **kwargs,
    ):
        super(FFN_SGNN, self).__init__(init_cfg)

        assert num_fcs >= 2

        self.embed_dims = embed_dims
        self.feedforward_channels = feedforward_channels
        self.num_fcs = num_fcs
        self.act_cfg = act_cfg
        self.activate = build_activation_layer(act_cfg)

        layers = []
        in_channels = embed_dims

        for _ in range(num_fcs - 1):
            layers.append(
                Sequential(
                    Linear(in_channels, feedforward_channels),
                    self.activate,
                    nn.Dropout(ffn_drop),
                )
            )
            in_channels = feedforward_channels

        layers.append(
            Sequential(
                Linear(feedforward_channels, embed_dims),
                self.activate,
                nn.Dropout(ffn_drop),
            )
        )

        self.layers = Sequential(*layers)

        self.edge_weight = edge_weight

        self.lclc_gnn_layer = LclcSkgGCNLayer(
            embed_dims,
            embed_dims,
            edge_weight=edge_weight,
        )
        self.lcte_gnn_layer = LcteSkgGCNLayer(
            embed_dims,
            embed_dims,
            num_te_classes=num_te_classes,
            edge_weight=edge_weight,
        )

        self.downsample = nn.Linear(embed_dims * 2, embed_dims)
        self.gnn_dropout1 = nn.Dropout(ffn_drop)
        self.gnn_dropout2 = nn.Dropout(ffn_drop)

        self.dropout_layer = (
            build_dropout(dropout_layer)
            if dropout_layer
            else torch.nn.Identity()
        )
        self.add_identity = add_identity

    def forward(
        self,
        lc_query,
        te_query,
        lclc_adj,
        lcte_adj,
        te_cls_scores,
        identity=None,
    ):
        out = self.layers(lc_query)
        out = out.permute(1, 0, 2)  # [bs, N_total, D]

        lclc_features = self.lclc_gnn_layer(out, lclc_adj)
        lcte_features = self.lcte_gnn_layer(te_query, lcte_adj, te_cls_scores)

        out = torch.cat([lclc_features, lcte_features], dim=-1)
        out = self.activate(out)
        out = self.gnn_dropout1(out)
        out = self.downsample(out)
        out = self.gnn_dropout2(out)

        out = out.permute(1, 0, 2)  # [N_total, bs, D]

        if not self.add_identity:
            return self.dropout_layer(out)

        if identity is None:
            identity = lc_query

        return identity + self.dropout_layer(out)


class LclcSkgGCNLayer(nn.Module):

    def __init__(self, in_features, out_features, edge_weight=0.5):
        super().__init__()

        self.edge_weight = edge_weight

        if self.edge_weight != 0:
            self.weight_forward = nn.Parameter(
                nn.init.xavier_uniform_(torch.Tensor(in_features, out_features))
            )
            self.weight_backward = nn.Parameter(
                nn.init.xavier_uniform_(torch.Tensor(in_features, out_features))
            )

        self.weight = nn.Parameter(
            nn.init.xavier_uniform_(torch.Tensor(in_features, out_features))
        )

    def forward(self, input, adj):
        output = torch.matmul(input, self.weight)

        if self.edge_weight != 0:
            output += self.edge_weight * torch.matmul(
                adj,
                torch.matmul(input, self.weight_forward),
            )
            output += self.edge_weight * torch.matmul(
                adj.permute(0, 2, 1),
                torch.matmul(input, self.weight_backward),
            )

        return output


class LcteSkgGCNLayer(nn.Module):

    def __init__(
        self,
        in_features,
        out_features,
        num_te_classes=13,
        edge_weight=0.5,
    ):
        super().__init__()

        self.weight = nn.Parameter(
            nn.init.xavier_uniform_(
                torch.Tensor(num_te_classes, in_features, out_features)
            )
        )
        self.edge_weight = edge_weight

    def forward(self, te_query, lcte_adj, te_cls_scores):
        cls_scores = te_cls_scores.detach().sigmoid().unsqueeze(3)  # [bs, N_te, C, 1]

        te_feats = te_query.unsqueeze(2) * cls_scores  # [bs, N_te, C, D]
        te_feats = te_feats.permute(0, 2, 1, 3)  # [bs, C, N_te, D]

        support = torch.matmul(te_feats, self.weight).sum(1)  # [bs, N_te, D]

        return torch.matmul(lcte_adj * self.edge_weight, support)  # [bs, N_total, D]

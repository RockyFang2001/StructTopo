import copy

import torch
import math
import torch.nn as nn
from torch import einsum
import torch.nn.functional as F
import numpy as np
from inspect import isfunction
import torch.nn.init as init
from mmcv import ConfigDict
from mmcv.runner.base_module import BaseModule, ModuleList
from mmcv.cnn.bricks.registry import FEEDFORWARD_NETWORK
from mmcv.cnn.bricks.transformer import POSITIONAL_ENCODING
from mmcv.cnn.bricks.transformer import build_feedforward_network, build_positional_encoding
from mmdet.models import NECKS, BACKBONES
from mmdet.models.builder import build_backbone
from einops import rearrange, repeat, reduce
from einops.layers.torch import Rearrange

def exists(val):
    return val is not None

def default(val, d):
    if exists(val):
        return val
    return d() if isfunction(d) else d

def cast_tuple(val, depth = 1):
    return val if isinstance(val, tuple) else (val,) * depth

def init_zero_(layer):
    nn.init.constant_(layer.weight, 0.)
    if exists(layer.bias):
        nn.init.constant_(layer.bias, 0.)

class RelativePositionEncoder(nn.Module):
    
    def __init__(self, num_bins, d_model, max_distance=100.0):
        
        super().__init__()
        self.num_bins = num_bins
        self.max_distance = max_distance
        
        self.linear = nn.Linear(num_bins, d_model)

        
        self.register_buffer('bin_edges', torch.linspace(0, max_distance, num_bins + 1))

    def forward(self, points1, points2):
        
        
        if points1.dim() == 3:  
            batch_size, N, _ = points1.shape
            _, M, _ = points2.shape
            
            
            # points1: [batch_size, N, 1, 2], points2: [batch_size, 1, M, 2]
            p1_expanded = points1.unsqueeze(2)  # [batch_size, N, 1, 2]
            p2_expanded = points2.unsqueeze(1)  # [batch_size, 1, M, 2]
            
            
            diff = p1_expanded - p2_expanded  # [batch_size, N, M, 2]
            distances = torch.sqrt((diff ** 2).sum(dim=-1))  # [batch_size, N, M]
            
        else:  
            N, _ = points1.shape
            M, _ = points2.shape
            
            
            p1_expanded = points1.unsqueeze(1)  # [N, 1, 2]
            p2_expanded = points2.unsqueeze(0)  # [1, M, 2]
            
            
            diff = p1_expanded - p2_expanded  # [N, M, 2]
            distances = torch.sqrt((diff ** 2).sum(dim=-1))  # [N, M]
        
        
        distances = torch.clamp(distances, 0, self.max_distance)
        
        
        bin_ids = torch.bucketize(distances, self.bin_edges[:-1])
        
        bin_ids = torch.clamp(bin_ids, 0, self.num_bins - 1)
        
        
        one_hot_matrix = F.one_hot(bin_ids, num_classes=self.num_bins).to(torch.float32)

        
        rel_pos_matrix = self.linear(one_hot_matrix)
        
        return rel_pos_matrix
        
class AttentionWithPairBias(nn.Module):
    
    
    def __init__(
        self,
        c_m,           
        c_z,           
        heads = 8,     
        dim_head = 32, 
        dropout = 0.1
    ):
        super().__init__()
        
        self.c_m = c_m
        self.c_z = c_z
        self.heads = heads
        self.dim_head = dim_head
        self.scale = (dim_head) ** -0.5  # 1/√c
        
        inner_dim = dim_head * heads
        
        
        self.input_layer_norm = nn.LayerNorm(c_m)
        
        
        self.to_q = nn.Linear(c_m, inner_dim, bias=False)  # queries
        self.to_k = nn.Linear(c_m, inner_dim, bias=False)  # keys  
        self.to_v = nn.Linear(c_m, inner_dim, bias=False)  # values
        
        
        self.pair_layer_norm = nn.LayerNorm(c_z)
        self.pair_bias_proj = nn.Linear(c_z, heads, bias=False)  # LinearNoBias
        
        
        self.gating = nn.Linear(c_m, inner_dim, bias=True)  
        
        
        self.to_out = nn.Linear(inner_dim, c_m, bias=True)
        
        self.dropout = nn.Dropout(dropout)
        
        
        self._init_weights()
    
    def _init_weights(self):
        
        
        nn.init.constant_(self.gating.weight, 0.)
        nn.init.constant_(self.gating.bias, 1.)

        
        init_zero_(self.to_out)

    def forward(self, graph_repr, pair_repr, mask=None):
        
        
        
        if graph_repr.dim() == 4:  # [batch_size, s, r, c_m]
            batch_size, s, r, c_m = graph_repr.shape
            has_batch = True
        else:  # [s, r, c_m]
            s, r, c_m = graph_repr.shape
            has_batch = False
            graph_repr = graph_repr.unsqueeze(0)  # [1, s, r, c_m]
            pair_repr = pair_repr.unsqueeze(0)  # [1, r, r, c_z]
            batch_size = 1
        
        
        graph_flat = graph_repr.view(batch_size * s, r, c_m)
        
        
        m_si = self.input_layer_norm(graph_flat)  # [batch_size * s, r, c_m]
        
        
        q = self.to_q(m_si)  # [batch_size * s, r, inner_dim]
        k = self.to_k(m_si)  # [batch_size * s, r, inner_dim] 
        v = self.to_v(m_si)  # [batch_size * s, r, inner_dim]
        
        
        q = rearrange(q, 'b r (h d) -> b h r d', h=self.heads)
        k = rearrange(k, 'b r (h d) -> b h r d', h=self.heads)
        v = rearrange(v, 'b r (h d) -> b h r d', h=self.heads)
        
        
        z_ij_norm = self.pair_layer_norm(pair_repr)  # [batch_size, r, r, c_z]
        b_ij = self.pair_bias_proj(z_ij_norm)  # [batch_size, r, r, heads]
        b_ij = b_ij.permute(0, 3, 1, 2)  # [batch_size, heads, r, r]
        
        
        b_ij = b_ij.unsqueeze(1).expand(-1, s, -1, -1, -1)  # [batch_size, s, heads, r, r]
        b_ij = b_ij.contiguous().view(batch_size * s, self.heads, r, r)
        
        
        g_si = torch.sigmoid(self.gating(m_si))  # [batch_size * s, r, inner_dim]
        g_si = rearrange(g_si, 'b r (h d) -> b h r d', h=self.heads)  # [batch_size * s, heads, r, dim_head]
        
        
        
        dots = einsum('b h i d, b h j d -> b h i j', q, k)  # [batch_size * s, heads, r, r]
        
        
        dots = dots * self.scale
        
        
        
        dots = dots + b_ij  # [batch_size * s, heads, r, r]
        
        
        if mask is not None:
            if mask.dim() == 2:  # [r, r]
                mask = mask.unsqueeze(0).unsqueeze(0)  # [1, 1, r, r]
            mask_value = -torch.finfo(dots.dtype).max
            dots = dots.masked_fill(~mask, mask_value)

        # softmax_j
        a_sij = F.softmax(dots, dim=-1)  # [batch_size * s, heads, r, r]
        a_sij = self.dropout(a_sij)
        
        
        
        attn_out = einsum('b h i j, b h j d -> b h i d', a_sij, v)  # [batch_size * s, heads, r, dim_head]
        
        
        o_si = g_si * attn_out  # [batch_size * s, heads, r, dim_head]
        
        
        
        o_si_concat = rearrange(o_si, 'b h r d -> b r (h d)')  # [batch_size * s, r, inner_dim]
        
        
        m_tilde_si = self.to_out(o_si_concat)  # [batch_size * s, r, c_m]
        
        
        output = m_tilde_si.view(batch_size, s, r, c_m)  # [batch_size, s, r, c_m]
        
        
        if not has_batch:
            output = output.squeeze(0)  # [s, r, c_m]
        
        return output

class MultiLayerAttentionWithPairBias(nn.Module):
    
    
    def __init__(
        self,
        c_m,           
        c_z,           
        heads = 8,     
        dim_head = 32, 
        dropout = 0.1,
        num_layers = 6, 
        update_pair = False  
    ):
        super().__init__()
        
        self.num_layers = num_layers
        self.update_pair = update_pair
        
        
        self.attention_layers = nn.ModuleList([
            AttentionWithPairBias(
                c_m=c_m,
                c_z=c_z,
                heads=heads,
                dim_head=dim_head,
                dropout=dropout
            ) for _ in range(num_layers)
        ])
        
        
        if update_pair:
            self.pair_update_layers = nn.ModuleList([
                nn.Linear(c_z, c_z) for _ in range(num_layers - 1)
            ])
        
        
        
    def forward(self, graph_repr, pair_repr, mask=None):
        
        
        x = graph_repr  
        current_pair_repr = pair_repr  
        
        
        for layer_idx in range(self.num_layers):
            
            attention_layer = self.attention_layers[layer_idx]
            
            
            attn_output = attention_layer(x, current_pair_repr, mask)
            
            x = x + attn_output
            
            
            if self.update_pair and layer_idx < self.num_layers - 1:
                pair_update_layer = self.pair_update_layers[layer_idx]
                
                current_pair_repr = current_pair_repr + pair_update_layer(current_pair_repr)
        return x


@POSITIONAL_ENCODING.register_module()
class SineContinuousPositionalEncoding(BaseModule):
    def __init__(self, 
                 num_feats,
                 temperature=10000,
                 normalize=False,
                 range=None,
                 scale=2 * np.pi,
                 offset=0.,
                 init_cfg=None):
        super(SineContinuousPositionalEncoding, self).__init__(init_cfg)
        self.num_feats = num_feats
        self.temperature = temperature
        self.normalize = normalize
        self.range = torch.tensor(range) if range is not None else None
        self.offset = torch.tensor(offset) if offset is not None else None
        self.scale = scale
    
    def forward(self, x):
        """
        x: [B, N, D]

        return: [B, N, D * num_feats]
        """
        B, N, D = x.shape
        if self.normalize:
            x = (x - self.offset.to(x.device)) / self.range.to(x.device) * self.scale
        dim_t = torch.arange(self.num_feats, dtype=torch.float32, device=x.device)
        dim_t = self.temperature**(2 * (dim_t // 2) / self.num_feats)
        pos_x = x[..., None] / dim_t  # [B, N, D, num_feats]
        pos_x = torch.stack(
            (pos_x[:, :, :, 0::2].sin(), pos_x[:, :, :, 1::2].cos()),
            dim=3).view(B, N, D * self.num_feats)
        return pos_x
    

@NECKS.register_module()
class LightMapGraphEmbedding(BaseModule):
    """Lightweight node/edge embedding for decoder-only graph reasoning."""

    def __init__(self, dmodel=256, c_z=256, category_dim=218, num_bins=65, max_distance=100.0, **kwargs):
        super().__init__()
        self.category_dim = category_dim
        self.node_embedding = nn.Sequential(
            nn.Linear(2 + category_dim, dmodel), nn.LayerNorm(dmodel),
            nn.ReLU(inplace=True), nn.Linear(dmodel, dmodel))
        self.left_proj = nn.Linear(dmodel, c_z)
        self.right_proj = nn.Linear(dmodel, c_z)
        self.relative_position_encoder = RelativePositionEncoder(
            num_bins=num_bins, d_model=c_z, max_distance=max_distance)

    def _normalize_categories(self, onehot_cat):
        if onehot_cat.shape[-1] == self.category_dim:
            return onehot_cat
        normalized = onehot_cat.new_zeros((*onehot_cat.shape[:-1], self.category_dim))
        width = min(onehot_cat.shape[-1], self.category_dim)
        normalized[..., :width] = onehot_cat[..., :width]
        return normalized

    def forward(self, map_graph, onehot_category):
        node_feat_list, pair_repr_list = [], []
        for graph_polylines, onehot_cat in zip(map_graph, onehot_category):
            pos_mean = graph_polylines.mean(dim=1)
            node_feat = self.node_embedding(torch.cat([
                pos_mean, self._normalize_categories(onehot_cat)], dim=-1))
            left, right = self.left_proj(node_feat), self.right_proj(node_feat)
            outer = left.unsqueeze(1) + right.unsqueeze(0)
            outer = 0.5 * (outer + outer.transpose(0, 1))
            pair_repr = outer + self.relative_position_encoder(pos_mean, pos_mean)
            node_feat_list.append(node_feat)
            pair_repr_list.append(pair_repr)
        return node_feat_list, pair_repr_list

@NECKS.register_module()
class MapGraphTransformer(BaseModule):

    def __init__(self,
                 input_dim=30,
                 pair_input_dim=30,
                 dmodel=256,
                 c_z=256,
                 num_bins=65,
                 max_distance=100.0,
                 heads=8,
                 dim_head=32,
                 dropout=0.1,
                 num_layers=6,
                 batch_first=False,
                 update_pair=False,
                 pos_encoder=None,
                 **kwargs):

        super(MapGraphTransformer, self).__init__(**kwargs)
        self.c_z = c_z
        self.c_m = dmodel

        if pos_encoder is not None:
            self.use_positional_encoding = True
            self.pos_encoder = build_positional_encoding(pos_encoder)
        else:
            self.use_positional_encoding = False

        self.relative_position_encoder = RelativePositionEncoder(
            num_bins=num_bins,
            d_model=c_z,
            max_distance=max_distance)

        self.left_proj     = nn.Linear(pair_input_dim, c_z)
        self.right_proj    = nn.Linear(pair_input_dim, c_z)
        self.map_embedding = nn.Linear(input_dim, dmodel)

        self.linear_proj = nn.Sequential(
            nn.Linear(dmodel, 4 * dmodel),
            nn.ReLU(),
            nn.Linear(4 * dmodel, dmodel),
        )

        self.graph_attention = MultiLayerAttentionWithPairBias(
            c_m=dmodel,
            c_z=c_z,
            heads=heads,
            dim_head=dim_head,
            dropout=dropout,
            num_layers=num_layers,
            update_pair=update_pair)

        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def generate_pair_representation(self, node_feat, positions):
        """
        node_feat : [N, D]
        positions : [N, 2]
        Returns   : [N, N, c_z]
        """
        rel_pos = self.relative_position_encoder(positions, positions)  # [N, N, c_z]
        left    = self.left_proj(node_feat)                             # [N, c_z]
        right   = self.right_proj(node_feat)                            # [N, c_z]
        outer   = left.unsqueeze(1) + right.unsqueeze(0)               # [N, N, c_z]
        outer   = 0.5 * (outer + outer.transpose(0, 1))
        return rel_pos + outer                                          # [N, N, c_z]

    def forward(self, map_graph, onehot_category):
        """
        map_graph       : list[Tensor([N, P, 2])]
        onehot_category : list[Tensor([N, C])]

        Returns
        -------
        node_feats : [bs, N, dmodel]
        pair_reprs : [bs, N, N, c_z]
        """
        node_feat_list = []
        pair_repr_list = []

        for graph_polylines, onehot_cat in zip(map_graph, onehot_category):
            pos_mean = graph_polylines.mean(dim=1)              # [N, 2]

            if self.use_positional_encoding:
                graph_polylines = self.pos_encoder(graph_polylines)

            N, P, pdim = graph_polylines.shape
            flat = graph_polylines.view(N, P * pdim)

            if onehot_cat.shape[1] > 0:
                flat = torch.cat([flat, onehot_cat], dim=-1)   # [N, input_dim]

            # Step 1: node embedding
            node_feat = self.map_embedding(flat)                # [N, dmodel]
            node_feat = self.linear_proj(node_feat)             # [N, dmodel]

            # Step 2: pair representation
            pair_repr = self.generate_pair_representation(
                node_feat, pos_mean)                            # [N, N, c_z]

            
            
            node_4d  = node_feat.unsqueeze(0).unsqueeze(0)     # [1, 1, N, dmodel]
            pair_3d  = pair_repr.unsqueeze(0)                   # [1, N, N, c_z]
            out_4d   = self.graph_attention(node_4d, pair_3d)  # [1, 1, N, dmodel]
            node_feat = out_4d.squeeze(0).squeeze(0)            # [N, dmodel]

            node_feat_list.append(node_feat)
            pair_repr_list.append(pair_repr)

        return node_feat_list, pair_repr_list

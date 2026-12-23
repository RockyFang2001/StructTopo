import torch
from torch import nn


class FinalMapEdge(nn.Module):
    """Read selected pair features into the final ordered lane relation logits."""
    def __init__(self, width, hidden=64):
        super().__init__()
        self.edge = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, hidden))
        self.node = nn.LayerNorm(width)
        self.src = nn.Linear(width, hidden, bias=False)
        self.dst = nn.Linear(width, hidden, bias=False)
        self.readout = nn.Linear(hidden, 1, bias=False)
        nn.init.zeros_(self.readout.weight)
        self.audit = None

    @staticmethod
    def assignment(x, points, valid, align):
        # Nearest sampled SD point; route source ends and target starts separately.
        b, k, p, _ = points.shape
        t = points.reshape(b, k*p, 2)
        sq = (x*x).sum(-1, keepdim=True) + (t*t).sum(-1).unsqueeze(1)
        sq = sq - 2.0 * torch.bmm(x, t.transpose(1, 2))
        d2 = sq.reshape(b, x.size(1), k, p).amin(-1).clamp(0., 1600.)
        a = (2.0*align - d2/50.).masked_fill(~valid[:, None, :], -1.e4)
        return torch.softmax(a, -1) * valid[:, None, :].to(a.dtype)

    def forward(self, nodes, pairs, pos, valid, align, coord):
        b, k, _ = nodes.shape
        n = coord.shape[1]
        assert n == align.size(1) + k and pos is not None
        points = pos.detach().reshape(b, k, -1, 2)
        valid = valid & (points.abs().sum((-1,-2)) > 1.e-6)
        mask = valid[:, :, None] & valid[:, None, :]
        mask = mask & (~torch.eye(k, device=nodes.device, dtype=torch.float32).bool()[None])
        v = self.node(nodes)
        e = self.edge(pairs) + self.src(v)[:, :, None, :] + self.dst(v)[:, None, :, :]
        rel = self.readout(torch.relu(e)).squeeze(-1) * mask.to(e.dtype)
        xy = coord.detach()[..., :2]
        extra = torch.eye(k, dtype=align.dtype, device=align.device)[None] * valid[:, :, None].to(align.dtype)
        align = torch.cat((align, extra), 1)
        src = self.assignment(xy[:, :, -1], points, valid, align)
        dst = self.assignment(xy[:, :, 0], points, valid, align)
        delta = torch.bmm(torch.bmm(src, rel), dst.transpose(1, 2))
        delta = delta * (1.0 - torch.eye(n, device=delta.device, dtype=delta.dtype)[None])
        if self.audit is not None:
            self.audit['map_edges'] = int(mask.sum().item())
            self.audit['lane_delta_max'] = float(delta[:, :n-k, :n-k].detach().abs().max().item())
        return delta

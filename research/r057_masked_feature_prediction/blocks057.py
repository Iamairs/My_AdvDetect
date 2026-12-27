"""Single-step masked representation prediction using a fixed ResNet18 target."""
import math

import torch
from torch import nn

from base057 import M, P, check

GRID = M["feature"]
C = M["channels"]
SIDE = M["image"] // M["block"]
B = GRID // SIDE
K = SIDE**2
check(M["image"] % M["block"] == GRID % SIDE == 0, "non-overlapping tiling")


def layout(device="cpu"):
    coord = torch.arange(GRID, device=device)
    tiles = (coord[:, None] // B) * SIDE + (coord[None, :] // B)
    flag = torch.arange(K, device=device)[:, None] == tiles.flatten()
    hidden = flag.nonzero()[:, 1].view(K, -1)
    visible = (~flag).nonzero()[:, 1].view(K, -1)
    pixels = flag.view(K, GRID, GRID)
    for axis in (1, 2):
        pixels = pixels.repeat_interleave(M["image"] // GRID, axis)
    return hidden, visible, pixels[:, None]


def tokens(h):
    return h.flatten(2).transpose(1, 2)


def pick(values, indices):
    return values.gather(1, indices[:, :, None].expand(-1, -1, values.shape[2]))


def substitute(full, idx, y):
    z = tokens(full).scatter(1, idx[:, :, None].expand_as(y), y)
    return z.transpose(1, 2).reshape_as(full).contiguous()


def prefix(net, images):
    m = net.backbone
    a = m.maxpool(m.relu(m.bn1(m.conv1(net.normalize(images)))))
    return m.layer2(m.layer1(a))


def suffix(net, h):
    m = net.backbone
    return m.fc(m.avgpool(m.layer4(m.layer3(h))).flatten(1))


def full_pass(net, x):
    z, maps = net.forward_with_stages(x)
    h = maps[1]
    check(h.shape[1:] == (C, GRID, GRID), "Layer2")
    pooled = [m.mean((2, 3)) for m in maps]
    return h, z, torch.cat(pooled[:3], 1), pooled[-1]


def views(net, x, chunk):
    """Re-encode the occluded pixels. Never extract context from the unmasked feature map."""
    hidden, visible, pixels = layout(x.device)
    index = torch.arange(len(x) * K, device=x.device)
    for j in index.split(chunk):
        row, tile = j // K, j % K
        obs = x[row].masked_fill(pixels[tile], float(M["fill"]))
        h = prefix(net, obs)
        yield row, tile, hidden[tile], pick(tokens(h), visible[tile]), h


class CrossBlock(nn.Module):
    """Target queries cross-attend only to the visible positions. Each head learns spatial offsets."""
    def __init__(self, width, heads, expansion):
        super().__init__()
        check(width % heads == 0, "attention width")
        self.heads = heads
        self.pre = nn.LayerNorm(width)
        self.q = nn.Linear(width, width)
        self.kv = nn.Linear(width, 2 * width)
        self.out = nn.Linear(width, width)
        self.mix = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, width * expansion),
                                 nn.GELU(), nn.Linear(width * expansion, width))
        axis = torch.arange(1 - GRID, GRID).float()
        dist = torch.sqrt(axis[:, None].square() + axis[None, :].square())
        self.bias = nn.Parameter(-dist.repeat(heads, 1, 1).flatten(1))

    def forward(self, query, context, offsets):
        n, length, width = query.shape

        def split(x):
            return x.view(n, -1, self.heads, width // self.heads).transpose(1, 2)

        q = split(self.q(self.pre(query)))
        k, v = map(split, self.kv(context).chunk(2, dim=-1))
        logits = (q @ k.transpose(-1, -2)) / math.sqrt(q.shape[-1])
        weights = (logits + self.bias[:, offsets].transpose(0, 1)).softmax(-1)
        q = query + self.out((weights @ v).transpose(1, 2).reshape(n, length, width))
        return q + self.mix(q)


class Predictor(nn.Module):
    """Use the clean training mean at each site as an explicit context-free comparator."""
    def __init__(self, mean, scale, cfg=None):
        super().__init__()
        cfg = P["predictor"] if cfg is None else cfg
        hidden, visible, _ = layout()
        dy = (hidden // GRID)[:, :, None] - (visible // GRID)[:, None, :]
        dx = (hidden % GRID)[:, :, None] - (visible % GRID)[:, None, :]
        offsets = (dy + GRID - 1) * (2 * GRID - 1) + dx + GRID - 1
        self.register_buffer("hidden", hidden, persistent=False)
        self.register_buffer("visible", visible, persistent=False)
        self.register_buffer("offsets", offsets, persistent=False)
        self.register_buffer("mean", mean)
        self.register_buffer("scale", scale)
        width = cfg["width"]
        self.project = nn.Linear(C, width)
        self.position = nn.Parameter(torch.randn(GRID**2, width) * 0.02)
        self.query = nn.Parameter(torch.randn(B**2, width) * 0.02)
        self.blocks = nn.ModuleList(CrossBlock(width, cfg["heads"], cfg["expansion"])
                                    for _ in range(cfg["depth"]))
        self.output = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, C))

    def forward(self, features, tile):
        target, visible = self.hidden[tile], self.visible[tile]
        context = self.project((features - self.mean[visible]) / self.scale) + self.position[visible]
        q = self.query + self.position[target]
        offsets = self.offsets[tile]
        for block in self.blocks:
            q = block(q, context, offsets)
        # Fit unbounded residuals. At inference, project to the nonnegative post-ReLU range.
        return self.mean[target] + self.scale * self.output(q)

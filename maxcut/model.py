"""Trained networks that place a graph's nodes one at a time: message passing, or a transformer."""
import math

import torch
from torch import nn

NODE_INPUTS = 7
GRAPH_SIZE = 24
KINDS = ("gnn", "graph_transformer", "plain_transformer")


def node_inputs(A, mask, sides, step):
    """Per-node inputs at one placement step. Nodes before step have their side in sides."""
    index = torch.arange(A.shape[1], dtype=A.dtype)[None, :].expand(A.shape[0], -1)
    placed = (index < step[:, None]).to(A.dtype) * mask
    current = (index == step[:, None]).to(A.dtype) * mask
    n = mask.sum(1, keepdim=True)
    return torch.stack([
        A.sum(2) / 10, index / 24, (index / n) * mask, n.expand(-1, A.shape[1]) / 24,
        placed, sides * placed, current,
    ], dim=2) * mask[:, :, None]


class Layer(nn.Module):
    def __init__(self, units):
        super().__init__()
        self.mix = nn.Linear(4 * units, units)
        self.hidden = nn.Linear(units, units)

    def forward(self, h, A, mask, hook=None, name=None):
        summed = A @ h
        counts = mask.sum(1, keepdim=True)[:, :, None]
        pooled = (h * mask[:, :, None]).sum(1, keepdim=True) / counts
        largest = (h - (1 - mask[:, :, None]) * 1e6).max(1, keepdim=True).values
        joined = torch.cat([h, summed / 4, pooled.expand_as(h), largest.expand_as(h)], dim=2)
        out = h + self.hidden(torch.relu(self.mix(joined)))
        out = out * mask[:, :, None]
        return hook(name, out) if hook else out


class TransformerLayer(nn.Module):
    """Self-attention over all nodes. With edge_bias, each head also learns how much to favor neighbors."""

    def __init__(self, units, heads, edge_bias):
        super().__init__()
        self.heads = heads
        self.attend = nn.Linear(units, 3 * units)
        self.out = nn.Linear(units, units)
        self.first_norm = nn.LayerNorm(units)
        self.second_norm = nn.LayerNorm(units)
        self.forward_net = nn.Sequential(nn.Linear(units, 2 * units), nn.ReLU(), nn.Linear(2 * units, units))
        self.edge_bias = nn.Parameter(torch.zeros(heads)) if edge_bias else None

    def forward(self, h, A, mask, hook=None, name=None):
        batch, nodes, units = h.shape
        query, key, value = self.attend(self.first_norm(h)).chunk(3, dim=2)
        split = lambda x: x.view(batch, nodes, self.heads, units // self.heads).transpose(1, 2)
        query, key, value = split(query), split(key), split(value)
        scores = query @ key.transpose(2, 3) / math.sqrt(units // self.heads)
        if self.edge_bias is not None:
            scores = scores + self.edge_bias[None, :, None, None] * A[:, None]
        scores = scores.masked_fill(mask[:, None, None] == 0, -1e9)
        mixed = (torch.softmax(scores, dim=3) @ value).transpose(1, 2).reshape(batch, nodes, units)
        out = h + self.out(mixed)
        out = out + self.forward_net(self.second_norm(out))
        out = out * mask[:, :, None]
        return hook(name, out) if hook else out


class Solver(nn.Module):
    def __init__(self, units=64, depth=6, kind="gnn", heads=4):
        super().__init__()
        if kind not in KINDS:
            raise ValueError(f"unknown kind {kind}")
        self.units, self.depth, self.kind = units, depth, kind
        # A plain transformer has no edge input of its own, so each token also carries its
        # adjacency row and its own index, from which attention can learn to find neighbors.
        self.embed = nn.Linear(NODE_INPUTS + (2 * GRAPH_SIZE if kind == "plain_transformer" else 0), units)
        if kind == "gnn":
            self.layers = nn.ModuleList(Layer(units) for _ in range(depth))
        else:
            self.layers = nn.ModuleList(TransformerLayer(units, heads, kind == "graph_transformer") for _ in range(depth))
        self.head = nn.Sequential(nn.Linear(units, units), nn.ReLU(), nn.Linear(units, 1))
        self.auxiliary = nn.Linear(units, 1)

    def step_logits(self, A, mask, sides, step, hook=None, with_auxiliary=False):
        """The logit of side +1 for each graph's current node.

        with_auxiliary also returns a graph-level logit, used only as a training signal
        that the rare structure is present. Solving never reads it.
        """
        inputs = node_inputs(A, mask, sides, step)
        if self.kind == "plain_transformer":
            own_index = torch.eye(A.shape[1], dtype=A.dtype)[None].expand(A.shape[0], -1, -1)
            inputs = torch.cat([inputs, A, own_index], dim=2)
        h = self.embed(inputs) * mask[:, :, None]
        for i, layer in enumerate(self.layers):
            h = layer(h, A, mask, hook, f"layer{i + 1}")
        current = h[torch.arange(A.shape[0]), step]
        logits = self.head(current)[:, 0]
        if with_auxiliary:
            return logits, self.auxiliary((h - (1 - mask[:, :, None]) * 1e6).max(1).values)[:, 0]
        return logits

    @torch.no_grad()
    def solve(self, A, mask, hook=None):
        """Place every node in index order. Node 0 goes on +1 by convention."""
        sides = torch.zeros(A.shape[:2], dtype=A.dtype)
        sides[:, 0] = 1
        counts = mask.sum(1).long()
        for t in range(1, A.shape[1]):
            step = torch.full((A.shape[0],), t)
            logits = self.step_logits(A, mask, sides, step, hook)
            placed = torch.where(logits >= 0, 1.0, -1.0)
            sides[:, t] = torch.where(t < counts, placed, torch.zeros_like(placed))
        return sides


def batch_graphs(graphs, size=24):
    """Pad adjacency matrices into one batch, with a mask of real nodes."""
    A = torch.zeros((len(graphs), size, size))
    mask = torch.zeros((len(graphs), size))
    for i, graph in enumerate(graphs):
        n = graph.shape[0]
        A[i, :n, :n] = torch.as_tensor(graph, dtype=A.dtype)
        mask[i, :n] = 1
    return A, mask

"""比较固定深度、共享权重和动态深度的参数量与实际 token 更新数。"""
import copy

import torch
from torch import nn


class Block(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.ff = nn.Sequential(nn.Linear(width, 2 * width), nn.GELU(), nn.Linear(2 * width, width))

    def forward(self, x):
        return x + self.ff(x)


def parameter_count(layer):
    return sum(p.numel() for p in layer.parameters())


def recurse(layer, inputs, depths):
    state = inputs.clone()
    updates = 0
    for iteration in range(depths.max().item()):
        active = depths > iteration
        state[active] = layer(state[active])
        updates += active.sum().item()
    return state, updates


@torch.no_grad()
def main():
    torch.manual_seed(15)
    block = Block(4)
    untied = nn.Sequential(*[copy.deepcopy(block) for _ in range(3)])
    x = torch.randn(6, 4)
    fixed, fixed_work = recurse(block, x, torch.full((6,), 3))
    depths = torch.tensor([1, 3, 2, 1, 3, 2])
    dynamic, dynamic_work = recurse(block, x, depths)
    assert torch.allclose(untied(x), fixed)
    assert torch.allclose(dynamic[depths == 3], fixed[depths == 3])
    assert torch.allclose(dynamic[depths == 1], block(x[depths == 1]))
    print(f"独立参数={parameter_count(untied)}，共享参数={parameter_count(block)}")
    print(f"固定更新={fixed_work}，动态更新={dynamic_work}，平均深度={dynamic_work / len(x):.1f}")
    print(f"占固定更新的 {dynamic_work / fixed_work:.1%}")
    assert parameter_count(untied) == 3 * parameter_count(block)


if __name__ == "__main__":
    main()

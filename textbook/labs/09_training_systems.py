"""CPU 上验证重计算和梯度归约；可用 torchrun 启动双进程 Gloo。"""
import argparse

import torch
import torch.distributed as dist
from torch import nn
from torch.nn.parallel import DistributedDataParallel
from torch.utils.checkpoint import checkpoint


def local_loss(model, values):
    # 每个目标平方误差之和，保留真实 token 数到归约阶段。
    x = torch.tensor(values).reshape(-1, 1)
    return (model(x) - 2 * x).square().sum()


def linear():
    model = nn.Linear(1, 1, bias=False)
    with torch.no_grad():
        model.weight.fill_(1)
    return model


SHARDS = [[1.0], [2.0, 3.0, 4.0]]


def gradient_demo(distributed):
    total = sum(map(len, SHARDS))
    baseline = linear()
    (sum(local_loss(baseline, shard) for shard in SHARDS) / total).backward()
    if distributed:
        dist.init_process_group("gloo")
        try:
            if dist.get_world_size() != len(SHARDS):
                raise ValueError("请用两个进程运行本例")
            model = DistributedDataParallel(linear())
            values = SHARDS[dist.get_rank()]
            count = torch.tensor(len(values))
            dist.all_reduce(count)
            # DDP 在各进程间平均梯度，因此将局部总和乘 world_size。
            (local_loss(model, values) * dist.get_world_size() / count).backward()
            torch.testing.assert_close(model.module.weight.grad, baseline.weight.grad)
            if dist.get_rank() == 0:
                print(f"Gloo 双进程梯度 {model.module.weight.grad.item():.2f}")
        finally:
            dist.destroy_process_group()
    else:
        model = linear()
        for shard in SHARDS:
            (local_loss(model, shard) / total).backward()
        torch.testing.assert_close(model.weight.grad, baseline.weight.grad)
        wrong = linear()
        for shard in SHARDS:
            (local_loss(wrong, shard) / len(shard) / len(SHARDS)).backward()
        print(f"有效 token 加权梯度 {model.weight.grad.item():.2f}，两组等权 {wrong.weight.grad.item():.2f}")


def recomputation_demo():
    x = torch.tensor([0.2, 0.8], requires_grad=True)
    results = []
    for recompute in (False, True):
        calls = 0

        def block(value):
            nonlocal calls
            calls += 1
            return value.sin().exp()

        x.grad = None
        y = checkpoint(block, x, use_reentrant=False) if recompute else block(x)
        y.sum().backward()
        results.append((calls, x.grad.clone()))
    torch.testing.assert_close(results[0][1], results[1][1])
    assert results[1][0] > results[0][0]
    print(f"普通前向调用 {results[0][0]} 次，启用重计算后 {results[1][0]} 次，梯度相同")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ddp", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    gradient_demo(args.ddp)
    if not args.ddp:
        recomputation_demo()
        low = (torch.tensor(2048.0, dtype=torch.float16) + 0.5).item()
        assert low == 2048.0
        print(f"FP16 存储的 2048 + 0.5 为 {low:.1f}，FP32 为 {2048.0 + 0.5}")
        params, workers = 1_000_000_000, 4
        costs = [16, 4 + 12 / workers, 2 + 14 / workers, 16 / workers]
        print("四卡每卡静态模型状态（十进制 GB），DDP / ZeRO 1 / 2 / 3：",
              [params * cost / 1e9 for cost in costs])


if __name__ == "__main__":
    main()

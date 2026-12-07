"""用同一个 2×2 分类器核对手算梯度、自动求导和中心差分。"""
from math import log
import torch
from torch.nn import functional as F


def loss_at(inputs, weight, targets):
    return F.cross_entropy(inputs @ weight, targets, reduction="mean")


def numerical_gradient(inputs, weight, targets, step=1e-5):
    gradient = torch.empty_like(weight)
    for row in range(weight.shape[0]):
        for col in range(weight.shape[1]):
            direction = torch.zeros_like(weight)
            direction[row, col] = step
            plus = loss_at(inputs, weight + direction, targets)
            minus = loss_at(inputs, weight - direction, targets)
            gradient[row, col] = (plus - minus) / (2 * step)
    return gradient


def main():
    torch.set_num_threads(1)
    torch.set_printoptions(precision=5, sci_mode=False)
    x = torch.tensor([[1., 2.], [0., 1.]], dtype=torch.float64)
    weight = torch.tensor([[log(3), 0.], [0., 0.]], dtype=x.dtype, requires_grad=True)
    target = torch.tensor([0, 1])
    loss = loss_at(x, weight, target)
    loss.backward()

    with torch.no_grad():
        prob = (x @ weight).softmax(dim=-1)
        grad_logits = (prob - F.one_hot(target, 2)) / len(target)
        by_chain_rule = x.T @ grad_logits
        by_difference = numerical_gradient(x, weight, target)
        torch.testing.assert_close(weight.grad, by_chain_rule, atol=1e-12, rtol=0)
        torch.testing.assert_close(weight.grad, by_difference, atol=1e-9, rtol=0)
        print("类别概率", prob, "均值损失", round(loss.item(), 6))
        print("手算 dW", by_chain_rule)
        print("autograd dW", weight.grad)
        print("中心差分 dW", by_difference)
        print(f"中心差分与 autograd 的最大误差 {(by_difference - weight.grad).abs().max():.2e}")

        # 两行向量各自独立归一化。两种方法使用同一 epsilon，均不含可学习仿射参数。
        eps = 1e-5
        rms = x * torch.rsqrt(x.square().mean(dim=-1, keepdim=True) + eps)
        layer = F.layer_norm(x, (x.shape[-1],), eps=eps)
        centered = x - x.mean(dim=-1, keepdim=True)
        manual_layer = centered * torch.rsqrt(centered.square().mean(dim=-1, keepdim=True) + eps)
        torch.testing.assert_close(manual_layer, layer)
        print("第一行 RMSNorm", rms[0], "LayerNorm", layer[0])


if __name__ == "__main__":
    main()

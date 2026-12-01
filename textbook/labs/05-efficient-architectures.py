"""用数值等价性检验分块注意力、MLA 矩阵吸收、MoE 路由与 MTP 标签。"""
from math import sqrt
import torch
from torch.nn import functional as F


def tiled_attention(q, k, v, tile=3):
    # 单条 query 对一段可见历史的注意力。每次只展开这个 tile 的 scores。
    maximum, denominator = q.new_tensor(-torch.inf), q.new_tensor(0.)
    numerator = torch.zeros_like(v[0])
    for keys, values in zip(k.split(tile), v.split(tile)):
        scores = keys @ q / sqrt(q.numel())
        new_max = torch.maximum(maximum, scores.max())
        rescale = (maximum - new_max).exp()
        weights = (scores - new_max).exp()
        denominator = denominator * rescale + weights.sum()
        numerator = numerator * rescale + weights @ values
        maximum = new_max
    return numerator / denominator


def mla_check():
    time, rank, dim, rope_dim = 7, 3, 4, 2
    latent = torch.randn(time, rank)
    w_key, w_value = torch.randn(2, rank, dim)
    q, q_pos = torch.randn(dim), torch.randn(rope_dim)
    k_pos = torch.randn(time, rope_dim)  # 已进行位置旋转的分量
    scale = sqrt(dim + rope_dim)
    keys, values = latent @ w_key, latent @ w_value
    expanded = ((keys @ q + k_pos @ q_pos) / scale).softmax(0) @ values
    weights = ((latent @ (w_key @ q) + k_pos @ q_pos) / scale).softmax(0)
    absorbed = (weights @ latent) @ w_value
    torch.testing.assert_close(expanded, absorbed)
    return (expanded - absorbed).abs().max().item()


def moe_check():
    inputs = torch.tensor([[1., 2.], [3., 1.], [2., 4.]])
    router = torch.tensor([[3., 1., 0.], [0., 2., 5.], [2., 3., 0.]])
    gates, experts = router.topk(2, dim=-1)
    gates = gates.softmax(-1)
    matrices = torch.randn(3, 2, 2)
    result = torch.zeros_like(inputs)
    for expert, matrix in enumerate(matrices):
        rows, slots = (experts == expert).nonzero(as_tuple=True)
        result.index_add_(0, rows, (inputs[rows] @ matrix) * gates[rows, slots, None])
    all_outputs = torch.einsum("td,edh->teh", inputs, matrices)
    full_gates = torch.zeros_like(router).scatter(1, experts, gates)
    torch.testing.assert_close(result, (full_gates[..., None] * all_outputs).sum(1))
    return torch.bincount(experts.flatten(), minlength=len(matrices)).tolist()


def mtp_check():
    ids = torch.tensor([0, 1, 2, 3, 0])
    losses = []
    for distance in (1, 2):
        # 每个深度使用独立随机 logits；验证训练样本的标签对齐。
        logits = torch.randn(len(ids), 4)
        targets = ids[distance:]
        valid_logits = logits[:-distance]
        term = F.cross_entropy(valid_logits, targets)
        manual = -valid_logits.log_softmax(-1).gather(1, targets[:, None]).mean()
        torch.testing.assert_close(term, manual)
        losses.append(term)
        print("预测距离", distance, "监督目标", targets.tolist())
    return torch.stack(losses).mean().item()


def main():
    torch.manual_seed(12)
    torch.set_num_threads(1)
    q = torch.randn(4)
    k, v = torch.randn(2, 7, 4)
    full = (k @ q / sqrt(q.numel())).softmax(0) @ v
    tiled = tiled_attention(q, k, v)
    torch.testing.assert_close(tiled, full)
    print(f"分块注意力最大误差 {(tiled - full).abs().max().item():.2e}")
    print(f"MLA 矩阵吸收最大误差 {mla_check():.2e}")
    print("MoE 各专家接收次数", moe_check())
    print(f"两种预测距离的平均损失 {mtp_check():.3f}")


if __name__ == "__main__":
    main()

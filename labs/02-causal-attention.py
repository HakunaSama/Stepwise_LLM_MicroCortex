"""手算注意力，比较 GQA 与逐头参考实现，再注入未来扰动。"""
from math import sqrt
import torch


def grouped_attention(q, k, v):
    query_heads, kv_heads = q.shape[1], k.shape[1]
    assert query_heads % kv_heads == 0
    group_size = query_heads // kv_heads
    k = k.repeat_interleave(group_size, dim=1)
    v = v.repeat_interleave(group_size, dim=1)
    scores = q @ k.transpose(-1, -2) / sqrt(q.shape[-1])
    allowed = torch.ones(scores.shape[-2:], dtype=torch.bool, device=q.device).tril()
    weights = scores.masked_fill(~allowed, -torch.inf).softmax(dim=-1)
    return weights @ v, weights


def main():
    torch.manual_seed(8)
    torch.set_num_threads(1)
    q = torch.ones(1, 1, 2, 1)
    k = torch.tensor([0., 1.]).view_as(q)
    v = torch.tensor([2., 8.]).view_as(q)
    out, weights = grouped_attention(q, k, v)
    print("二位置权重", weights.flatten(0, 1)[0].tolist(), "输出", out.flatten().tolist())

    q = torch.randn(2, 4, 6, 8)  # [batch, query head, time, head dimension]
    k = torch.randn(2, 2, 6, 8)
    v = torch.randn_like(k)
    out, weights = grouped_attention(q, k, v)
    reference = []
    for h in range(q.shape[1]):
        group = h // (q.shape[1] // k.shape[1])
        reference.append(torch.nn.functional.scaled_dot_product_attention(
            q[:, h:h+1], k[:, group:group+1], v[:, group:group+1], is_causal=True))
    torch.testing.assert_close(out, torch.cat(reference, dim=1))
    torch.testing.assert_close(weights.sum(-1), torch.ones_like(weights[..., 0]))
    assert torch.count_nonzero(weights.triu(diagonal=1)) == 0

    changed = v.clone()
    changed[:, :, -1] += 100
    perturbed, _ = grouped_attention(q, k, changed)
    torch.testing.assert_close(out[:, :, :-1], perturbed[:, :, :-1])
    print("输出形状", list(out.shape), "未来扰动对先前位置的最大影响",
          (out[:, :, :-1] - perturbed[:, :, :-1]).abs().max().item())


if __name__ == "__main__":
    main()

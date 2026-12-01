"""比较整段、逐词和分块的 RoPE 注意力，显式处理缓存偏移。"""
from math import sqrt
import torch


def rotate(x, positions):
    dim = x.shape[-1]
    assert dim % 2 == 0
    omega = 10000 ** (-torch.arange(0, dim, 2, dtype=x.dtype) / dim)
    angles = positions[:, None] * omega
    even, odd = x[..., ::2], x[..., 1::2]
    real = even * angles.cos() - odd * angles.sin()
    imag = even * angles.sin() + odd * angles.cos()
    return torch.stack((real, imag), dim=-1).flatten(-2)


def append_chunk(q, k, v, cache=None, reset_positions=False):
    past = 0 if cache is None else cache[0].shape[-2]
    times = torch.arange(past, past + q.shape[-2])
    positions = times - past if reset_positions else times
    q, k = rotate(q, positions), rotate(k, positions)
    if cache is not None:
        k = torch.cat((cache[0], k), dim=-2)
        v = torch.cat((cache[1], v), dim=-2)
    scores = q @ k.transpose(-1, -2) / sqrt(q.shape[-1])
    allowed = torch.arange(k.shape[-2]) <= times[:, None]
    weights = scores.masked_fill(~allowed, -torch.inf).softmax(dim=-1)
    return weights @ v, (k, v)


def main():
    torch.manual_seed(13)
    torch.set_num_threads(1)
    q, k, v = torch.randn(3, 1, 2, 7, 8, dtype=torch.float64)
    full, _ = append_chunk(q, k, v)
    for sizes in ([1] * 7, [3, 2, 2]):
        start, cache, outputs = 0, None, []
        for size in sizes:
            piece = slice(start, start + size)
            out, cache = append_chunk(q[:, :, piece], k[:, :, piece], v[:, :, piece], cache)
            outputs.append(out)
            start += size
        decoded = torch.cat(outputs, dim=-2)
        torch.testing.assert_close(full, decoded)
        print("分块", sizes, "最大误差", (full - decoded).abs().max().item())
    a, b = q[0, 0, :1], k[0, 0, :1]
    def dot_at(m, n):
        return (rotate(a, torch.tensor([m])) * rotate(b, torch.tensor([n]))).sum()
    torch.testing.assert_close(dot_at(2, 5), dot_at(12, 15))

    _, prefix = append_chunk(q[:, :, :4], k[:, :, :4], v[:, :, :4])
    wrong, _ = append_chunk(q[:, :, 4:], k[:, :, 4:], v[:, :, 4:], prefix, True)
    error = (wrong - full[:, :, 4:]).abs().max().item()
    assert error > 0.01
    print(f"故意将后段位置重置为零，最大误差 {error:.3f}")


if __name__ == "__main__":
    main()

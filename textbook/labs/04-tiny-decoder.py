"""用单层因果 Transformer 学习延迟复制，检查未见组合的生成结果。"""
from math import sqrt
import torch
from torch import nn
from torch.nn import functional as F


VOCAB = ["起", "隔", "问", "终", "红", "橙", "黄", "绿", "蓝", "紫"]


def samples():
    train, valid = [], []
    colors = range(4, len(VOCAB))
    for first in colors:
        for second in colors:
            # 每个颜色分别在训练和验证两种角色中均有出现。划分先于训练。
            split = valid if (second - first) % len(colors) == 1 else train
            split.append([0, first, 1, second, 2, first, 3])
    return torch.tensor(train), torch.tensor(valid)


class TinyDecoder(nn.Module):
    def __init__(self, width=32, heads=4, context=7):
        super().__init__()
        self.heads = heads
        self.token = nn.Embedding(len(VOCAB), width)
        self.position = nn.Embedding(context, width)
        self.norm_att = nn.LayerNorm(width)
        self.qkv = nn.Linear(width, 3 * width)
        self.out = nn.Linear(width, width)
        self.norm_ff = nn.LayerNorm(width)
        self.ff = nn.Sequential(nn.Linear(width, 2 * width), nn.GELU(), nn.Linear(2 * width, width))
        self.final = nn.LayerNorm(width)
        self.lm_head = nn.Linear(width, len(VOCAB), bias=False)

    def forward(self, ids):
        batch, time = ids.shape
        x = self.token(ids) + self.position(torch.arange(time, device=ids.device))
        head_dim = x.shape[-1] // self.heads
        projected = self.qkv(self.norm_att(x))
        q, k, v = [part.reshape(batch, time, self.heads, head_dim).transpose(1, 2)
                   for part in projected.chunk(3, dim=-1)]
        scores = q @ k.transpose(-1, -2) / sqrt(head_dim)
        future = torch.ones(time, time, dtype=torch.bool, device=ids.device).triu(1)
        attention = scores.masked_fill(future, -torch.inf).softmax(-1) @ v
        x = x + self.out(attention.transpose(1, 2).reshape(batch, time, -1))
        x = x + self.ff(self.norm_ff(x))
        return self.lm_head(self.final(x))


def next_token_loss(model, sequences):
    logits = model(sequences[:, :-1])
    return F.cross_entropy(logits.flatten(0, 1), sequences[:, 1:].reshape(-1))


@torch.no_grad()
def generate(model, prompt, count):
    ids = prompt.clone()
    for _ in range(count):
        predicted = model(ids)[:, -1].argmax(dim=-1, keepdim=True)
        ids = torch.cat((ids, predicted), dim=1)
    return ids


def main():
    torch.manual_seed(42)
    torch.set_num_threads(1)
    train, valid = samples()
    model = TinyDecoder()
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.006)
    initial = next_token_loss(model, train).item()
    for _ in range(160):
        optimizer.zero_grad(set_to_none=True)
        loss = next_token_loss(model, train)
        loss.backward()
        optimizer.step()
    model.eval()
    with torch.no_grad():
        final = next_token_loss(model, train).item()
        held_out = next_token_loss(model, valid).item()
        generated = generate(model, valid[:, :5], 2)
        correct = (generated[:, 5:] == valid[:, 5:]).all(dim=1).sum().item()
    print(f"训练损失 {initial:.3f} -> {final:.3f}，验证损失 {held_out:.3f}")
    print(f"未见颜色组合的后缀正确数 {correct}/{len(valid)}")
    print("示例", "".join(VOCAB[i] for i in generated[0]))
    assert final < initial and correct == len(valid)


if __name__ == "__main__":
    main()

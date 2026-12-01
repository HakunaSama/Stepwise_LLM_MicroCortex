"""从变长文档造标签，用 CPU 训练一个 bigram 语言模型。"""
import math

import torch
from torch import nn
from torch.nn import functional as F

PAD, BOS, EOS = 0, 1, 5
IDS = {"红": 2, "绿": 3, "蓝": 4}
VOCAB_SIZE = 6


def make_batch(documents):
    rows = [[BOS, *(IDS[ch] for ch in doc), EOS] for doc in documents]
    width = max(len(row) for row in rows)
    tokens = torch.tensor([row + [PAD] * (width - len(row)) for row in rows])
    return tokens[:, :-1], tokens[:, 1:]


def loss_for(model, batch):
    inputs, targets = batch
    scores = model(inputs).flatten(0, 1)
    return F.cross_entropy(scores, targets.flatten(), ignore_index=PAD)


def first_update():
    # 显式的零梯度使优化器处理该参数。grad=None 的参数会被跳过。
    final = []
    for optimizer_type in (torch.optim.Adam, torch.optim.AdamW):
        weight = nn.Parameter(torch.tensor(2.0))
        optimizer = optimizer_type([weight], lr=0.05, weight_decay=0.1)
        weight.grad = torch.zeros_like(weight)
        optimizer.step()
        final.append(weight.item())
    return final


def main():
    torch.manual_seed(6)
    torch.set_num_threads(1)
    train = ["红绿蓝红绿蓝", "绿蓝红绿蓝", "蓝红绿蓝红绿蓝红"]
    valid = ["红绿蓝红绿", "蓝红绿蓝红绿"]
    assert set(train).isdisjoint(valid)
    train_batch, valid_batch = make_batch(train), make_batch(valid)
    model = nn.Embedding(VOCAB_SIZE, VOCAB_SIZE)
    nn.init.zeros_(model.weight)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.12, weight_decay=0.01)
    initial = loss_for(model, valid_batch).item()
    for _ in range(65):
        optimizer.zero_grad(set_to_none=True)
        loss = loss_for(model, train_batch)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

    with torch.no_grad():
        final = loss_for(model, valid_batch).item()
        padded = tuple(F.pad(item, (0, 4), value=PAD) for item in valid_batch)
        torch.testing.assert_close(loss_for(model, valid_batch), loss_for(model, padded))
    adam, adamw = first_update()
    assert math.isclose(initial, math.log(VOCAB_SIZE), abs_tol=1e-6)
    assert final < initial and math.isclose(adamw, 1.99, abs_tol=1e-6)
    print(f"有效验证目标 {valid_batch[1].ne(PAD).sum().item()} 个")
    print(f"验证 NLL {initial:.4f} -> {final:.4f}，末次 PPL {math.exp(final):.3f}")
    print(f"零任务梯度的第一步：Adam(L2) {adam:.4f}，AdamW {adamw:.4f}")


if __name__ == "__main__":
    main()

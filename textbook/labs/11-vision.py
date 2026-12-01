"""用 4×4 灰度图检查 patch 排列、图文匹配和语言模型占位符。"""
import torch
from torch.nn import functional as F


def patches(images, size):
    """[B,C,H,W] -> [B,N,C*P*P]，以行优先顺序读取不重叠区域。"""
    if any(v % size for v in images.shape[-2:]):
        raise ValueError("图像边长须整除 patch 边长")
    return F.unfold(images, kernel_size=size, stride=size).transpose(1, 2)


def insert_image(text, slots, image):
    """按样本校验图像 token 数；保留每个样本的顺序和序列长度。"""
    if not (slots.sum(1) == image.size(1)).all():
        raise ValueError("视觉向量数量与图像占位符数量不同")
    out = text.clone()
    out[slots] = image.flatten(0, 1)
    return out


def main():
    torch.manual_seed(11)
    # 两张图的黑白像素数相等，全局平均池化会把它们混为一类。
    images = torch.zeros(2, 1, 4, 4)
    images[0, :, :2, :] = 1
    images[1, :, :, :2] = 1
    tokens = patches(images, 2)
    expected = torch.tensor([[1., 1., 0., 0.], [1., 0., 1., 0.]])
    assert torch.equal(tokens.mean(-1), expected)
    # 手工词向量代表“上半亮”和“左半亮”，用它们隔离相似度和温度的作用。
    visual = F.normalize(tokens.mean(-1), dim=-1)
    captions = F.normalize(expected, dim=-1)
    cosine = visual @ captions.T
    labels = torch.arange(2)
    for temperature in (1., 0.1):
        logits = cosine / temperature
        loss = (F.cross_entropy(logits, labels) + F.cross_entropy(logits.T, labels)) / 2
        print(f"温度 {temperature:g}，正对概率 {logits.softmax(-1)[0,0]:.4f}，双向损失 {loss:.4f}")
    assert cosine.argmax(-1).equal(labels)
    assert images.mean((1, 2, 3)).unique().numel() == 1
    projection = torch.nn.Linear(4, 8, bias=False)
    slots = torch.tensor([[False, True, True, True, True, False]]).expand(2, -1)
    text = torch.randn(2, 6, 8)
    projected = projection(tokens)
    mixed = insert_image(text, slots, projected)
    assert torch.equal(mixed[:, 1:5], projected) and torch.equal(mixed[~slots], text[~slots])
    print("patch", tuple(tokens.shape), "融合后", tuple(mixed.shape))
    try:
        insert_image(text, slots, projected[:, :-1])
    except ValueError as error:
        print("截断对照：", error)
    else:
        raise AssertionError("缺少视觉 token 应产生明确错误")


if __name__ == "__main__":
    main()

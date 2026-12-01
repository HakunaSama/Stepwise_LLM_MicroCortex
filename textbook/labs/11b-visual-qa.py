"""训练合成图像问答器，检查同题换图、干扰物变化及图像置零。"""
from itertools import product
import math

import torch
from torch import nn
from torch.nn import functional as F


# 坐标是各自 6×6 半幅中的 (行, 列)；每个布局给出两枚图案左上角。
TRAIN_LAYOUTS = [((0, 0), (3, 3)), ((3, 0), (0, 3)), ((0, 3), (3, 0)),
                 ((3, 3), (0, 0)), ((1, 2), (0, 1)), ((2, 0), (3, 2))]
TEST_LAYOUTS = [((1, 1), (2, 2)), ((2, 3), (0, 2)), ((0, 2), (3, 1))]
TRAIN_SHAPES = [((0, 0), (0, 1), (1, 0)), ((0, 0), (1, 0), (2, 0))]
TEST_SHAPES = [((0, 0), (1, 1), (2, 2)), ((2, 0), (1, 1), (0, 2))]
COLORS = ["红", "绿", "蓝"]


def examples(layouts, shapes, brightness, change=None):
    images, questions, labels = [], [], []
    for layout, shape, left, right, ask in product(layouts, shapes, range(3), range(3), range(2)):
        colors = [left, right]
        if change is not None:
            side = ask if change == "target" else 1 - ask
            colors[side] = (colors[side] + 1) % 3
        image = torch.zeros(3, 6, 12)
        for side, ((row, col), color) in enumerate(zip(layout, colors)):
            for dy, dx in shape:
                image[color, row + dy, 6 * side + col + dx] = brightness
        images.append(image)
        questions.append(ask)
        labels.append(colors[ask])
    return torch.stack(images), torch.tensor(questions), torch.tensor(labels)


class VisualQA(nn.Module):
    def __init__(self, width=16):
        super().__init__()
        self.visual_projection = nn.Linear(3, width, bias=False)
        self.position = nn.Parameter(torch.randn(8, width) * 0.1)
        self.question = nn.Embedding(2, width)
        self.answer = nn.Linear(width, 3)

    def forward(self, images, questions):
        patches = F.avg_pool2d(images, 3, stride=3).flatten(2).transpose(1, 2)
        visual = self.visual_projection(patches)
        query = self.question(questions).unsqueeze(1)
        scores = ((visual + self.position) * query).sum(-1) / math.sqrt(visual.size(-1))
        answer_state = (scores.softmax(-1).unsqueeze(-1) * visual).sum(1)
        return self.answer(answer_state)


def main():
    torch.manual_seed(11)
    torch.set_num_threads(1)
    assert not set(TRAIN_LAYOUTS) & set(TEST_LAYOUTS)
    assert not set(TRAIN_SHAPES) & set(TEST_SHAPES)
    train_x, train_q, train_y = examples(TRAIN_LAYOUTS, TRAIN_SHAPES, brightness=1.0)
    test_x, q, y = examples(TEST_LAYOUTS, TEST_SHAPES, brightness=0.75)
    changed_x, _, changed_y = examples(TEST_LAYOUTS, TEST_SHAPES, 0.75, change="target")
    other_x, _, other_y = examples(TEST_LAYOUTS, TEST_SHAPES, 0.75, change="other")
    assert (y != changed_y).all() and torch.equal(y, other_y)
    for ask in range(2):
        counts = torch.bincount(y[q == ask], minlength=3)
        assert counts.min() == counts.max()

    model = VisualQA()
    initial_projection = model.visual_projection.weight.detach().clone()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.04)
    for _ in range(220):
        optimizer.zero_grad(set_to_none=True)
        F.cross_entropy(model(train_x, train_q), train_y).backward()
        optimizer.step()
    assert not torch.equal(initial_projection, model.visual_projection.weight)
    model.eval()
    with torch.no_grad():
        prediction = model(test_x, q).argmax(-1)
        changed_prediction = model(changed_x, q).argmax(-1)
        other_prediction = model(other_x, q).argmax(-1)
        blank_prediction = model(torch.zeros_like(test_x), q).argmax(-1)
    correct = prediction == y
    paired = correct & (changed_prediction == changed_y)
    stable = correct & (other_prediction == y)
    blank = blank_prediction == y
    print(f"训练 {len(train_y)} 条；留出 {len(y)} 条，测试亮度 0.75")
    for name, success in [("留出正确", correct), ("目标换色前后均答对", paired),
                          ("另侧换色前后均答对", stable), ("全黑图正确", blank)]:
        print(f"{name} {int(success.sum())}/{len(y)} ({success.float().mean().item():.1%})")
    # 同题换图、两图均答对，才计为一对成功。
    print(f"同问“左边是什么颜色？”：{COLORS[prediction[0]]} → {COLORS[changed_prediction[0]]}")
    assert paired.float().mean() >= 0.95 and stable.float().mean() >= 0.95
    assert 3 * blank.sum() == len(y)


if __name__ == "__main__":
    main()

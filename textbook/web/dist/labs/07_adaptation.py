"""在两条固定对话上验证角色掩码、LoRA 合并和温度蒸馏。"""
import torch
from torch import nn
from torch.nn import functional as F


def main():
    torch.manual_seed(7)
    torch.set_num_threads(1)
    # 0=空前缀，1=用户，2=暖，3=冷，4=助手，5=红，6=蓝，7=结束
    tokens = torch.tensor([[1, 2, 4, 5, 7], [1, 3, 4, 6, 7]])
    roles = torch.tensor([[False, False, False, True, True]] * 2)
    inputs, targets = tokens[:, :-1], tokens[:, 1:]
    mask = roles[:, 1:]
    # 用最近两个 token 的独热向量代替 Transformer 隐状态。
    last = F.pad(inputs[:, :-1], (1, 0))
    features = torch.cat((F.one_hot(last, 8), F.one_hot(inputs, 8)), dim=-1).float()
    base = nn.Linear(16, 8, bias=False)
    nn.init.zeros_(base.weight)
    base.requires_grad_(False)
    a = nn.Linear(16, 3, bias=False)
    b = nn.Linear(3, 8, bias=False)
    nn.init.zeros_(b.weight)
    scale = 2.0
    optimizer = torch.optim.AdamW([a.weight, b.weight], lr=0.07, weight_decay=0.0)
    temperature = 2.0
    # 固定教师分数仅用于演示：每个正确 token 获得额外 4 分。
    teacher = 4.0 * F.one_hot(targets[mask], 8).float()
    teacher_prob = F.softmax(teacher / temperature, dim=-1)
    original = base.weight.detach().clone()

    def predict():
        return base(features) + scale * b(a(features))

    torch.testing.assert_close(predict(), base(features))
    for step in range(100):
        optimizer.zero_grad(set_to_none=True)
        logits = predict()[mask]
        hard = F.cross_entropy(logits, targets[mask])
        soft = F.kl_div(F.log_softmax(logits / temperature, dim=-1),
                        teacher_prob, reduction="batchmean") * temperature ** 2
        loss = 0.7 * hard + 0.3 * soft
        loss.backward()
        if step == 0:
            assert torch.count_nonzero(a.weight.grad) == 0
            assert torch.count_nonzero(b.weight.grad) > 0
        optimizer.step()

    with torch.no_grad():
        merged = original + scale * b.weight @ a.weight
        output = predict()
        merge_error = (F.linear(features, merged) - output).abs().max().item()
        accuracy = (output[mask].argmax(-1) == targets[mask]).float().mean().item()
    torch.testing.assert_close(base.weight, original)
    assert base.weight.grad is None and merge_error < 1e-5 and accuracy == 1.0
    print(f"训练目标 {targets[mask].tolist()}，可训练参数 {a.weight.numel() + b.weight.numel()} 个")
    print(f"训练样本目标命中率 {accuracy:.1%}，合并前后最大差 {merge_error:.2e}")


if __name__ == "__main__":
    main()

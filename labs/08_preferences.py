"""两种单 token 答案上的偏好学习，比较配对、裁剪和组内基线。"""
import torch
from torch.nn import functional as F


def clipped_gain(ratio, advantage, epsilon=0.2):
    clipped = ratio.clamp(1 - epsilon, 1 + epsilon)
    return torch.minimum(ratio * advantage, clipped * advantage)


def group_advantage(rewards):
    return (rewards - rewards.mean()) / (rewards.std(unbiased=False) + 1e-8)


def dpo_demo():
    policy = torch.zeros(2, requires_grad=True)
    reference = F.log_softmax(torch.zeros(2), dim=-1)
    optimizer = torch.optim.SGD([policy], lr=0.6)
    for step in range(10):
        logp = policy.log_softmax(-1)
        margin = (logp[1] - reference[1]) - (logp[0] - reference[0])
        loss = -F.logsigmoid(0.5 * margin)
        if step == 0:
            initial = loss.item()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    return initial, policy.detach().softmax(-1)[1].item()


def grpo_demo():
    generator = torch.Generator().manual_seed(8)
    policy = torch.zeros(2, requires_grad=True)
    reference = torch.full((2,), 0.5)
    optimizer = torch.optim.SGD([policy], lr=0.4)
    for _ in range(12):
        with torch.no_grad():
            old = policy.softmax(-1)
            actions = torch.multinomial(old, 8, replacement=True, generator=generator)
            advantage = group_advantage(actions.float())  # 答案 1 的奖励为 1
        for _ in range(2):
            logp = policy.log_softmax(-1)
            ratio = (logp[actions] - old[actions].log()).exp()
            # 两动作模型可精确计算 KL，不需要采样估计。
            kl = (logp.exp() * (logp - reference.log())).sum()
            objective = clipped_gain(ratio, advantage).mean() - 0.05 * kl
            optimizer.zero_grad()
            (-objective).backward()
            optimizer.step()
    return policy.detach().softmax(-1)[1].item()


def main():
    torch.set_num_threads(1)
    initial, chosen_prob = dpo_demo()
    gain = clipped_gain(torch.tensor([1.3, 1.3]), torch.tensor([1.0, -1.0]))
    torch.testing.assert_close(gain, torch.tensor([1.2, -1.3]))
    assert torch.count_nonzero(group_advantage(torch.ones(4))) == 0
    grpo_prob = grpo_demo()
    assert chosen_prob > 0.5 and grpo_prob > 0.5
    print(f"DPO 初始损失 {initial:.4f}，偏好答案概率 0.500 -> {chosen_prob:.3f}")
    print(f"PPO 裁剪项 {gain[0]:.1f}, {gain[1]:.1f}；同奖励组优势全零")
    print(f"GRPO 高奖励动作概率 0.500 -> {grpo_prob:.3f}")


if __name__ == "__main__":
    main()

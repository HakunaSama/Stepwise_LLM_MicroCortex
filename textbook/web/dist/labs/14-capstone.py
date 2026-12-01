"""用仓库原生 MicroCortex 的微型配置训练、生成、核对缓存并重载权重。"""
import argparse
import importlib.util
import io
import sys
from pathlib import Path

import torch
from torch.nn import functional as F


MODEL_FILE = Path("10.手写终极版LLM-MicroCortex/MicroCortex/model/model_microcortex.py")


def load_source(override):
    local = Path(__file__).resolve()
    path = override or next((root / MODEL_FILE for root in local.parents if (root / MODEL_FILE).is_file()), local.with_name("model_microcortex.py"))
    if not path.is_file():
        raise SystemExit("请在完整仓库运行本实验，或用 --model-file 指定原版 model_microcortex.py。")
    spec = importlib.util.spec_from_file_location("microcortex_course_model", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def dataset():
    train, test = [], []
    for a in range(3, 11):
        for b in range(3, 11):
            if a == b:
                continue
            # 环上相邻的无序符号对整体留出；同一对的两种顺序始终在同侧。
            target = test if (b - a) % 8 in {1, 7} else train
            target.append([1, a, b, a, b, a, b, 2])
    return torch.tensor(train), torch.tensor(test)


@torch.no_grad()
def generate(model, prompt, steps, cached):
    sequence, previous = prompt.clone(), None
    for _ in range(steps):
        inputs = sequence[:, -1:] if cached and previous is not None else sequence
        output = model(inputs, use_cache=cached, past_key_values=previous)
        previous = output.past_key_values
        sequence = torch.cat((sequence, output.logits[:, -1].argmax(-1, keepdim=True)), dim=1)
    return sequence


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-file", type=Path, help="指定仓库原生模型文件的路径")
    parser.add_argument("--objective", choices=["all", "suffix"], default="all",
                        help="all 训练整句；suffix 只训练观测两符号之后的后缀")
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.manual_seed(14)
    source = load_source(args.model_file)
    settings = dict(vocab_size=11, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                    num_heads=2, q_lora_rank=12, kv_lora_rank=12, qk_rope_head_dim=8,
                    qk_nope_head_dim=8, v_head_dim=8, max_position_embeddings=32,
                    use_moe=False, flash_attn=False, dropout=0.)
    model = source.MicroCortexForCausalLM(source.MicroCortexConfig(**settings))
    train, test = dataset()
    opt = torch.optim.AdamW(model.parameters(), lr=.004)
    for step in range(240):
        # 训练完整右移后的序列；推理时只给 BOS 和前两个符号。
        scores = model(train[:, :-1]).logits
        targets = train[:, 1:]
        if args.objective == "suffix":
            scores, targets = scores[:, 2:], targets[:, 2:]
        loss = F.cross_entropy(scores.flatten(0, 1), targets.reshape(-1))
        if step in {0, 239}:
            print(f"step={step:3} NLL={loss.item():.4f}")
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    model.eval()
    with torch.no_grad():
        memory = io.BytesIO()
        torch.save(model.state_dict(), memory)
        memory.seek(0)
        restored = source.MicroCortexForCausalLM(source.MicroCortexConfig(**settings)).eval()
        restored.load_state_dict(torch.load(memory, map_location="cpu", weights_only=True))
        prompt = test[:, :3]
        ref_logits = model(prompt).logits.clone()
        assert torch.allclose(restored(prompt).logits, ref_logits)
        prefix_cache = restored(prompt[:, :-1], use_cache=True).past_key_values
        last = restored(prompt[:, -1:], past_key_values=prefix_cache, use_cache=True).logits[:, -1]
        err = (ref_logits[:, -1] - last).abs().max().item()
        assert torch.allclose(ref_logits[:, -1], last, atol=1e-4, rtol=1e-4)
        full = generate(restored, prompt, 5, cached=False)
        fast = generate(restored, prompt, 5, cached=True)
        assert torch.equal(full, fast)
        exact = (fast[:, 3:] == test[:, 3:]).all(1).sum().item()
        seen = generate(restored, train[:, :3], 5, cached=True)
        seen_exact = (seen[:, 3:] == train[:, 3:]).all(1).sum().item()
        persistent = torch.cat((prompt[:, -1:].expand(-1, 4), test.new_full((len(test), 1), 2)), 1)
        period_two = torch.cat((prompt[:, 1:3].repeat(1, 2), test.new_full((len(test), 1), 2)), 1)
        baseline = (persistent == test[:, 3:]).all(1).sum().item()
        oracle = (period_two == test[:, 3:]).all(1).sum().item()
        by_position = (fast[:, 3:] == test[:, 3:]).sum(0).tolist()
        print(f"训练/测试={len(train)}/{len(test)}  参数={sum(p.numel() for p in model.parameters())}")
        print(f"已见组合完整后缀={seen_exact}/{len(train)}，留出组合完整后缀={exact}/{len(test)}")
        print(f"留出集各位置正确数={by_position}，末符号基线={baseline}，周期二规则={oracle}")
        print(f"缓存 logits 最大误差={err:.2e}，预测示例={fast[0].tolist()}")
        assert oracle == len(test) and baseline == 0 and loss.isfinite().item()


if __name__ == "__main__":
    main()

"""在字节上学习 BPE，构造移位标签，手算交叉熵并验证其梯度。"""
from collections import Counter
from math import exp, isclose, log


def merge(tokens, pair, new_id):
    result = []
    i = 0
    while i < len(tokens):
        if tuple(tokens[i:i + 2]) == pair:
            result.append(new_id)
            i += 2
        else:
            result.append(tokens[i])
            i += 1
    return result


def learn_bpe(texts, steps):
    sequences = [list(text.encode("utf-8")) for text in texts]
    rules = []
    for _ in range(steps):
        counts = Counter(pair for ids in sequences for pair in zip(ids, ids[1:]))
        if not counts:
            break
        # 并列时按 ID 对排序，方便手算复现。
        pair = min(counts, key=lambda key: (-counts[key], key))
        new_id = 256 + len(rules)
        rules.append((pair, new_id))
        sequences = [merge(ids, pair, new_id) for ids in sequences]
    return rules


def encode(text, rules):
    ids = list(text.encode("utf-8"))
    for pair, new_id in rules:
        ids = merge(ids, pair, new_id)
    return ids


def decode(ids, rules):
    vocab = [bytes([i]) for i in range(256)]
    for (left, right), _ in rules:
        vocab.append(vocab[left] + vocab[right])
    return b"".join(vocab[i] for i in ids).decode("utf-8")


def loss(logits, target):
    largest = max(logits)
    return largest + log(sum(exp(x - largest) for x in logits)) - logits[target]


def main():
    rules = learn_bpe(["abab", "abab", "ab"], steps=2)
    print("合并规则", rules)
    for text in ("abab", "ab茶"):
        ids = encode(text, rules)
        assert decode(ids, rules) == text
        print(repr(text), "->", ids, "->", decode(ids, rules))
    pad, bos, eos = 258, 259, 260
    sequence = [bos, *encode("abab", rules), eos, pad]
    x, y = sequence[:-1], sequence[1:]
    mask = [int(target != pad) for target in y]
    print("输入", x, "标签", y, "参与损失", mask)
    assert mask == [1, 1, 0]

    logits, target = [log(3), 0.0], 0
    h = 1e-5
    derivative = (loss([logits[0] + h, 0], target) -
                  loss([logits[0] - h, 0], target)) / (2 * h)
    assert isclose(derivative, -0.25, abs_tol=1e-8)
    print(f"二分类交叉熵 {loss(logits, target):.6f}，目标 logit 梯度 {derivative:.6f}")


if __name__ == "__main__":
    main()

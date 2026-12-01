"""用同一组样例计算 PPL、EM、token F1 和配对 bootstrap。"""
import math
import random
from collections import Counter
from statistics import mean


def perplexity(sequences):
    probs = [p for sequence in sequences for p in sequence]
    if not probs or any(not 0 < p <= 1 for p in probs):
        raise ValueError("需要有效且非零的目标 token 概率")
    return math.exp(-mean(math.log(p) for p in probs))


def token_f1(prediction, gold):
    pred, ref = prediction.split(), gold.split()
    overlap = sum((Counter(pred) & Counter(ref)).values())
    if not pred and not ref:
        return 1.
    return 2 * overlap / (len(pred) + len(ref))


def paired_interval(differences, seed=13, rounds=4000):
    rng = random.Random(seed)
    n = len(differences)
    replicates = sorted(mean(rng.choices(differences, k=n)) for _ in range(rounds))
    return replicates[int(.025 * rounds)], replicates[int(.975 * rounds) - 1]


def main():
    groups = [[.5], [.25, .25, .25]]
    corpus = perplexity(groups)
    print(f"语料 PPL {corpus:.3f}，逐句 PPL 的算术平均 {mean(perplexity([g]) for g in groups):.3f}")
    gold = ["北 京", "红 色", "甲 乙", "一 一", "蓝", "东", "资料不足", "李 白"]
    model_a = ["北 京", "红", "甲 丙", "一", "蓝", "西", "资料不足", "李 白"]
    model_b = ["北 京", "红 色", "甲 乙", "二", "蓝", "西", "南", "李 白"]
    em_a, em_b = [], []
    for name, outputs, scores in [("A", model_a, em_a), ("B", model_b, em_b)]:
        scores.extend(int(pred == answer) for pred, answer in zip(outputs, gold))
        f1 = mean(token_f1(pred, answer) for pred, answer in zip(outputs, gold))
        print(f"{name} EM={mean(scores):.3f} F1={f1:.3f} 样本数={len(gold)}")
    diff = [b - a for a, b in zip(em_a, em_b)]
    low, high = paired_interval(diff)
    print(f"B−A 的 EM 差={mean(diff):+.3f}，配对抽样区间=[{low:+.3f}, {high:+.3f}]")
    assert math.isclose(corpus, 2 ** 1.75)
    assert math.isclose(token_f1("一", "一 一"), 2 / 3)
    assert mean(diff) == 1 / 8 and low <= 0 <= high


if __name__ == "__main__":
    main()

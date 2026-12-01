"""用 Python 标准库观察量化误差、采样候选和 KV 页表。"""
import math
import random


def quantize(row, scale):
    # 有符号对称 INT4，保留 [-7, 7]，省略未使用的 -8。
    return [max(-7, min(7, round(w / scale))) for w in row]


def quantized_product(weights, vector, per_row):
    peak = max(abs(w) for row in weights for w in row)
    result = []
    for row in weights:
        scale = (max(abs(w) for w in row) if per_row else peak) / 7 or 1.0
        codes = quantize(row, scale)
        result.append(sum(q * scale * x for q, x in zip(codes, vector)))
    return result


def nucleus(logits, temperature, top_p):
    if temperature <= 0 or not 0 < top_p <= 1:
        raise ValueError("需要正温度且 0 < top_p <= 1")
    order = sorted(range(len(logits)), key=logits.__getitem__, reverse=True)
    weights = [math.exp((logits[i] - logits[order[0]]) / temperature) for i in order]
    total = sum(weights)
    kept = []
    mass = 0.0
    for idx, w in zip(order, weights):
        kept.append((idx, w))
        mass += w
        if mass >= top_p * total:
            break
    return [(idx, w / mass) for idx, w in kept]


class PagePool:
    """一个物理页容纳 block_size 个位置，只记录占用元数据。"""
    def __init__(self, pages, block_size):
        self.free = list(reversed(range(pages)))
        self.block_size = block_size
        self.tables = {}
        self.lengths = {}

    def append(self, request, count):
        if count < 0:
            raise ValueError("新增长度须非负")
        end = self.lengths.get(request, 0) + count
        existing = self.tables.get(request, [])
        extra = (end + self.block_size - 1) // self.block_size - len(existing)
        if extra > len(self.free):
            raise MemoryError("空闲页不足")
        self.tables[request] = existing + [self.free.pop() for _ in range(extra)]
        self.lengths[request] = end

    def release(self, request):
        self.free.extend(self.tables.pop(request))
        del self.lengths[request]


def main():
    rows = [[0.08, -0.10, 0.09], [5.0, -6.0, 7.0]]
    vector = [1, -1, 1]
    exact = [sum(w*x for w, x in zip(row, vector)) for row in rows]
    global_q = quantized_product(rows, vector, False)
    row_q = quantized_product(rows, vector, True)
    assert abs(row_q[0] - exact[0]) < abs(global_q[0] - exact[0])
    print(f"第一行乘积：原值 {exact[0]:.3f}，整层 INT4 {global_q[0]:.3f}，逐行 INT4 {row_q[0]:.3f}")

    scores = [math.log(p) for p in (0.6, 0.25, 0.10, 0.05)]
    choices = nucleus(scores, 1.0, 0.8)
    assert [i for i, _ in choices] == [0, 1]
    ids, probs = zip(*choices)
    print(f"top-p 候选 {ids}，新概率 {[round(p, 3) for p in probs]}，"
          f"固定种子采样 {random.Random(10).choices(ids, weights=probs, k=5)}")

    pages = PagePool(pages=4, block_size=4)
    pages.append("A", 5)
    pages.append("B", 4)
    print(f"初始页表 {pages.tables}，剩余 {len(pages.free)} 页")
    returned = set(pages.tables["A"])
    pages.release("A")
    pages.append("B", 1)
    assert pages.tables["B"][-1] in returned and len(pages.tables["B"]) == 2
    print(f"释放 A 后 B 跨页：{pages.tables}，剩余 {len(pages.free)} 页")


if __name__ == "__main__":
    main()

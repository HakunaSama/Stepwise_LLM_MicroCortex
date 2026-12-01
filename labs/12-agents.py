"""离线检索与工具调用循环。确定性策略让每一步都可重放。"""
import json
import math
import re
from collections import Counter

DOCUMENTS = {
    "cache": "kv cache 缓存 推理 解码 历史 键 值",
    "lora": "lora 微调 低秩 参数 矩阵 训练",
    "vision": "vit 图像 视觉 patch 像素 编码",
}
ANSWERS = {
    "cache": "增量解码可复用历史 token 的键和值。",
    "lora": "冻结基座权重，通过低秩矩阵学习参数增量。",
    "vision": "把图像切成 patch，再投影成视觉 token。",
}


def terms(text):
    # 实验的中文查询用空格切词，此处没有训练分词器。
    return re.findall(r"[a-z0-9]+|[\u4e00-\u9fff]+", text.lower())


def retrieve(query, k=2):
    counts = {key: Counter(terms(body)) for key, body in DOCUMENTS.items()}
    query_terms = set(terms(query))
    scores = []
    for key, doc in counts.items():
        score = 0.
        for word in query_terms & doc.keys():
            df = sum(word in other for other in counts.values())
            score += doc[word] * (1 + math.log((1 + len(counts)) / (1 + df)))
        if score > 0:
            scores.append((score, key))
    return [key for _, key in sorted(scores, key=lambda row: (-row[0], row[1]))[:k]]


def execute(call):
    if not isinstance(call, dict) or set(call) != {"name", "arguments"}:
        raise ValueError("工具消息结构错误")
    args = call["arguments"]
    if call["name"] != "search_notes" or not isinstance(args, dict) or set(args) != {"query"}:
        raise ValueError("工具名或参数字段错误")
    if not isinstance(args["query"], str) or not args["query"].strip():
        raise ValueError("query 需要非空字符串")
    return [{"id": doc, "evidence": ANSWERS[doc]} for doc in retrieve(args["query"])]


def study(query):
    # 策略固定为一次检索再回答。真实模型会在此选择调用或结束。
    call = {"name": "search_notes", "arguments": {"query": query}}
    result = execute(call)
    answer = f"{result[0]['evidence']} [{result[0]['id']}]" if result else "资料不足"
    return {"call": call, "result": result, "answer": answer}


def main():
    for query, expected in [("解码 缓存", "cache"), ("低秩 微调", "lora"), ("天气", None)]:
        trace = study(query)
        print(json.dumps(trace, ensure_ascii=False))
        assert (trace["result"][0]["id"] if trace["result"] else None) == expected
        assert (expected is not None) == (trace["answer"] != "资料不足")
    for call in [{"name": "other", "arguments": {}}, {"name": "search_notes", "arguments": {"query": 0}}]:
        try:
            execute(call)
        except ValueError:
            continue
        raise AssertionError("错误调用应在执行前被拦住")


if __name__ == "__main__":
    main()

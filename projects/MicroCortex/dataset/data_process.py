#!/usr/bin/env python3
"""
对多源多语料数据集（mC4 / OSCAR / CC100 / Wikipedia）的中英文文本进行清洗与噪声去除，
并挑选高质量样本，保存为 JSONL 格式。

依赖：
  pip install datasets langdetect tqdm
"""
import re
import json
from datasets import load_dataset, concatenate_datasets
from langdetect import detect_langs, DetectorFactory
from tqdm import tqdm

# 为了保证语言检测结果稳定
DetectorFactory.seed = 0

# 要处理的 HuggingFace 数据集列表 (dataset_name, config_name, text_field, lang_code)
# 支持 English ('en') 和 中文 ('zh')
DATASETS = [
    ("c4", "en", "text", "en"),            # mC4 英文
    ("c4", "zh", "text", "zh"),            # mC4 中文
    ("oscar", "unshuffled_deduplicated_en", "text", "en"),  # OSCAR 英文
    ("oscar", "unshuffled_deduplicated_zh", "text", "zh"),  # OSCAR 中文
    ("cc100", "en", "text", "en"),         # CC100 英文
    ("cc100", "zh", "text", "zh"),         # CC100 中文
    ("wiki40b", "en", "text", "en"),       # Wikipedia 英文
    ("wiki40b", "zh", "text", "zh"),       # Wikipedia 中文
]

# 清洗规则：去掉 HTML、URLs、控制字符，长度和语言过滤
URL_PATTERN = re.compile(r"https?://\S+|www\.\S+")
HTML_TAG_RE = re.compile(r"<.*?>")
CONTROL_CHAR_RE = re.compile(r"[\r\t\x0b\x0c]")


def clean_text(text, min_len=50, max_len=2000, lang="en"):
    """
    清洗单条文本：
      - 去除 HTML 标签、URL、控制字符
      - 剔除过短 / 过长样本
      - 语言检测保留指定语言且置信度 >= 0.90
    返回清洗后文本或 None
    """
    if text is None:
        return None
    # 控制字符清理
    text = CONTROL_CHAR_RE.sub("", text).strip()
    if not text:
        return None
    # 去 HTML 标签
    text = HTML_TAG_RE.sub("", text)
    # 去 URL
    text = URL_PATTERN.sub("", text)
    # 长度过滤
    if len(text) < min_len or len(text) > max_len:
        return None
    # 语言检测
    try:
        langs = detect_langs(text)
        if not langs:
            return None
        best = langs[0]
        # langdetect 对中文常返回 'zh-cn'，因此以 'zh' 开头判断
        if lang == 'zh':
            if not best.lang.startswith('zh') or best.prob < 0.90:
                return None
        else:
            if best.lang != lang or best.prob < 0.90:
                return None
    except Exception:
        return None
    return text


def process_dataset(name, config, field, lang, sample_size=None):
    """
    载入并清洗单个数据集，返回 Dataset 对象。
    name: 数据集名
    config: 配置名
    field: 文本字段
    lang: 语言代码 ('en' 或 'zh')
    sample_size: 若非 None，则随机抽样该大小
    """
    print(f"Loading {name}/{config} ({lang})...")
    ds = load_dataset(name, config, split="train")
    # 如指定抽样，则取小样本进行测试或校验
    if sample_size:
        ds = ds.train_test_split(test_size=sample_size, shuffle=True, seed=42)["test"]

    # 过滤：只保留 clean_text 非空的样本
    ds = ds.filter(lambda ex: clean_text(ex.get(field, None), lang=lang) is not None)
    # 映射：返回标准化字段和来源标注
    ds = ds.map(lambda ex: {
        "text": clean_text(ex.get(field, None), lang=lang),
        "source": f"{name}/{config}"})
    return ds


def main():
    # 处理所有数据集
    filtered_sets = []
    for name, config, field, lang in DATASETS:
        ds = process_dataset(name, config, field, lang)
        filtered_sets.append(ds)

    # 合并多源结果并去重
    merged = concatenate_datasets(filtered_sets)
    merged = merged.drop_duplicates("text")
    print(f"Final samples: {len(merged)}")

    # 保存为 JSONL，每行一个 JSON
    out_path = "cleaned_high_quality.jsonl"
    with open(out_path, 'w', encoding='utf-8') as f:
        for ex in tqdm(merged, desc="Saving"):
            f.write(json.dumps(ex, ensure_ascii=False) + "\n")
    print(f"Saved cleaned data to {out_path}")


if __name__ == '__main__':
    main()

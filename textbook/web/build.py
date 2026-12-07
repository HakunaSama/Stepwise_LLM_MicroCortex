"""Build the portable MicroCortex reader from the textbook Markdown and labs."""

import argparse
import ast
from collections import Counter
from dataclasses import dataclass, field
from hashlib import sha256
from html import escape
from html.parser import HTMLParser
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
from urllib.parse import quote, unquote, urlsplit
from zipfile import ZipFile, ZipInfo, ZIP_DEFLATED

from latex2mathml.converter import convert as mathml
from markdown_it import MarkdownIt
from mdit_py_plugins.dollarmath import dollarmath_plugin
from pygments import highlight
from pygments.formatters import HtmlFormatter
from pygments.lexers import get_lexer_by_name
from pygments.util import ClassNotFound

WEB = Path(__file__).resolve().parent
REPOSITORY = "https://github.com/HakunaSama/Stepwise_LLM_MicroCortex"
DEFAULT_SOURCE_COMMIT = "537544137e5d02123a449c6b12ec383bbea13244"
CAPSTONE_MODEL = Path("projects/MicroCortex/model/model_microcortex.py")
APPENDICES = {"GUIDE.md": "guide.html", "SOURCES.md": "sources.html"}
COMPASS = '<span class="brand-icon" aria-hidden="true"><i></i><i></i><i></i><i></i></span>'


def h(value):
    return escape(str(value), quote=True)


class PlainText(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.words = []

    def handle_data(self, data):
        self.words.append(data)

    def read(self, value):
        self.feed(value)
        self.close()
        return " ".join(" ".join(self.words).split())


@dataclass
class Document:
    path: Path
    url: str
    number: str = ""
    title: str = ""
    part: str = ""
    body: str = ""
    toc: list = field(default_factory=list)
    sections: list = field(default_factory=list)
    lab_paths: set = field(default_factory=set)


def code_fragment(code, language, _attrs=""):
    try:
        formatted = highlight(code, get_lexer_by_name(language), HtmlFormatter(nowrap=True)) if language else h(code)
    except ClassNotFound:
        formatted = h(code)
    return f'<pre><code class="syntax" data-language="{h(language)}">{formatted}</code></pre>'


def render_math(source, options):
    display = bool(options.get("display_mode"))
    try:
        return mathml(source, display="block" if display else "inline")
    except (ValueError, IndexError, KeyError, TypeError, RuntimeError):
        return f'<code class="formula">{h(source)}</code>'


def markdown_engine():
    engine = MarkdownIt("commonmark", {"html": True, "highlight": code_fragment}).enable(["table", "strikethrough"])
    return engine.use(dollarmath_plugin, renderer=render_math, allow_blank_lines=True)


def heading_id(title):
    return re.sub(r'[^\w\- ]', '', title.strip().lower()).replace(" ", "-") or "section"


def numbered_title(doc):
    return f'<span class="unit-no">{h(doc.number)}</span><span>{h(doc.title)}</span>'


def source_tree(repository, commit):
    """Read tree metadata only, so validation never needs model-weight blobs."""
    if not (repository / ".git").exists() or not shutil.which("git"):
        return None
    result = subprocess.run(
        ["git", "ls-tree", "-r", "-t", "-z", "--full-tree", commit],
        cwd=repository, capture_output=True,
    )
    if result.returncode:
        if commit != DEFAULT_SOURCE_COMMIT:
            raise ValueError(f"Git could not read source commit {commit}. Fetch that commit before rebuilding.")
        # Source ZIPs and shallow clones can rebuild the edition from its known pin.
        print(f"Source snapshot {commit} is unavailable locally; checking working-tree paths only.")
        return None
    entries = {".": "tree"}
    for record in result.stdout.split(b"\0"):
        if record:
            header, name = record.split(b"\t", 1)
            entries[os.fsdecode(name)] = header.split()[1].decode("ascii")
    return entries


def href_for(doc, token, attr, context):
    link = token.attrGet(attr)
    if not link or link.startswith(("#", "//")):
        return
    parts = urlsplit(link)
    if parts.scheme:
        return
    path = (doc.path.parent / unquote(parts.path)).resolve()
    if path in context["pages"]:
        url = context["pages"][path].url
    elif path.is_relative_to(context["labs"]):
        if not path.exists():
            raise ValueError(f"{doc.path.name}: missing lab {link}")
        if path == context["labs"] or path.is_dir():
            url = "labs.html"
        else:
            label = path.relative_to(context["labs"]).as_posix()
            doc.lab_paths.add(label)
            url = context["lab_urls"].get(label, f'labs/{quote(label)}')
    elif path == context["book"] or path == context["book"] / "chapters":
        url = "index.html"
    elif path == context["book"] / "web" / "dist" / "index.html":
        url = "index.html"
    elif path.is_relative_to(context["book"]) and path.is_file():
        # Book support files travel with the reader, even on an unpublished branch.
        resource = path.relative_to(context["book"]).as_posix()
        target = context["out"] / "resources" / resource
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, target)
        url = "resources/" + quote(resource)
    elif path.is_relative_to(context["repo"]):
        if not path.exists():
            raise ValueError(f"{doc.path.name}: missing local file {link}")
        in_repo = path.relative_to(context["repo"]).as_posix()
        if attr == "src":
            # Embed illustrations used inside the book itself, including local previews.
            if not path.is_file():
                raise ValueError(f"{doc.path.name}: expected image {link}")
            target = context["out"] / "images" / in_repo
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(path, target)
            url = "images/" + quote(in_repo)
        else:
            remote_type = "tree" if path.is_dir() else "blob"
            commit = context["source_commit"]
            tree = context["source_tree"]
            if tree is not None and tree.get(in_repo) != remote_type:
                raise ValueError(f"{doc.path.name}: {in_repo} is not a {remote_type} at source commit {commit}")
            remote = f"{REPOSITORY}/{remote_type}/{commit}/{quote(in_repo)}"
            suffix = ('?' + parts.query if parts.query else '') + ('#' + parts.fragment if parts.fragment else '')
            token.attrSet("data-remote", remote + suffix)
            url = quote(Path(os.path.relpath(path, context["local_base"])).as_posix())
    else:
        raise ValueError(f"{doc.path.name}: reference outside repository {link}")
    token.attrSet(attr, url + ('?' + parts.query if parts.query else '') + ('#' + parts.fragment if parts.fragment else ''))


def inline_text(token):
    if token.children:
        return "".join(inline_text(child) for child in token.children)
    return token.content


def parse_document(doc, context):
    engine = context["engine"]
    env = {}
    tokens = engine.parse(doc.path.read_text(encoding="utf-8-sig"), env)
    counts = Counter()
    block, section_title, section_id = [], "", ""
    body = []

    def flush():
        rendered = engine.renderer.render(block, engine.options, env)
        body.append(rendered)
        content = PlainText().read(rendered)
        if content:
            doc.sections.append((section_title or doc.title, section_id, content))

    i = 0
    while i < len(tokens):
        token = tokens[i]
        if token.type == "heading_open":
            title = inline_text(tokens[i + 1])
            if token.tag == "h1" and not doc.title:
                doc.title = title
                i += 3
                continue
            base = heading_id(title)
            count = counts[base]
            ident = f"{base}-{count}" if count else base
            counts[base] += 1
            token.attrSet("id", ident)
            if token.tag == "h2":
                doc.toc.append((ident, title))
                flush()
                block = []
                section_title, section_id = title, ident
        if token.children:
            for child in token.children:
                if child.type == "link_open":
                    href_for(doc, child, "href", context)
                elif child.type == "image":
                    href_for(doc, child, "src", context)
        block.append(token)
        i += 1
    flush()
    if not doc.title:
        raise ValueError(f"{doc.path}: first-level chapter title required")
    doc.body = "".join(body)


def header(section, show_progress=False):
    destinations = (
        ("curriculum", "课程目录", "index.html#curriculum"),
        ("guide", "学习指南", "guide.html"),
        ("labs", "实验手册", "labs.html"),
        ("sources", "资料索引", "sources.html"),
    )
    links = []
    for key, label, url in destinations:
        current = ' aria-current="location"' if key == section else ''
        links.append(f'<a href="{url}"{current}>{label}</a>')
    nav = "".join(links)
    progress = '<div class="reading-progress" role="progressbar" aria-label="本页阅读进度" aria-valuemin="0" aria-valuemax="100" aria-valuenow="0"><span></span></div>' if show_progress else ''
    return f'''<header class="mast"><div class="mast-inner">
<a class="brand" href="index.html" aria-label="MicroCortex 首页">{COMPASS}<span>MicroCortex</span></a>
<nav class="top-nav" aria-label="主导航">{nav}</nav>
<div class="mast-tools"><button class="search-open" type="button" aria-label="搜索全书"><span class="lens" aria-hidden="true"></span><span>搜索全书</span><kbd>/</kbd></button>
<details class="mobile-nav"><summary class="mobile-nav-trigger" aria-label="网站导航"><span class="menu-glyph" aria-hidden="true"></span>导航</summary><nav aria-label="移动端主导航">{nav}</nav></details></div>
</div>{progress}</header>'''


def layout(title, content, class_name=""):
    home = class_name == "home-page"
    reading = "reading" in class_name.split()
    section = {"怎样使用这本书": "guide", "原始笔记与教材对照": "sources"}.get(title, "")
    if not section:
        section = "curriculum" if home or reading else "labs"
    page_css = "home.css" if home else "reading.css"
    suggestions = "".join(f'<button type="button" data-query="{term}">{term}</button>' for term in ("注意力", "KV 缓存", "LoRA", "多模态"))
    return f'''<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<meta name="color-scheme" content="light"><meta name="theme-color" content="#f8f8f5"><title>{h(title)} · MicroCortex</title>
<link rel="icon" type="image/png" href="favicon.png"><link rel="stylesheet" href="reader.css"><link rel="stylesheet" href="{page_css}"><script src="search-data.js" defer></script><script src="reader.js" defer></script></head>
<body class="{class_name}"><a class="skip" href="#main">跳到正文</a>{header(section, reading)}{content}
<footer class="footer"><div class="footer-inner"><span class="footer-name">{COMPASS}<span>MicroCortex <b>·</b> 一步一步学大模型</span></span><nav aria-label="页脚导航"><a href="guide.html">学习指南</a><a href="sources.html">资料索引</a><a href="{REPOSITORY}">GitHub 仓库</a></nav></div></footer>
<dialog id="search" aria-labelledby="search-title"><div class="search-shell"><div class="search-head"><h2 id="search-title">搜索全书</h2><button class="close-search" type="button" aria-label="关闭搜索"><span aria-hidden="true">×</span></button></div>
<label class="search-input"><span class="lens" aria-hidden="true"></span><input type="search" placeholder="搜索章节、术语或实验代码" aria-label="搜索关键词"></label><div class="search-suggestions"><span>常用术语</span>{suggestions}</div><p class="search-status" role="status"></p><div class="results"></div></div></dialog></body></html>'''


def chapter_nav(parts, current):
    blocks = []
    for part, docs in parts:
        links = []
        for doc in docs:
            selected = ' aria-current="page"' if doc is current else ''
            links.append(f'<a href="{h(doc.url)}"{selected}>{numbered_title(doc)}</a>')
        opened = ' open' if current in docs else ''
        blocks.append(f'<details{opened}><summary>{h(part)}</summary><div>{"".join(links)}</div></details>')
    appendices = (("guide.html", "学习指南"), ("labs.html", "实验手册"), ("sources.html", "资料索引"))
    links = []
    for url, name in appendices:
        selected = ' aria-current="page"' if url == current.url else ''
        links.append(f'<a href="{url}"{selected}>{name}</a>')
    opened = ' open' if not current.number else ''
    blocks.append(f'<details{opened}><summary>附录</summary><div>{"".join(links)}</div></details>')
    return '<nav class="chapter-nav" aria-label="教材章节">' + ''.join(blocks) + '</nav>'


def page_links(neighbours):
    links = []
    for doc, direction, label in zip(neighbours, ("prev", "next"), ("上一章", "下一章")):
        if doc:
            links.append(f'<a class="turn-{direction}" rel="{direction}" href="{h(doc.url)}">'
                         f'<small>{label} · 第 {h(doc.number)} 章</small><strong>{h(doc.title)}</strong></a>')
    return '<nav class="turn-page" aria-label="翻章">' + ''.join(links) + '</nav>'


def document_page(doc, parts, neighbours=None):
    nav = chapter_nav(parts, doc)
    contents = ''.join(f'<a href="#{h(ident)}">{h(title)}</a>' for ident, title in doc.toc)
    breadcrumb = h(doc.part) if doc.number else '附录'
    book_menu = f'<details class="book-menu"><summary>全书目录</summary>{nav}</details>'
    page_menu = f'<details class="page-menu"><summary>本页小节</summary><nav aria-label="跳至小节">{contents}</nav></details>' if contents else ''
    toc = f'<aside class="toc"><strong>本页小节</strong><nav aria-label="跳至小节">{contents}</nav></aside>' if contents else ''
    edition = f'<span class="chapter-tag">第 <b>{h(doc.number)}</b> 章</span>' if doc.number else ''
    labs = (f'<a class="chapter-labs" href="labs.html#chapter-{h(doc.number)}">配套实验'
            f'<span>{len(doc.lab_paths)}</span></a>') if doc.number and doc.lab_paths else ''
    marker = f'<div class="chapter-tools">{edition}{labs}</div>' if edition or labs else ''
    body = doc.body.replace('<table>', '<div class="reading-table" tabindex="0" role="region" aria-label="正文表格"><table>').replace('</table>', '</table></div>')
    variant = 'reading source-index' if doc.url == 'sources.html' else 'reading'
    return layout(doc.title, f'''<div class="reader-grid">
<aside class="side"><a class="side-home" href="index.html#curriculum">全书目录</a>{nav}</aside>
<main id="main" class="article-main"><div class="compact-navigation">{book_menu}{page_menu}</div>
<header class="article-head"><p class="trail"><a href="index.html">教材首页</a><span aria-hidden="true">/</span>{breadcrumb}</p>
{marker}<h1>{h(doc.title)}</h1></header>
<article class="prose">{body}</article>{page_links(neighbours) if neighbours else ''}</main>{toc}</div>''', variant)


def cover_diagram():
    """Compute a small masked dot-product attention matrix for the interactive cover."""
    words = ["这", "是", "一", "本", "好", "书"]
    queries = [(0.3, 1), (0.6, 0.2), (-0.4, 0.7), (1, 0.5), (-0.8, 0.8), (0.2, 1.2)]
    keys = [(1, 0), (-1, 1), (0, -1), (0.5, 1.8), (0.3, -1.4), (-0.5, 1.5)]
    column_labels = "".join(f'<b>{word}</b>' for word in words)
    rows = []
    initial_readout = ""
    for row, (query_x, query_y) in enumerate(queries):
        scores = [(query_x * x + query_y * y) / math.sqrt(2) for x, y in keys[:row + 1]]
        max_score = max(scores)
        exp_scores = [math.exp(score - max_score) for score in scores]
        denominator = sum(exp_scores)
        cells = []
        for column, key_word in enumerate(words):
            if column > row:
                cells.append('<i class="masked" aria-hidden="true"></i>')
                continue
            probability = exp_scores[column] / denominator
            readout = f'「{words[row]}」关注「{key_word}」的权重为 {probability:.3f}'
            selected = (row, column) == (len(words) - 1, 3)
            if selected:
                initial_readout = readout
            # Match the three stops on the legend, and keep tiny cell labels legible.
            mix = probability ** 0.65
            dark, middle, light = (32, 50, 102), (85, 119, 243), (232, 237, 255)
            if mix <= 0.52:
                low, high, fraction = dark, middle, mix / 0.52
            else:
                low, high, fraction = middle, light, (mix - 0.52) / 0.48
            color = [round(a + fraction * (b - a)) for a, b in zip(low, high)]
            linear = [((c / 255 + 0.055) / 1.055) ** 2.4 for c in color]
            luminance = sum(w * c for w, c in zip((0.2126, 0.7152, 0.0722), linear))
            ink = "#02040b" if luminance >= 0.182 else "#ffffff"
            cells.append(
                f'<button type="button" data-query="{row}" data-key="{column}" '
                f'data-weight="{h(readout)}" data-probability="{probability:.9f}" '
                f'aria-label="{h(readout)}" aria-pressed="{str(selected).lower()}" '
                f'style="--cell-bg:rgb({color[0]},{color[1]},{color[2]});--cell-ink:{ink}">{probability:.2f}</button>'
            )
        rows.append(f'<div class="matrix-row"><b>{words[row]}</b>{"".join(cells)}</div>')
    return f'''<figure class="diagram" aria-labelledby="matrix-title"><div class="diagram-header">
<div class="diagram-name"><i class="diagram-glyph" aria-hidden="true"></i><strong id="matrix-title">因果注意力矩阵</strong></div><code>softmax(QKᵀ/√d + M)</code></div>
<div class="diagram-main"><div class="attention-plot"><span class="column-axis">被关注的词 · K</span>
<span class="row-axis">查询 · Q</span><div class="matrix"><div class="matrix-row axis"><b></b>{column_labels}</div>{''.join(rows)}</div>
<div class="plot-key" aria-label="权重由低到高，斜纹表示未来位置"><span class="color-key"><i></i>权重由低到高</span><span class="mask-key"><i></i>未来位置</span></div>
</div></div><figcaption class="matrix-reading"><span class="matrix-label">选中权重</span>
<output id="matrix-hint" aria-live="polite">{h(initial_readout)}</output></figcaption></figure>'''


def home_page(parts, lab_count):
    docs = [doc for _, chapters in parts for doc in chapters]
    part_cards = []
    for index, (part, chapters) in enumerate(parts):
        if not chapters:
            continue
        rows = "".join(f'<a href="{doc.url}">{numbered_title(doc)}</a>' for doc in chapters)
        first, last = chapters[0].number, chapters[-1].number
        span = first if first == last else f"{first}–{last}"
        part_cards.append(f'''<section class="module tone-{index % 4}">
<div class="module-head"><div><p class="chapter-range">第 {h(span)} 章</p><h3>{h(part)}</h3></div>
<span class="module-mark" aria-hidden="true"><i></i><i></i><i></i></span></div><div class="module-rows">{rows}</div></section>''')
    return layout("一步一步学大模型", f'''<main id="main" class="home"><section class="hero" aria-labelledby="book-title">
<div class="hero-copy"><p class="cover-meta"><span>{len(docs)} 章</span><i aria-hidden="true"></i><span>{lab_count} 个 CPU 实验</span></p>
<h1 id="book-title"><span>一步一步</span><span>学大模型</span></h1>
<p class="cover-summary">从预测下一个词开始，跟着 MicroCortex 的代码，理解模型如何读取上下文、更新参数和生成文本。</p>
<div class="hero-actions"><a class="primary" href="{docs[0].url}">从第一章开始</a><a class="quiet" href="guide.html">学习指南</a></div></div>
{cover_diagram()}</section><section id="curriculum" class="curriculum" aria-labelledby="curriculum-title">
<div class="section-heading"><h2 id="curriculum-title">课程目录</h2><p>{len(part_cards)} 个学习单元</p></div>
<div class="modules">{''.join(part_cards)}</div></section></main>''', 'home-page')


def lab_files(directory):
    return sorted(p for p in directory.rglob('*') if p.is_file() and not any(part.startswith('.') or part == '__pycache__' for part in p.relative_to(directory).parts) and p.suffix != ".pyc")


def first_docstring(path):
    if path.suffix.lower() != ".py":
        return ""
    try:
        doc = ast.get_docstring(ast.parse(path.read_text(encoding="utf-8"))) or ""
    except (SyntaxError, UnicodeDecodeError):
        return ""
    return doc.splitlines()[0] if doc else ""


def lab_title(label, description=""):
    titles = {
        "01-tokens-and-loss.py": "从字节对合并到交叉熵",
        "01b-gradients.py": "用三种方法检查梯度",
        "02-causal-attention.py": "验证因果掩码与分组查询",
        "03-rope-and-cache.py": "核对 RoPE 与增量缓存",
        "04-tiny-decoder.py": "训练一个能复制前文的解码器",
        "05-efficient-architectures.py": "检验分块注意力、MLA、MoE 和 MTP",
        "06_pretraining.py": "训练与验证一个 Bigram 语言模型",
        "07_adaptation.py": "检查 SFT 掩码、LoRA 与蒸馏",
        "08_preferences.py": "比较 DPO、PPO 与 GRPO 的更新",
        "09_training_systems.py": "核对重计算和多进程梯度",
        "10_inference.py": "模拟解码采样、量化与缓存分页",
        "11-vision.py": "把图像 patch 接入文本序列",
        "11b-visual-qa.py": "训练一个能区分左右的图像问答器",
        "12-agents.py": "重放检索与工具调用",
        "13-evaluation.py": "用同一套题比较模型表现",
        "14-capstone.py": "从零训练并重载 MicroCortex",
        "15-model-reading.py": "测量共享权重与动态深度",
    }
    return titles.get(label, description.rstrip("。") or Path(label).stem)


def lab_page(files, context, docs):
    directory = context["labs"]
    out = context["out"]
    groups = {doc.part: [] for doc in docs}
    anchored = set()
    for file in files:
        label = file.relative_to(directory).as_posix()
        target = out / "labs" / label
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(file, target)
        url = "labs/" + quote(label)
        if label not in context["lab_urls"]:
            continue
        view = context["lab_urls"][label]
        desc = first_docstring(file)
        title = lab_title(label, desc)
        related = [doc for doc in docs if label in doc.lab_paths or file.name in doc.body]
        connections = ''.join(f'<a href="{h(doc.url)}">第 {h(doc.number)} 章<span> · {h(doc.title)}</span></a>' for doc in related)
        back = f'<div class="related">{connections}</div>' if connections else ""
        source = file.read_text(encoding="utf-8")
        preview = code_fragment(source, 'python')
        command = code_fragment(f"python3 textbook/labs/{label}\n", "bash")
        detail = f'''<main id="main" class="resource lab-detail">
<header class="resource-head"><p class="trail"><a href="index.html">教材首页</a><span aria-hidden="true">/</span><a href="labs.html">实验手册</a></p>
<h1>{h(title)}</h1><p class="resource-lead">{h(desc)}</p>{back}</header>
<section class="lab-run"><h2>运行实验</h2><p>从仓库或整套实验包的根目录执行。<a href="guide.html">安装实验环境</a></p>
<div class="prose">{command}</div></section>
<section class="lab-source"><div class="source-heading"><h2>Python 源码</h2><a class="quiet" href="{url}" download>下载 .py</a></div>
<p class="filename"><code>{h(label)}</code></p><div class="prose lab-code">{preview}</div></section></main>'''
        (out / view).write_text(layout(title, detail, 'lab-detail-page'), encoding='utf-8')
        anchors = ''.join(f'<span class="lab-anchor" id="chapter-{h(doc.number)}"></span>'
                          for doc in related if doc.number not in anchored)
        anchored.update(doc.number for doc in related)
        part = related[0].part if related else '其他实验'
        groups.setdefault(part, []).append(f'''<article class="lab-card">{anchors}{back}
<h3><a href="{view}">{h(title)}</a></h3><p>{h(desc)}</p>
<div class="lab-links"><a href="{view}">阅读源码</a><a class="download" href="{url}" download>下载 .py</a></div></article>''')
    if files:
        additions = []
        if (directory / "14-capstone.py").exists():
            additions.append(context["repo"] / CAPSTONE_MODEL)
        additions.extend(context["book"].glob("requirements*.txt"))
        with ZipFile(out / "labs.zip", "w", compression=ZIP_DEFLATED) as bundle:
            for file in sorted(files + additions):
                relative = file.relative_to(context["repo"]).as_posix()
                item = ZipInfo(relative, date_time=(2025,1,1,0,0,0))
                bundle.writestr(item, file.read_bytes(), compress_type=ZIP_DEFLATED)
    download = '<a class="primary" href="labs.zip" download>下载全部实验</a>' if files else ''
    contents, listing = [], []
    for i, (part, cards) in enumerate(groups.items(), 1):
        if cards:
            contents.append(f'<a href="#lab-part-{i}">{h(part)}</a>')
            listing.append(f'<section id="lab-part-{i}" class="lab-unit"><h2>{h(part)}</h2>'
                           f'<div class="lab-list">{"".join(cards)}</div></section>')
    return layout("实验手册", f'''<main class="resource lab-index" id="main">
<header class="resource-head"><p class="trail"><a href="index.html">教材首页</a><span aria-hidden="true">/</span>附录</p>
<h1>实验手册</h1><p class="resource-lead">按章节选一个实验，先预测结果，再用 Python 验证。下载整套实验后，可从解压目录执行各章的运行命令。</p>
<div class="lab-actions">{download}<a class="quiet" href="guide.html">环境安装</a></div></header>
<nav class="lab-jumps" aria-label="按单元浏览实验">{"".join(contents)}</nav>
{"".join(listing)}</main>''', 'labs-page')


def render_book(book, out, local_base, source_commit):
    files = sorted((book / "chapters").glob("[0-9][0-9]-*.md"))
    if not files:
        raise SystemExit(f"No chapter files found in {book / 'chapters'}")
    out.mkdir(parents=True, exist_ok=True)
    docs = [Document(p, p.stem+".html", p.name[:2]) for p in files]
    by_slug = {doc.path.stem:doc for doc in docs}
    catalog = json.loads((book / "catalog.json").read_text(encoding="utf-8-sig")) if (book / "catalog.json").exists() else {"parts":[{"title":"课程章节","chapters":list(by_slug)}]}
    parts = []
    for part in catalog["parts"]:
        chapters = [by_slug[slug] for slug in part["chapters"]]
        for doc in chapters:
            doc.part = part["title"]
        parts.append((part["title"], chapters))
    order = [doc for _, group in parts for doc in group]
    if sorted(doc.path for doc in order) != files:
        raise ValueError("Catalog must list every chapter exactly once.")
    extra = [Document(book/name, url) for name, url in APPENDICES.items()]
    lab_root = book / "labs"
    labs = lab_files(lab_root)
    urls = {}
    for path in labs:
        if path.suffix == ".py":
            relative = path.relative_to(lab_root)
            slug = "--".join(relative.with_suffix("").parts)
            urls[relative.as_posix()] = f"lab-{slug}.html"
    if len(set(urls.values())) != len(urls):
        raise ValueError("Experiment paths resolve to the same HTML page.")
    context = {"out":out, "local_base":local_base, "book":book, "repo":book.parent, "pages":{doc.path:doc for doc in docs+extra}, "labs":lab_root, "lab_urls":urls, "engine":markdown_engine()}
    context["source_commit"] = source_commit
    context["source_tree"] = source_tree(book.parent, source_commit)
    index = []
    for doc in docs + extra:
        parse_document(doc, context)
        for title, ident, content in doc.sections:
            index.append({"book":doc.title,"section":title,"url":doc.url+("#"+quote(ident) if ident else ""),"text":content})
    for i, doc in enumerate(order):
        neighbours = (order[i-1] if i else None, order[i+1] if i+1<len(order) else None)
        (out/doc.url).write_text(document_page(doc, parts, neighbours), encoding="utf-8")
    for doc in extra:
        (out/doc.url).write_text(document_page(doc, parts), encoding="utf-8")
    for file in labs:
        label = file.relative_to(lab_root).as_posix()
        if label in urls:
            index.append({"book":"实验手册","section":lab_title(label),"url":urls[label],"text":label + "\n" + file.read_text(encoding="utf-8")})
    (out/"labs.html").write_text(lab_page(labs, context, docs),encoding="utf-8")
    (out/"index.html").write_text(home_page(parts, len(urls)),encoding="utf-8")
    (out/"search-data.js").write_text("window.MICROCORTEX_INDEX="+json.dumps(index, ensure_ascii=False,separators=(',',':'))+";\n",encoding="utf-8")
    assets = ("reader.css", "home.css", "reading.css", "reader.js", "favicon.png")
    for asset in assets:
        shutil.copy2(WEB/asset, out/asset)
    # A returning reader should get the styles, scripts and index built with this page.
    versions = {name: sha256((out/name).read_bytes()).hexdigest()[:12] for name in (*assets, "search-data.js")}
    for page in out.glob("*.html"):
        head, body = page.read_text(encoding="utf-8").split("</head>", 1)
        for name, version in versions.items():
            head = head.replace(f'"{name}"', f'"{name}?v={version}"')
        page.write_text(head + "</head>" + body, encoding="utf-8")
    return len(docs), len(extra), len(urls)


def standalone_html(content):
    # The ZIP can be extracted anywhere. Keep archive links valid even with JS disabled.
    def use_archive_target(match):
        target = match.group(1)
        return re.sub(r'\bhref="[^"]*"', lambda _: f'href="{target}"', match.group(0), count=1)
    return re.sub(r'<a\b[^>]*\bdata-remote="([^"]+)"[^>]*>', use_archive_target, content)


def build(book, out, archive, source_commit=DEFAULT_SOURCE_COMMIT):
    if not re.fullmatch(r"[0-9a-fA-F]{40}", source_commit):
        raise ValueError("Use a full 40-character Git commit SHA for --source-commit.")
    source_commit = source_commit.lower()
    out.parent.mkdir(parents=True, exist_ok=True)
    archive.parent.mkdir(parents=True, exist_ok=True)
    if archive.is_relative_to(out):
        raise ValueError("Store the downloadable ZIP outside the static site.")
    with tempfile.TemporaryDirectory(prefix=".reader-build-", dir=out.parent) as tmp:
        stage = Path(tmp) / "site"
        chapters, appendices, experiments = render_book(book, stage, out, source_commit)
        assets = sorted(p.relative_to(stage) for p in stage.rglob("*") if p.is_file())
        staged_zip = Path(tmp) / "offline.zip"
        with ZipFile(staged_zip, "w", compression=ZIP_DEFLATED) as bundle:
            for rel in assets:
                path = stage / rel
                content = standalone_html(path.read_text(encoding="utf-8")).encode("utf-8") if path.suffix == ".html" else path.read_bytes()
                item = ZipInfo(rel.as_posix(), date_time=(2025,1,1,0,0,0))
                bundle.writestr(item, content, compress_type=ZIP_DEFLATED)
        previous = set()
        if archive.is_file():
            with ZipFile(archive) as earlier:
                previous = {Path(name) for name in earlier.namelist()}
        shutil.copytree(stage, out, dirs_exist_ok=True)
        for stale in previous.difference(assets):
            path = (out / stale).resolve()
            if path.is_relative_to(out) and path.is_file():
                path.unlink()
        shutil.copyfile(staged_zip, archive)
    print(f"Built {chapters} chapters, {appendices} appendices and {experiments} Python files in {out}")
    print(f"Original source links: {REPOSITORY}/tree/{source_commit}")
    print(f"Offline reader: {archive}")


if __name__ == "__main__":
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("--book", type=Path, default=WEB.parent)
    args.add_argument("--out", type=Path, default=WEB/"dist")
    args.add_argument("--archive", type=Path, help="ZIP output (defaults to a sibling of the site directory).")
    args.add_argument("--source-commit", default=DEFAULT_SOURCE_COMMIT, help="Full Git commit SHA containing the cited original materials.")
    options = args.parse_args()
    out = options.out.resolve()
    archive = options.archive.resolve() if options.archive else out.parent / "microcortex-offline.zip"
    build(options.book.resolve(), out, archive, options.source_commit)

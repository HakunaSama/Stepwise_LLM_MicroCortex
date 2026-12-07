"""Build the portable MicroCortex reader from the textbook Markdown and labs."""

import argparse
import ast
from collections import Counter
from dataclasses import dataclass, field
from hashlib import sha256
from html import escape, unescape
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
from xml.etree.ElementTree import tostring
from zipfile import ZipFile, ZipInfo, ZIP_DEFLATED

from latex2mathml.converter import convert_to_element
from markdown_it import MarkdownIt
from mdit_py_plugins.dollarmath import dollarmath_plugin
from pygments import highlight
from pygments.formatters import HtmlFormatter
from pygments.lexers import get_lexer_by_name
from pygments.util import ClassNotFound

if __package__:
    from .original_notes import discover_notes, note_directory, render_note
else:
    from original_notes import discover_notes, note_directory, render_note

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
    # Keep the author's whitespace in copied code without literal trailing spaces
    # or mixed indentation in the generated HTML source.
    formatted = re.sub(r"[ \t]+(?=\n)|(?<= )\t", lambda m: "".join(f"&#{ord(c)};" for c in m[0]), formatted)
    return f'<pre><code class="syntax" data-language="{h(language)}">{formatted}</code></pre>'


def normalize_math_relations(tex):
    """Accept typist arrows in math, without editing a TeX text argument."""
    relations = {
        "<->": r"\leftrightarrow", "↔": r"\leftrightarrow",
        "-->": r"\to", "->": r"\to", "→": r"\to",
        "<-": r"\leftarrow", "←": r"\leftarrow",
        "<=": r"\leq", "≤": r"\leq", ">=": r"\geq", "≥": r"\geq",
        "!=": r"\neq", "≠": r"\neq",
    }
    pattern = r"\\(?:text(?:normal|rm|sf|tt|bf|md|it|sl|sc|up)?|mbox|operatorname)\*?\s*\{|<->|-->|->|<-|<=|>=|!=|[→←≤≥≠↔]"
    chunks = []
    start = 0
    skip_until = 0
    for match in re.finditer(pattern, tex):
        if match.start() < skip_until:
            continue
        if match[0].startswith("\\"):
            depth = 1
            skip_until = len(tex)
            for brace in re.finditer(r"\\.|[{}]", tex[match.end():], re.DOTALL):
                if brace[0] == "{":
                    depth += 1
                elif brace[0] == "}":
                    depth -= 1
                    if not depth:
                        skip_until = match.end() + brace.end()
                        break
            continue
        chunks.extend((tex[start:match.start()], relations[match[0]] + " "))
        start = match.end()
    return "".join(chunks) + tex[start:]


def render_math(source, options):
    display = bool(options.get("display_mode"))
    # The pinned converter supports scoped color declarations and the split
    # environment. Preserve the scope of the equivalent LaTeX commands.
    tex = re.sub(r"\\textcolor\s*\{([^{}]+)\}\s*\{", r"{\\color{\1} ", source)
    tex = re.sub(r"\\(begin|end)\{aligned\}", r"\\\1{split}", tex)
    multiline_display = False
    if display:
        # A bare TeX line break maps to mspace, which browsers can lay out on
        # one line. Give multi-line derivations proper MathML table rows, while
        # leaving line breaks inside matrices and cases in their environments.
        depth = 0
        for marker in re.finditer(r"\\(?:begin|end)\{[^{}]+\}|\\\\|\\[{}]|[{}]", tex):
            part = marker.group()
            if part == "{" or part.startswith(r"\begin{"):
                depth += 1
            elif part == "}" or part.startswith(r"\end{"):
                depth -= 1
            elif part == r"\\" and depth == 0:
                tex = r"\begin{array}{l}" + tex + r"\end{array}"
                multiline_display = True
                break
    try:
        formula = convert_to_element(normalize_math_relations(tex), display="block" if display else "inline")
        if multiline_display:
            # This synthetic table only separates display equations. Its cells
            # should retain the surrounding display style, unlike matrix cells.
            formula.find(".//mtable").set("displaystyle", "true")
        for node in formula.iter():
            # latex2mathml stores some glyphs in the tree as numeric entity references.
            if node.text and "&" in node.text:
                node.text = unescape(node.text)
            if node.tag in {"msub", "msup", "msubsup"} and node[0].tag == "mo" and node[0].text == "lim":
                # The browser decides under/over versus side scripts from local
                # math style, including a compact numerator inside a display fraction.
                node.tag = {"msub": "munder", "msup": "mover", "msubsup": "munderover"}[node.tag]
                node[0].set("movablelimits", "true")
        return tostring(formula, encoding="unicode")
    except Exception as exc:
        raise ValueError(f"Invalid LaTeX formula {source!r}") from exc


def display_math_block(state, start, end, silent):
    """An explicit display delimiter can interrupt prose without a blank line."""
    if state.sCount[start] - state.blkIndent >= 4:
        return False
    line = state.src[state.bMarks[start] + state.tShift[start]:state.eMarks[start]].strip()
    if line.startswith("$$"):
        opening, closing = "$$", "$$"
    elif line.startswith(r"\["):
        opening, closing = r"\[", r"\]"
    else:
        return False
    chunks = [line[len(opening):]]
    last = start
    label = None
    while not chunks[-1].rstrip().endswith(closing):
        # Preserve the numbered block syntax accepted by the dollar-math plugin.
        if closing == "$$":
            numbered = re.search(r"\$\$\s*\(([^()<>\x22\x27]+)\)\s*$", chunks[-1])
            if numbered:
                label = "-".join(numbered[1].split())
                chunks[-1] = chunks[-1][:numbered.start()] + closing
                break
        last += 1
        if last >= end or (state.sCount[last] < state.blkIndent and not state.isEmpty(last)):
            return False
        text = state.src[state.bMarks[last] + state.tShift[last]:state.eMarks[last]]
        if text.lstrip().startswith(("```", "~~~")):
            return False
        chunks.append(text)
    if silent:
        return True
    chunks[-1] = chunks[-1].rstrip()[:-len(closing)]
    token = state.push("math_block_label" if label else "math_block", "math", 0)
    token.block = True
    token.map = [start, last + 1]
    token.content = "\n".join(chunks).strip()
    token.markup = opening
    if label:
        token.info = label
    state.line = last + 1
    return True


def parenthesized_inline_math(state, silent):
    if not state.src.startswith(r"\(", state.pos):
        return False
    close = re.search(r"(?<!\\)\\\)", state.src[state.pos + 2:state.posMax])
    if close is None or close.start() == 0:
        return False
    end = state.pos + 2 + close.start()
    if not silent:
        token = state.push("math_inline", "math", 0)
        token.content = state.src[state.pos + 2:end]
        token.markup = r"\("
    state.pos = end + 2
    return True


def markdown_engine():
    engine = MarkdownIt("commonmark", {"html": True, "highlight": code_fragment}).enable(["table", "strikethrough"])
    engine.use(dollarmath_plugin, renderer=render_math)
    engine.block.ruler.at("math_block", display_math_block, {"alt": ["paragraph", "reference", "blockquote", "list"]})
    engine.inline.ruler.before("escape", "math_parens", parenthesized_inline_math)
    original_fence = engine.renderer.rules["fence"]

    def render_fence(tokens, idx, options, env):
        token = tokens[idx]
        if token.info.strip() == "math":
            return '<div class="math block">\n' + render_math(token.content, {"display_mode": True}) + '\n</div>\n'
        return original_fence(tokens, idx, options, env)

    engine.renderer.rules["fence"] = render_fence
    return engine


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


DESTINATIONS = (
    ("curriculum", "课程目录", "index.html#curriculum"),
    ("guide", "学习指南", "guide.html"),
    ("labs", "实验手册", "labs.html"),
    ("sources", "资料索引", "sources.html"),
)
OFFLINE_URL = "https://raw.githubusercontent.com/HakunaSama/Stepwise_LLM_MicroCortex/master/textbook/web/microcortex-offline.zip"


def navigation_link(key, label, url, active, icon=False):
    current = ' aria-current="location"' if key == active else ''
    glyph = f'<i class="nav-icon ic-{key}" aria-hidden="true"></i>' if icon else ''
    return f'<a href="{h(url)}"{current}>{glyph}{h(label)}</a>'


def brand():
    return f'<a class="brand" href="index.html" aria-label="MicroCortex 首页">{COMPASS}<span>MicroCortex</span></a>'


def search_button():
    return ('<button class="search-open" type="button" aria-label="搜索全书" title="搜索全书 (/)" aria-haspopup="dialog">'
            '<span class="lens" aria-hidden="true"></span><span>搜索全书</span><kbd>/</kbd></button>')


def rail_sections(parts):
    sections = []
    for title, chapters in parts:
        links = ''.join(f'<a href="{h(doc.url)}">{numbered_title(doc)}</a>' for doc in chapters)
        sections.append(f'<section class="rail-group"><h2>{h(title)}</h2>{links}</section>')
    return ''.join(sections)


def sidebar(section, groups):
    links = [navigation_link(*item, section, icon=True) for item in DESTINATIONS]
    github = navigation_link("github", "GitHub 仓库", REPOSITORY, section, icon=True)
    return f'''<aside class="docs-rail"><div class="rail-head">{brand()}{search_button()}</div>
<nav class="rail-scroll" aria-label="全书导航"><div class="rail-start">{''.join(links[:2])}</div>{groups}</nav>
<nav class="rail-bottom" aria-label="教材资源">{''.join(links[2:])}{github}</nav></aside>'''


def header(section, docs_mode, show_progress, groups):
    nav = ''.join(navigation_link(*item, section) for item in DESTINATIONS)
    menu = f'''<details class="mobile-nav"><summary class="mobile-nav-trigger" aria-label="网站导航"><span class="menu-glyph" aria-hidden="true"></span>导航</summary>
<nav aria-label="移动端主导航"><div class="mobile-links">{nav}</div>{groups}</nav></details>'''
    if docs_mode:
        label = {"curriculum": "教材首页", "labs": "实验手册", "sources": "资料索引"}[section]
        return f'''<header class="mast docs-mast"><div class="mast-inner">{brand()}<span class="current-place">{label}</span>
<div class="mast-tools">{search_button()}<a class="offline-link" href="{OFFLINE_URL}"><span class="download-symbol" aria-hidden="true">↓</span>离线阅读</a>{menu}</div></div></header>'''
    progress = '<div class="reading-progress" role="progressbar" aria-label="本页阅读进度" aria-valuemin="0" aria-valuemax="100" aria-valuenow="0"><span></span></div>' if show_progress else ''
    return f'''<header class="mast journal-mast"><div class="mast-inner">{brand()}<nav class="top-nav" aria-label="主导航">{nav}</nav>
<div class="mast-tools">{search_button()}{menu}</div></div>{progress}</header>'''


def layout(title, content, class_name="", parts=()):
    classes = class_name.split()
    home = "home-page" in classes
    docs_mode = any(cls in classes for cls in ("home-page", "source-index", "labs-page"))
    reading = "reading" in classes and not docs_mode
    if "source-index" in classes or "original-note" in classes:
        section = "sources"
    elif "labs-page" in classes or "lab-detail-page" in classes:
        section = "labs"
    else:
        section = "guide" if title == "怎样使用这本书" else "curriculum"
    page_css = "home.css" if home else "reading.css"
    groups = rail_sections(parts) if docs_mode else ''
    mast = header(section, docs_mode, reading, groups)
    footer = f'''<footer class="footer"><div class="footer-inner"><span class="footer-name">{COMPASS}MicroCortex</span>
<nav aria-label="页脚导航"><a href="guide.html">学习指南</a><a href="sources.html">资料索引</a><a href="{REPOSITORY}">GitHub 仓库</a></nav></div></footer>'''
    body = mast + content + footer
    if docs_mode:
        body = sidebar(section, groups) + '<div class="docs-workspace">' + body + '</div>'
    suggestions = "".join(f'<button type="button" data-query="{term}">{term}</button>' for term in ("注意力", "KV 缓存", "LoRA", "多模态"))
    return f'''<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<meta name="color-scheme" content="{'dark' if docs_mode else 'light'}"><meta name="theme-color" content="{'#090a0b' if docs_mode else '#102d39'}"><title>{h(title)} · MicroCortex</title>
<link rel="icon" type="image/png" href="favicon.png"><link rel="stylesheet" href="reader.css"><link rel="stylesheet" href="{page_css}"><script src="search-data.js" defer></script><script src="reader.js" defer></script></head>
<body class="{class_name} {'docs-shell' if docs_mode else 'journal-shell'}"><a class="skip" href="#main">跳到正文</a>{body}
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


def opening_figure(number):
    if number == "01":
        return """<figure class="article-figure shift-figure">
<div class="shift-chart" role="img" aria-label="三个位置的训练配对分别是起预测春、春预测雨、雨预测终。">
<div class="shift-row" aria-hidden="true"><span>位置</span><small>0</small><small>1</small><small>2</small></div>
<div class="shift-row" aria-hidden="true"><span>输入 X</span><b>起</b><b>春</b><b>雨</b></div>
<div class="shift-row shift-arrows" aria-hidden="true"><span></span><i>↓</i><i>↓</i><i>↓</i></div>
<div class="shift-row targets" aria-hidden="true"><span>目标 Y</span><b>春</b><b>雨</b><b>终</b></div></div>
<figcaption>把「起 春 雨 终」错开一格。读到「春」时，对应列要预测的是「雨」。</figcaption></figure>"""
    if number == "02":
        return """<figure class="article-figure attention-figure">
<div class="attn-example" role="img" aria-label="第一行只看见位置零，权重为一。第二行两个权重为 0.269 和 0.731，分别乘值 2 与 8，输出约为 6.386。">
<div class="attn-grid" aria-hidden="true"><span></span><small>来源 0</small><small>来源 1</small><small>输出</small>
<span>查询 0</span><b class="mass-full">1.000</b><b class="mass-none">屏蔽</b><i>2.000</i>
<span>查询 1</span><b class="mass-low">0.269</b><b class="mass-high">0.731</b><i>6.386</i></div></div>
<figcaption>两处来源的值分别是 2 和 8。每行查询用自己的权重混合可见的值，遮住未来位置后，第一行只能读到 2。</figcaption></figure>"""
    return ""


def document_page(doc, parts, neighbours=None):
    body = doc.body.replace('<table>', '<div class="reading-table" tabindex="0" role="region" aria-label="正文表格"><table>').replace('</table>', '</table></div>')
    if doc.url == 'sources.html':
        return layout(doc.title, f'''<main id="main" class="article-main index-article">
<header class="resource-head"><h1>{h(doc.title)}</h1></header><article class="prose">{body}</article></main>''', 'source-index', parts=parts)

    contents = ''.join(f'<a href="#{h(ident)}">{h(title)}</a>' for ident, title in doc.toc)
    book_menu = f'<details class="book-menu" name="reader-menu"><summary>全书目录</summary>{chapter_nav(parts, doc)}</details>'
    page_menu = f'<details class="page-menu" name="reader-menu"><summary>本页小节</summary><nav class="toc" aria-label="跳至小节">{contents}</nav></details>' if contents else ''
    if doc.number:
        chapter = f'<div><dt>章节</dt><dd>第 {h(doc.number)} 章</dd></div><div><dt>单元</dt><dd>{h(doc.part)}</dd></div>'
    else:
        chapter = '<div><dt>栏目</dt><dd>学习指南</dd></div>'
    labs = (f'<div><dt>实践</dt><dd><a class="chapter-labs" href="labs.html#chapter-{h(doc.number)}">'
            f'{len(doc.lab_paths)} 个配套实验</a></dd></div>') if doc.number and doc.lab_paths else ''
    # Place the diagram directly after the introduction, keeping every source paragraph and anchor.
    figure = opening_figure(doc.number)
    if figure and '</p>' in body:
        body = body.replace('</p>', '</p>' + figure, 1)
    return layout(doc.title, f'''<div class="reader-grid"><main id="main" class="article-main">
<header class="article-head"><h1>{h(doc.title)}</h1>
<div class="article-meta"><dl>{chapter}{labs}</dl>
<nav class="compact-navigation" aria-label="阅读目录">{book_menu}{page_menu}</nav></div></header>
<article class="prose">{body}</article>{page_links(neighbours) if neighbours else ''}</main></div>''', 'reading', parts=parts)


def cover_diagram():
    """Compute the six masked attention rows shown in the chapter directory."""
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
            gray = round(47 + 191 * probability ** 0.65)
            ink = "#0a0a0b" if gray >= 123 else "#ffffff"
            cells.append(
                f'<button type="button" data-query="{row}" data-key="{column}" '
                f'data-weight="{h(readout)}" data-probability="{probability:.9f}" '
                f'aria-label="{h(readout)}" aria-pressed="{str(selected).lower()}" '
                f'style="--cell-bg:rgb({gray},{gray},{gray});--cell-ink:{ink}">{probability:.2f}</button>'
            )
        rows.append(f'<div class="matrix-row"><b>{words[row]}</b>{"".join(cells)}</div>')
    return f'''<figure class="directory-demo" aria-labelledby="matrix-title">
<figcaption><h2 id="matrix-title">因果注意力矩阵</h2>
<p>用「这是一本好书」读一行注意力。每个词只能关注自己和前面的词，斜纹表示尚未出现的位置。</p>
<code>softmax(QKᵀ/√d + M)</code><p class="matrix-instructions">选择色块或使用方向键查看权重。</p>
<output id="matrix-hint" aria-live="polite">{h(initial_readout)}</output></figcaption>
<div class="attention-plot"><span class="column-axis">被关注的词 · K</span><span class="row-axis">查询 · Q</span>
<div class="matrix"><div class="matrix-row axis"><b></b>{column_labels}</div>{''.join(rows)}</div>
<span class="weight-scale"><i></i>权重由低到高</span></div></figure>'''


def home_page(parts, lab_count):
    docs = [doc for _, chapters in parts for doc in chapters]
    # A chapter's examples determine its card artwork and summary, even if the units are reordered.
    unit_previews = {
        "01-tokens-and-loss": (
            "从分词和注意力开始，搭建一个能预测下一词的解码器。",
            '<path d="m4 11 12-6 12 6-12 6z M4 16l12 6 12-6 M4 21l12 6 12-6"/>',
        ),
        "06-pretraining": (
            "从预训练到偏好对齐，追踪参数更新和推理开销。",
            '<path d="M4 5v22h24 M7 8c4 0 4 7 8 7s4 6 10 6"/><circle cx="7" cy="8" r="1.7"/><circle cx="15" cy="15" r="1.7"/><circle cx="25" cy="21" r="1.7"/>',
        ),
        "11-vision": (
            "让模型读取图像、检索资料、调用工具，并评估回答。",
            '<rect x="3.5" y="6" width="17.5" height="15.5" rx="2"/><path d="m5 19 5-5 3 3 3-4 4 4 M23 11h3.5a2 2 0 0 1 2 2v9a2 2 0 0 1-2 2h-2v3l-4.5-3h-5"/><circle cx="9" cy="11" r="1.2"/>',
        ),
        "14-capstone": (
            "复现 MicroCortex 实验，再用可检验的问题阅读论文。",
            '<path d="M4 6c4-1 8 0 12 3 4-3 8-4 12-3v18c-4-1-8 0-12 3-4-3-8-4-12-3z M16 9v18 M7.5 11c2 .1 3.8.8 5.2 1.7 M7.5 15c2 .1 3.8.8 5.2 1.7 M20 12.8l4.7-1.6"/>',
        ),
    }
    cards, groups = [], []
    for part, chapters in parts:
        if not chapters:
            continue
        first, last = chapters[0], chapters[-1]
        group_id = f"unit-{h(first.number)}"
        span = first.number if first is last else f"{first.number}–{last.number}"
        preview = unit_previews.get(first.path.stem)
        description, drawing = preview or (first.title, '<path d="M5 6h22v20H5z M9 12h14 M9 17h10"/>')
        illustration = f'<svg class="unit-illustration" viewBox="0 0 32 32" aria-hidden="true" focusable="false">{drawing}</svg>'
        cards.append(f'''<a class="unit-card" href="#{group_id}">{illustration}<h3>{h(part)}</h3><p>{h(description)}</p></a>''')
        links = "".join(f'<li><a href="{h(doc.url)}">{numbered_title(doc)}</a></li>' for doc in chapters)
        groups.append(f'''<section class="unit-chapters" id="{group_id}" aria-labelledby="{group_id}-title">
<div class="unit-list-heading"><h3 id="{group_id}-title">{h(part)}</h3><span>第 {h(span)} 章</span></div><ol>{links}</ol></section>''')
    return layout("一步一步学大模型", f'''<main id="main" class="home">
<header class="directory-intro"><h1 id="book-title">一步一步学大模型</h1>
<p>通过 {len(docs)} 章教材和 {lab_count} 个 CPU 实验，跟随 MicroCortex 的代码，学习大模型的结构、训练与应用。</p>
<nav class="directory-start" aria-label="开始学习"><a class="start-reading" href="{h(docs[0].url)}">从第一章开始</a><a href="guide.html">学习指南</a></nav></header>
<section class="unit-overview" aria-labelledby="units-title"><h2 id="units-title">学习单元</h2><div class="unit-cards">{''.join(cards)}</div></section>
<section class="directory-chapters" id="curriculum" aria-labelledby="curriculum-title"><h2 id="curriculum-title">章节目录</h2><div class="chapter-groups">{''.join(groups)}</div></section>
{cover_diagram()}</main>''', "home-page", parts=parts)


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
<header class="article-head resource-head"><h1>{h(title)}</h1>
<div class="article-meta"><dl><div><dt>栏目</dt><dd><a href="labs.html">实验手册</a></dd></div>
<div><dt>配套章节</dt><dd>{back}</dd></div></dl></div></header><p class="resource-lead">{h(desc)}</p>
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
<header class="resource-head"><h1>实验手册</h1><p class="resource-lead">按章节选一个实验，先预测结果，再用 Python 验证。下载整套实验后，可从解压目录执行各章的运行命令。</p>
<div class="lab-actions">{download}<a class="quiet" href="guide.html">环境安装</a></div></header>
<nav class="lab-jumps" aria-label="按单元浏览实验">{"".join(contents)}</nav>
{"".join(listing)}</main>''', 'labs-page', parts=context['parts'])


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
    context["parts"] = parts
    context["source_commit"] = source_commit
    context["source_tree"] = source_tree(book.parent, source_commit)
    note_engine = markdown_engine()
    # Notes contain printed tensor representations and arbitrary original text.
    # Keep their literal angle brackets while still rendering Markdown images and MathML.
    note_engine.options["html"] = False
    originals = discover_notes(book.parent / "notes", note_engine, inline_text)
    context["pages"].update({note.path: note for note in originals})
    index = []
    for doc in docs + extra:
        parse_document(doc, context)
        for title, ident, content in doc.sections:
            index.append({"book":doc.title,"section":title,"url":doc.url+("#"+quote(ident) if ident else ""),"text":content})
    for i, doc in enumerate(order):
        neighbours = (order[i-1] if i else None, order[i+1] if i+1<len(order) else None)
        (out/doc.url).write_text(document_page(doc, parts, neighbours), encoding="utf-8")
    for doc in extra:
        if doc.url == "sources.html" and originals:
            shortcuts = ('<nav class="original-note-jumps" aria-label="资料索引入口">'
                         '<a href="#original-notes">含公式的原始笔记</a> · '
                         '<a href="#directory-map">39 项旧目录与现址对照</a></nav>')
            doc.body = shortcuts + note_directory(originals) + '<h2 id="directory-map">旧目录与现址对照</h2>' + doc.body
        (out/doc.url).write_text(document_page(doc, parts), encoding="utf-8")
    for note in originals:
        original_path = note.path.relative_to(book.parent).as_posix()
        tree = context["source_tree"]
        if tree is not None and tree.get(original_path) != "blob":
            raise ValueError(f"{original_path} is missing at the cited source commit {source_commit}")
        source_url = f"{REPOSITORY}/blob/{source_commit}/{quote(original_path)}"
        page, entries = render_note(
            note, note_engine, lambda doc, token, attr: href_for(doc, token, attr, context),
            heading_id, inline_text, lambda html: PlainText().read(html), source_url, layout,
        )
        (out / note.url).write_text(page, encoding="utf-8")
        index.extend(entries)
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
    pages = sorted(out.glob("*.html"))
    edition = sha256("".join(versions.values()).encode("ascii"))
    for page in pages:
        edition.update(page.read_bytes())
    revision = edition.hexdigest()[:12]
    for page in pages:
        head, body = page.read_text(encoding="utf-8").split("</head>", 1)
        for name, version in versions.items():
            head = head.replace(f'"{name}"', f'"{name}?v={version}"')
        page.write_text(f'{head}<meta name="reader-edition" content="{revision}"></head>{body}', encoding="utf-8")
    return len(docs), len(extra), len(urls), len(originals)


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
        chapters, appendices, experiments, originals = render_book(book, stage, out, source_commit)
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
    print(f"Built {chapters} chapters, {appendices} appendices, {originals} notes and {experiments} experiments in {out}")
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

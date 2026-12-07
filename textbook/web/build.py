"""Build the portable MicroCortex reader from the textbook Markdown and labs."""

import argparse
import ast
from collections import Counter
from dataclasses import dataclass, field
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


def header():
    return f'''<header class="mast"><div class="mast-inner">
<a class="brand" href="index.html" aria-label="MicroCortex 首页">{COMPASS}MicroCortex</a>
<nav class="top-nav" aria-label="主导航"><a href="index.html#curriculum">课程目录</a><a href="labs.html">实验手册</a><a href="sources.html">资料索引</a></nav>
<button class="search-open" type="button" aria-label="搜索全书"><span class="lens" aria-hidden="true"></span><span>搜索全书</span><kbd>/</kbd></button>
</div></header>'''


def layout(title, content, class_name=""):
    return f'''<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<meta name="color-scheme" content="light"><meta name="theme-color" content="#f9faf8"><title>{h(title)} · MicroCortex</title>
<link rel="icon" href="data:,"><link rel="stylesheet" href="reader.css"><script src="search-data.js" defer></script><script src="reader.js" defer></script></head>
<body class="{class_name}"><a class="skip" href="#main">跳到正文</a>{header()}{content}
<footer class="footer"><span>MicroCortex · 一步一步学大模型</span><a href="index.html#curriculum">课程目录</a><a href="guide.html">学习指南</a><a href="sources.html">资料索引</a><a href="{REPOSITORY}">GitHub 仓库</a></footer>
<dialog id="search" aria-labelledby="search-title"><div class="search-head"><h2 id="search-title">搜索全书</h2><button class="close-search" type="button" aria-label="关闭搜索">关闭</button></div>
<label class="search-input"><span class="lens" aria-hidden="true"></span><input type="search" placeholder="输入术语、章节或代码" aria-label="搜索关键词"></label><p class="search-status" role="status"></p><div class="results"></div></dialog></body></html>'''


def chapter_nav(parts, current):
    blocks = []
    for part, docs in parts:
        links = ''.join(f'<a href="{doc.url}"' + (' aria-current="page"' if doc is current else '') + f'>{numbered_title(doc)}</a>' for doc in docs)
        blocks.append(f'<section><h3>{h(part)}</h3>{links}</section>')
    return '<div class="chapter-nav">' + ''.join(blocks) + '<section><h3>附录</h3><a href="guide.html">学习指南</a><a href="labs.html">实验手册</a><a href="sources.html">资料索引</a></section></div>'


def page_links(neighbours):
    labels = ("上一章", "下一章")
    return '<nav class="turn-page" aria-label="翻章">' + ''.join(
        f'<a href="{doc.url}"><small>{labels[i]}</small><strong>{h(doc.title)}</strong></a>' if doc else '<span></span>'
        for i, doc in enumerate(neighbours)) + '</nav>'


def document_page(doc, parts, neighbours=None):
    nav = chapter_nav(parts, doc)
    contents = ''.join(f'<a href="#{h(ident)}">{h(title)}</a>' for ident, title in doc.toc)
    breadcrumb = (f'第 {h(doc.number)} 章<span>/</span>{h(doc.part)}' if doc.number else '附录')
    mobile = f'<details class="book-menu"><summary>全书目录</summary>{nav}</details>'
    toc = f'<aside class="toc"><strong>本页目录</strong>{contents}</aside>' if contents else ''
    mini_toc = f'<details class="page-menu"><summary>本页目录</summary><div>{contents}</div></details>' if contents else ''
    return layout(doc.title, f'''<div class="reader-grid">
<aside class="side"><a class="side-home" href="index.html#curriculum">课程目录</a>{nav}</aside>
<main id="main" class="article-main">{mobile}<div class="article-head"><p class="trail"><a href="index.html">教材首页</a><span>/</span>{breadcrumb}</p><h1>{h(doc.title)}</h1></div>{mini_toc}
<article class="prose">{doc.body}</article>{page_links(neighbours) if neighbours else ''}</main>{toc}</div>''', 'reading')


def cover_diagram():
    # Each causal row sums to one. Scores come from a small, fixed dot-product example.
    words = ["这", "是", "一", "本", "好", "书"]
    q = [(0.3,1), (0.6,0.2), (-0.4,0.7), (1,0.5), (-0.8,0.8), (0.2,1.2)]
    k = [(1,0), (-1,1), (0,-1), (0.5,1.8), (0.3,-1.4), (-0.5,1.5)]
    rows = []
    for r, query in enumerate(q):
        scores = [math.exp((query[0]*a+query[1]*b)/math.sqrt(2)) for a,b in k[:r+1]]
        weights = [s/sum(scores) for s in scores]
        cells = []
        for c, word in enumerate(words):
            if c > r:
                cells.append('<i class="masked" aria-hidden="true"></i>')
            else:
                p = weights[c]
                info = f'「{words[r]}」关注「{word}」的权重为 {p:.2f}'
                cells.append(f'<button type="button" data-weight="{h(info)}" aria-label="{h(info)}" title="{h(info)}" style="--strength:{0.09 + p**0.72*0.88:.3f}"></button>')
        rows.append(f'<div class="matrix-row"><b>{words[r]}</b>{"".join(cells)}</div>')
    axis = '<div class="matrix-row axis"><b></b>'+''.join(f'<b>{word}</b>' for word in words)+'</div>'
    return f'''<figure class="diagram"><div class="diagram-header"><span>因果注意力</span><code>softmax(QKᵀ/√d + M)</code></div>
<div class="diagram-main"><div class="matrix">{axis}{''.join(rows)}</div><div class="scale"><span>高</span><i></i><span>低</span></div></div>
<figcaption id="matrix-hint" aria-live="polite">行是当前位置，列是被关注的词。点击色块查看权重。</figcaption></figure>'''


def home_page(parts, lab_count):
    docs = [doc for _, ds in parts for doc in ds]
    part_cards = []
    for part, chapters in parts:
        rows = ''.join(f'<a href="{doc.url}">{numbered_title(doc)}</a>' for doc in chapters)
        part_cards.append(f'<section class="module"><h3>{h(part)}</h3><div class="module-rows">{rows}</div></section>')
    return layout("一步一步学大模型", f'''<main id="main" class="home"><div class="hero">
<div class="hero-copy"><div class="cover-label">MicroCortex 学习手册</div><h1>一步一步<br><em>学大模型</em></h1>
<p>从预测下一个词开始，读懂模型的结构、训练与生成，再用代码检验每一步。</p>
<div class="hero-actions"><a class="primary" href="{docs[0].url}">从第一章开始</a><a class="quiet" href="guide.html">学习指南</a></div></div>{cover_diagram()}</div>
<section id="curriculum" class="curriculum"><div class="section-heading"><h2>课程目录</h2><p>{len(parts)} 个单元 <span> / </span> {len(docs)} 章 <span> / </span> {lab_count} 个 Python 实验文件</p></div>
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


def lab_page(files, context, docs):
    directory = context["labs"]
    out = context["out"]
    listing = []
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
        related = [doc for doc in docs if label in doc.lab_paths or file.name in doc.body]
        connections = ''.join(f'<a href="{doc.url}">{h(doc.title)}</a>' for doc in related)
        source = file.read_text(encoding="utf-8")
        preview = code_fragment(source, 'python')
        back = f'<div class="related"><b>配套章节</b>{connections}</div>' if connections else ""
        (out / view).write_text(layout(label, f'''<main id="main" class="resource"><p class="trail"><a href="labs.html">实验手册</a></p><h1 class="filename">{h(label)}</h1><p>{h(desc)}</p>{back}<a class="primary" href="{url}" download>下载源文件</a><div class="prose lab-code">{preview}</div></main>'''), encoding='utf-8')
        listing.append(f'<article class="lab-card"><h2><a href="{view}">{h(label)}</a></h2><p>{h(desc)}</p>{back}<a class="download" href="{url}" download>下载 .py</a></article>')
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
    return layout("实验手册", f'''<main class="resource" id="main"><p class="trail"><a href="index.html">教材首页</a><span>/</span>附录</p><h1>实验手册</h1><p>按章阅读代码，或下载全套实验。解压后从解压目录执行教材中的命令。环境安装见<a href="guide.html">学习指南</a>。</p>{download}<div class="lab-list">{''.join(listing)}</div></main>''')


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
            index.append({"book":"实验手册","section":label,"url":urls[label],"text":file.read_text(encoding="utf-8")})
    (out/"labs.html").write_text(lab_page(labs, context, docs),encoding="utf-8")
    (out/"index.html").write_text(home_page(parts, len(urls)),encoding="utf-8")
    (out/"search-data.js").write_text("window.MICROCORTEX_INDEX="+json.dumps(index, ensure_ascii=False,separators=(',',':'))+";\n",encoding="utf-8")
    for asset in ("reader.css","reader.js"):
        shutil.copy2(WEB/asset, out/asset)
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

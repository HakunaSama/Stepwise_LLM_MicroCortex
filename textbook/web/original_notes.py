"""Discover and typeset the formula-bearing Markdown notes in this repository."""

from collections import Counter, defaultdict
from dataclasses import dataclass, field
from hashlib import sha256
from html import escape
from pathlib import Path
import re
from urllib.parse import quote

from markdown_it.token import Token

# A README that starts directly with the author's prose still needs a usable page title.
README_TITLES = {
    "3MOCO": "MoCo 对比学习",
    "4ALBEF": "ALBEF 图文表征学习",
    "evaluation": "大模型评价指标",
    "gpt": "GPT 系列",
    "gradient-checkpointing": "梯度检查点",
    "llama": "Llama 系列",
    "lora": "LoRA 低秩适配",
    "multi-head-latent-attention": "多头潜变量注意力（MLA）",
    "multi-token-prediction": "多 Token 预测（MTP）",
}

CATEGORY_ORDER = ("数学与基础", "模型架构", "训练与对齐", "推理与系统", "多模态与智能体", "评估与论文")


@dataclass
class OriginalNote:
    path: Path
    url: str
    title: str
    category: str
    tokens: list
    env: dict
    lab_paths: set = field(default_factory=set)


def walk_tokens(tokens):
    for token in tokens:
        yield token
        if token.children:
            yield from walk_tokens(token.children)


def contains_math(tokens):
    return any(
        token.type.startswith("math_") or (token.type == "fence" and token.info.strip() == "math")
        for token in walk_tokens(tokens)
    )


def link_bare_references(tokens, engine):
    """Keep the source notes' inline HTTP references clickable without touching code or existing links."""
    for inline in tokens:
        if inline.type != "inline":
            continue
        children, linked = [], False
        for child in inline.children or []:
            if child.type == "link_open":
                linked = True
            elif child.type == "link_close":
                linked = False
            if linked or child.type != "text" or "http" not in child.content:
                children.append(child)
                continue
            start = 0
            for match in re.finditer(r"https?://[^\s<>()\[\]，。；、！？「」]+", child.content):
                url = match.group().rstrip(".,:;!?")
                href = engine.normalizeLink(url)
                if not engine.validateLink(href):
                    continue
                if match.start() > start:
                    children.append(Token("text", "", 0, content=child.content[start:match.start()]))
                children.append(Token("link_open", "a", 1, attrs={"href": href}))
                children.append(Token("text", "", 0, content=url))
                children.append(Token("link_close", "a", -1))
                start = match.start() + len(url)
            if start < len(child.content):
                children.append(Token("text", "", 0, content=child.content[start:]))
        inline.children = children


def title_of(path, tokens, inline_text):
    if not path.stem.lower().startswith("readme"):
        return path.stem
    if path.stem.lower() == "readme" and path.parent.name in README_TITLES:
        return README_TITLES[path.parent.name]
    for index, token in enumerate(tokens[:-1]):
        if token.type == "heading_open" and token.tag == "h1":
            return inline_text(tokens[index + 1])
    return path.parent.name


def stable_url(relative):
    # Use the full relative path as identity, independent of content and discovery order.
    path_label = relative.parent.name if relative.stem.lower().startswith("readme") else relative.stem
    stem = re.sub(r"[^a-z0-9]+", "-", path_label.lower()).strip("-") or "math"
    digest = sha256(relative.as_posix().encode("utf-8")).hexdigest()[:12]
    return f"note-{stem}-{digest}.html"


def discover_notes(directory, engine, inline_text):
    notes = []
    for path in sorted(directory.rglob("*.md")):
        env = {}
        tokens = engine.parse(path.read_text(encoding="utf-8-sig"), env)
        if contains_math(tokens):
            link_bare_references(tokens, engine)
            relative = path.relative_to(directory)
            category = relative.parts[0] if len(relative.parts) > 1 else "其他笔记"
            notes.append(OriginalNote(path, stable_url(relative), title_of(path, tokens, inline_text), category, tokens, env))
    return notes


def category_id(category):
    return "note-group-" + quote(category, safe="").replace("%", "").lower()


def note_directory(notes):
    if not notes:
        return ""
    grouped = defaultdict(list)
    for note in notes:
        grouped[note.category].append(note)
    categories = [name for name in CATEGORY_ORDER if name in grouped]
    categories.extend(sorted(set(grouped) - set(categories)))
    jumps, groups = [], []
    for category in categories:
        ident = category_id(category)
        jumps.append(f'<a href="#{ident}">{escape(category)}</a>')
        items = "".join(
            f'<li><a href="{note.url}">{escape(note.title)}</a></li>'
            for note in sorted(grouped[category], key=lambda note: note.title.casefold())
        )
        groups.append(f'<section id="{ident}"><h3>{escape(category)}</h3><ul>{items}</ul></section>')
    return (f'<section class="original-note-index" aria-labelledby="original-notes"><h2 id="original-notes">含公式的原始笔记</h2>'
            f'<p>按主题阅读 {len(notes)} 篇原笔记。正文保留原稿的推导和配图，每篇均可追溯到对应版本的源文件。</p>'
            f'<nav class="original-note-jumps" aria-label="按主题浏览原始笔记">{" · ".join(jumps)}</nav>'
            f'<div class="original-note-groups">{"".join(groups)}</div></section>')


def render_note(note, engine, rewrite_link, heading_id, inline_text, plain_text, source_url, layout):
    # Keep the author's heading levels relative to each other under the page's title.
    tokens = note.tokens
    if (len(tokens) >= 3 and tokens[0].type == "heading_open" and tokens[0].tag == "h1"
            and inline_text(tokens[1]).strip() == note.title):
        tokens = tokens[3:]
    has_h1 = any(token.type == "heading_open" and token.tag == "h1" for token in tokens)
    used_ids = Counter()
    headings = []
    sections = []
    current_title, current_id, start = note.title, "", 0
    for index, token in enumerate(tokens):
        if token.type in ("heading_open", "heading_close") and has_h1:
            token.tag = f"h{min(6, int(token.tag[1:]) + 1)}"
        if token.type == "heading_open":
            heading = inline_text(tokens[index + 1])
            base = heading_id(heading)
            count = used_ids[base]
            ident = f"{base}-{count}" if count else base
            used_ids[base] += 1
            token.attrSet("id", ident)
            if token.tag == "h2":
                sections.append((current_title, current_id, tokens[start:index]))
                current_title, current_id, start = heading, ident, index
                headings.append((ident, heading))
    sections.append((current_title, current_id, tokens[start:]))
    for token in walk_tokens(tokens):
        if token.type == "link_open":
            rewrite_link(note, token, "href")
        elif token.type == "image":
            rewrite_link(note, token, "src")
            token.attrSet("loading", "lazy")
            token.attrSet("decoding", "async")

    body, search = [], []
    for heading, ident, section in sections:
        html = engine.renderer.render(section, engine.options, note.env)
        body.append(html)
        text = plain_text(html)
        if text:
            search.append({"book": "原始笔记 · " + note.title, "section": heading,
                           "url": note.url + ("#" + quote(ident) if ident else ""), "text": text})
    contents = "".join(f'<a href="#{escape(ident)}">{escape(label)}</a>' for ident, label in headings)
    menu = (f'<nav class="compact-navigation" aria-label="原笔记目录"><details class="page-menu"><summary>本页小节</summary>'
            f'<nav class="toc" aria-label="跳至小节">{contents}</nav></details></nav>') if contents else ""
    metadata = (f'<div class="article-meta"><dl><div><dt>原始笔记</dt><dd><a href="sources.html#{category_id(note.category)}">'
                f'{escape(note.category)}</a></dd></div><div><dt>来源</dt><dd><a href="{escape(source_url)}">GitHub 原稿</a></dd></div></dl>{menu}</div>')
    article = "".join(body).replace("<table>", '<div class="reading-table" tabindex="0" role="region" aria-label="原笔记表格"><table>')
    article = article.replace("</table>", "</table></div>")
    content = (f'<div class="reader-grid"><main id="main" class="article-main"><header class="article-head">'
               f'<h1>{escape(note.title)}</h1>{metadata}</header><article class="prose">{article}</article></main></div>')
    return layout(note.title, content, "reading original-note"), search

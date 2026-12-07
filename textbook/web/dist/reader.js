(() => {
  "use strict";
  const isLocalFile = location.protocol === "file:";
  const edition = document.querySelector('meta[name="reader-edition"]')?.content;
  function editionLink(href) {
    if (isLocalFile || !edition || !/^[^/?#:]+\.html(?:#.*)?$/.test(href)) return href;
    return href.replace(/\.html(?=#|$)/, ".html?v=" + edition);
  }
  if (!isLocalFile) {
    document.querySelectorAll("a[href]").forEach(link => {
      const href = link.getAttribute("href");
      const versioned = editionLink(href);
      if (versioned !== href) link.setAttribute("href", versioned);
    });
    document.querySelectorAll("a[data-remote]").forEach(link => { link.href = link.dataset.remote; });
  }

  const hint = document.getElementById("matrix-hint");
  const rows = Array.from(document.querySelectorAll(".matrix-row"), row =>
    [...row.querySelectorAll("button[data-weight]")]
  ).filter(row => row.length);
  if (hint && rows.length) {
    const cells = rows.flat();
    function selectCell(selected) {
      for (const cell of cells) {
        const active = cell === selected;
        cell.tabIndex = active ? 0 : -1;
        cell.setAttribute("aria-pressed", String(active));
      }
      hint.textContent = selected.dataset.weight;
    }
    selectCell(cells.find(cell => cell.getAttribute("aria-pressed") === "true") || cells[0]);
    rows.forEach((row, r) => row.forEach((cell, c) => {
      cell.addEventListener("click", () => selectCell(cell));
      cell.addEventListener("keydown", event => {
        let next;
        switch (event.key) {
          case "ArrowLeft": next = row[Math.max(0, c - 1)]; break;
          case "ArrowRight": next = row[Math.min(row.length - 1, c + 1)]; break;
          case "ArrowUp":
          case "ArrowDown": {
            const targetRow = rows[event.key === "ArrowUp" ? r - 1 : r + 1] || row;
            next = targetRow[Math.min(c, targetRow.length - 1)];
            break;
          }
          case "Home": next = row[0]; break;
          case "End": next = row[row.length - 1]; break;
          default: return;
        }
        event.preventDefault();
        selectCell(next);
        next.focus();
      });
    }));
  }

  document.querySelectorAll(".prose pre > code").forEach(code => {
    const block = code.parentElement;
    const group = document.createElement("div");
    group.className = "code-block";
    const toolbar = document.createElement("div");
    toolbar.className = "code-toolbar";
    const language = document.createElement("span");
    language.textContent = code.dataset.language || "代码";
    const copy = document.createElement("button");
    copy.type = "button";
    copy.textContent = "复制代码";
    copy.addEventListener("click", async () => {
      try {
        await navigator.clipboard.writeText(code.textContent);
        copy.textContent = "已复制";
      } catch {
        const selection = window.getSelection();
        const range = document.createRange();
        range.selectNodeContents(code);
        selection.removeAllRanges();
        selection.addRange(range);
        copy.textContent = "已选中，可手动复制";
      }
      setTimeout(() => { copy.textContent = "复制代码"; }, 2000);
    });
    toolbar.append(language,copy);
    block.before(group);
    group.append(toolbar,block);
  });

  const article = document.querySelector(".article-main .prose");
  if (article) {
    const headings = [...article.querySelectorAll("h2[id]")];
    const nav = [...document.querySelectorAll(".toc a[href^='#'], .page-menu a[href^='#']")];
    const mast = document.querySelector(".mast");
    const bar = document.querySelector(".reading-progress > span");
    let current;
    let frame = 0;

    function sectionForHash() {
      let id;
      try { id = decodeURIComponent(location.hash.slice(1)); } catch { return null; }
      return document.getElementById(id);
    }
    let anchor = sectionForHash();

    function updateReadingPosition() {
      frame = 0;
      const viewport = document.documentElement.clientHeight;
      const above = Math.max(0, mast?.getBoundingClientRect().bottom || 0);
      const rect = article.getBoundingClientRect();
      if (bar) {
        const travel = rect.height - (viewport - above);
        const fraction = travel > 0 ? Math.max(0, Math.min(1, (above - rect.top) / travel)) : Number(rect.bottom <= viewport);
        bar.style.transform = "scaleX(" + fraction + ")";
        if (bar.parentElement.getAttribute("role") === "progressbar") {
          bar.parentElement.setAttribute("aria-valuenow", String(Math.round(fraction * 100)));
        }
      }
      if (!headings.length) return;
      const inset = parseFloat(getComputedStyle(document.documentElement).scrollPaddingTop) || 0;
      const line = Math.max(above + 8, inset + 2);
      let active = headings[0];
      // Read the section that covers the top of the viewport, including its long paragraphs.
      for (const heading of headings) {
        if (heading.getBoundingClientRect().top > line) break;
        active = heading;
      }
      if (window.scrollY > 0 && rect.bottom <= viewport + 1) active = headings[headings.length - 1];
      // Near the end, the browser may run out of scroll before a deep link reaches the top.
      if (anchor && article.contains(anchor)) {
        const top = anchor.getBoundingClientRect().top;
        const margin = parseFloat(getComputedStyle(anchor).scrollMarginTop) || 0;
        const atPageEnd = window.scrollY + viewport >= document.documentElement.scrollHeight - 2;
        if (Math.abs(top - inset - margin) <= 3 || (atPageEnd && top >= 0 && top < viewport)) {
          for (const heading of headings) {
            if (heading !== anchor && !(heading.compareDocumentPosition(anchor) & Node.DOCUMENT_POSITION_FOLLOWING)) break;
            active = heading;
          }
        } else {
          anchor = null;
        }
      }
      if (active === current) return;
      current = active;
      for (const link of nav) {
        if (decodeURIComponent(link.hash.slice(1)) === active.id) link.setAttribute("aria-current", "location");
        else link.removeAttribute("aria-current");
      }
    }
    function scheduleReadingPosition() {
      if (!frame) frame = requestAnimationFrame(updateReadingPosition);
    }
    function syncLocation() {
      anchor = sectionForHash();
      scheduleReadingPosition();
    }
    window.addEventListener("hashchange", syncLocation);
    window.addEventListener("pageshow", syncLocation);
    window.addEventListener("scroll", scheduleReadingPosition, {passive: true});
    window.addEventListener("resize", scheduleReadingPosition);
    if ("ResizeObserver" in window) new ResizeObserver(scheduleReadingPosition).observe(article);
    scheduleReadingPosition();
  }

  const dialog = document.getElementById("search");
  const field = dialog.querySelector("input");
  const status = dialog.querySelector(".search-status");
  const results = dialog.querySelector(".results");
  const suggestions = dialog.querySelector(".search-suggestions");
  const triggers = [...document.querySelectorAll(".search-open")];
  const data = window.MICROCORTEX_INDEX || [];
  const entries = data.map(item => ({
    ...item,
    titleKey: (item.book + " " + item.section).toLocaleLowerCase(),
    bodyKey: item.text.toLocaleLowerCase(),
  }));
  let timer;
  let returnFocus;

  function highlightText(node, text, terms) {
    const escaped = terms.map(term => term.replace(/[.*+?^${}()|[\]\\]/g, "\\$&"));
    const expression = new RegExp("(" + escaped.join("|") + ")", "giu");
    let cursor = 0;
    for (const match of text.matchAll(expression)) {
      node.append(text.slice(cursor,match.index));
      const mark = document.createElement("mark");
      mark.textContent = match[0];
      node.append(mark);
      cursor = match.index + match[0].length;
    }
    node.append(text.slice(cursor));
  }

  function render(limit = 32) {
    const terms = [...new Set(field.value.trim().toLocaleLowerCase().split(/\s+/u).filter(Boolean))];
    if (suggestions) suggestions.hidden = terms.length > 0;
    results.replaceChildren();
    if (!terms.length) {
      status.textContent = "可搜索教材章节、原始笔记和实验源码。";
      return;
    }
    const matches = [];
    for (const entry of entries) {
      let score = 0;
      let position = -1;
      let complete = true;
      for (const term of terms) {
        const at = entry.bodyKey.indexOf(term);
        const titleMatch = entry.titleKey.includes(term);
        if (at < 0 && !titleMatch) { complete = false; break; }
        score += (titleMatch ? 8 : 0) + (at >= 0 ? 2 : 0);
        if (at >= 0 && (position === -1 || position > at)) position = at;
      }
      if (complete) matches.push({entry, score, position});
    }
    matches.sort((a,b) => b.score - a.score);
    status.textContent = matches.length === 0 ? "没有找到匹配内容。可以缩短关键词，或尝试英文术语。" :
      matches.length > limit ? `找到 ${matches.length} 处匹配，显示前 ${limit} 处。` : `找到 ${matches.length} 处匹配。`;
    for (const {entry,position} of matches.slice(0,limit)) {
      const link = document.createElement("a");
      link.href = editionLink(entry.url);
      const book = document.createElement("small");
      book.textContent = entry.book;
      const title = document.createElement("strong");
      highlightText(title, entry.section, terms);
      const snippet = document.createElement("span");
      const from = Math.max(0, position-23);
      highlightText(snippet, (from ? "…" : "")+entry.text.slice(from, from+100)+(entry.text.length > from+100 ? "…" : ""), terms);
      link.append(book,title,snippet);
      results.append(link);
    }
    if (matches.length > limit) {
      const more = document.createElement("button");
      more.type = "button";
      more.className = "quiet";
      more.textContent = "显示更多结果";
      more.addEventListener("click", () => {
        render(limit + 32);
        results.querySelectorAll("a")[limit]?.focus();
      });
      results.append(more);
    }
  }
  function open(trigger) {
    if (!dialog.open) {
      returnFocus = trigger;
      dialog.showModal();
    }
    render(); field.focus(); field.select();
  }
  triggers.forEach(trigger => trigger.addEventListener("click", () => open(trigger)));
  suggestions?.addEventListener("click", event => {
    const button = event.target.closest("button[data-query]");
    if (!button) return;
    clearTimeout(timer);
    field.value = button.dataset.query;
    render();
    field.focus();
  });
  dialog.addEventListener("close", () => {
    if (dialog.open) return;
    if (returnFocus?.getClientRects().length) returnFocus.focus({preventScroll: true});
    else triggers.find(trigger => trigger.getClientRects().length)?.focus({preventScroll: true});
    returnFocus = null;
  });
  dialog.querySelector(".close-search").addEventListener("click", () => dialog.close());
  dialog.addEventListener("keydown", event => {
    if (event.key === "Escape" && !event.isComposing) {
      event.preventDefault();
      dialog.close();
    }
  });
  dialog.addEventListener("click", event => {
    if (event.target !== dialog) return;
    const rect = dialog.getBoundingClientRect();
    if (event.clientX < rect.left || event.clientX > rect.right || event.clientY < rect.top || event.clientY > rect.bottom) dialog.close();
  });
  results.addEventListener("click", event => { if (event.target.closest("a")) dialog.close(); });
  field.addEventListener("input", () => { clearTimeout(timer); timer = setTimeout(render,75); });
  document.addEventListener("keydown", event => {
    if (event.defaultPrevented || event.isComposing || event.metaKey || event.ctrlKey || event.altKey || event.key !== "/" || event.target.matches("input, textarea, [contenteditable]")) return;
    const previous = document.activeElement;
    const visibleTrigger = triggers.find(trigger => trigger.getClientRects().length);
    event.preventDefault(); open(previous === document.body ? visibleTrigger : previous);
  });

  const menu = document.querySelector("details.mobile-nav");
  if (menu) {
    document.addEventListener("click", event => {
      if (!menu.open || dialog.open || dialog.contains(event.target)) return;
      if (!menu.contains(event.target) || event.target.closest("a")) menu.open = false;
    });
    document.addEventListener("keydown", event => {
      if (!menu.open || dialog.open || event.defaultPrevented || event.key !== "Escape") return;
      event.preventDefault();
      menu.open = false;
      menu.querySelector("summary").focus();
    });
  }
})();

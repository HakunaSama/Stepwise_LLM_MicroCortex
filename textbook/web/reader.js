(() => {
  "use strict";
  const isLocalFile = location.protocol === "file:";
  if (!isLocalFile) {
    document.querySelectorAll("a[data-remote]").forEach(link => { link.href = link.dataset.remote; });
  }

  const hint = document.getElementById("matrix-hint");
  document.querySelectorAll("[data-weight]").forEach(cell => {
    cell.addEventListener("click", () => { hint.textContent = cell.dataset.weight; });
  });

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

  const nav = [...document.querySelectorAll(".toc a")];
  if (nav.length && "IntersectionObserver" in window) {
    const observer = new IntersectionObserver(entries => {
      for (const entry of entries) {
        if (!entry.isIntersecting) continue;
        nav.forEach(link => {
          if (decodeURIComponent(link.hash.slice(1)) === entry.target.id) link.setAttribute("aria-current", "location");
          else link.removeAttribute("aria-current");
        });
      }
    }, {rootMargin: "-12% 0px -64% 0px"});
    document.querySelectorAll(".prose h2").forEach(heading => observer.observe(heading));
  }

  const dialog = document.getElementById("search");
  const field = dialog.querySelector("input");
  const status = dialog.querySelector(".search-status");
  const results = dialog.querySelector(".results");
  const data = window.MICROCORTEX_INDEX || [];
  const entries = data.map(item => ({
    ...item,
    titleKey: (item.book + " " + item.section).toLocaleLowerCase(),
    bodyKey: item.text.toLocaleLowerCase(),
  }));
  let timer;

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
    results.replaceChildren();
    if (!terms.length) {
      status.textContent = "可搜索章节正文、资料索引和实验源码。";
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
      link.href = entry.url;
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
  function open() {
    if (!dialog.open) dialog.showModal();
    render(); field.focus(); field.select();
  }
  document.querySelector(".search-open").addEventListener("click", open);
  dialog.querySelector(".close-search").addEventListener("click", () => dialog.close());
  dialog.addEventListener("click", event => {
    if (event.target !== dialog) return;
    const rect = dialog.getBoundingClientRect();
    if (event.clientX < rect.left || event.clientX > rect.right || event.clientY < rect.top || event.clientY > rect.bottom) dialog.close();
  });
  results.addEventListener("click", event => { if (event.target.closest("a")) dialog.close(); });
  field.addEventListener("input", () => { clearTimeout(timer); timer = setTimeout(render,75); });
  document.addEventListener("keydown", event => {
    if (event.defaultPrevented || event.isComposing || event.metaKey || event.ctrlKey || event.altKey || event.key !== "/" || event.target.matches("input, textarea, [contenteditable]")) return;
    event.preventDefault(); open();
  });
})();

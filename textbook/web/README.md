# MicroCortex 离线阅读器

双击 `dist/index.html` 即可阅读。也可单独下载 `microcortex-offline.zip`，解压后打开其中的 `index.html`。教材正文、实验源码、可下载的实验压缩包和全文索引都在 `dist/` 里。打开「搜索全书」或按 `/`，可检索到具体小节。首页的因果注意力图支持点击和键盘操作。

完整仓库的本地阅读模式会打开原始笔记和代码文件。在独立网页压缩包中或将 `dist/` 部署到静态服务器后，原始资料链接会打开 GitHub 上对应的 `master` 文件。论文、外部文档和 GitHub 原始资料链接需要网络。

## 从教材源文件重建

在仓库根目录执行以下命令。构建使用 Python 3.10 或更高版本，阅读成品只需现代浏览器。

```sh
python3 -m venv .venv-reader
.venv-reader/bin/python -m pip install -r textbook/web/requirements.txt
.venv-reader/bin/python textbook/web/build.py
```

Windows 可将上述 `.venv-reader/bin/python` 换成 `.venv-reader\Scripts\python.exe`。章节来自 `textbook/chapters/`，分组和顺序来自 `textbook/catalog.json`，实验来自 `textbook/labs/`，两个附录来自 `textbook/GUIDE.md` 与 `textbook/SOURCES.md`。在源文件中使用相对路径链接章节、实验与原仓库内容。将整个 `dist/` 放在同一目录，可直接部署到任意静态服务器的子路径。

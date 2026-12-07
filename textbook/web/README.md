# MicroCortex 离线阅读器

[在线阅读教材](https://hakunasama.github.io/Stepwise_LLM_MicroCortex/)

双击 `dist/index.html` 即可阅读。也可单独下载 `microcortex-offline.zip`，解压后打开其中的 `index.html`。教材正文、实验源码、实验压缩包和全文索引都在 `dist/` 里。

- 首页的因果注意力矩阵可以直接操作。点一个格子，或在格子上用方向键移动，就能读出这两个词之间的注意力权重。
- 在章节页用「本页小节」跳到指定段落，点标题旁的「配套实验」可查看源码和下载脚本。手机上点「全书目录」可以换章。
- 打开「搜索全书」或按 `/`，输入术语或点选常用词，就能定位到对应的小节和实验。

在完整仓库里双击网页，原始笔记和代码链接会打开工作区的对应文件。独立网页包和托管页面引用固定提交中的原始资料，本版使用包含新资料目录和工程说明的提交 `537544137e5d02123a449c6b12ec383bbea13244`。以后仓库调整目录，这一版教材仍可按固定版本追溯原文。论文、外部文档和 GitHub 原始资料链接需要网络。

## 从教材源文件重建

在仓库根目录执行以下命令。构建使用 Python 3.10 或更高版本，阅读成品只需现代浏览器。

```sh
python3 -m venv .venv-reader
.venv-reader/bin/python -m pip install -r textbook/web/requirements.txt
.venv-reader/bin/python textbook/web/build.py
```

Windows 可将上述 `.venv-reader/bin/python` 换成 `.venv-reader\Scripts\python.exe`。章节来自 `textbook/chapters/`，分组和顺序来自 `textbook/catalog.json`，实验来自 `textbook/labs/`，两个附录来自 `textbook/GUIDE.md` 与 `textbook/SOURCES.md`。在源文件中使用相对路径链接章节、实验与原仓库内容。将整个 `dist/` 放在同一目录，可直接部署到任意静态服务器的子路径。

## 原始资料更新后怎样出新版

先把新资料或移动后的目录提交并推送到教材的 GitHub 仓库，保留包含该提交的分支或标签。将章节里的相对路径同步到新位置，构建时用 `--source-commit` 指定这次资料更新的完整提交 SHA。例如，显式复现本版使用的资料链接可以执行以下命令。

```sh
.venv-reader/bin/python textbook/web/build.py --source-commit 537544137e5d02123a449c6b12ec383bbea13244
```

构建器会检查本地链接目标。Git 检出包含指定提交时，它还会核对提交树中的路径和文件类型。使用浅克隆切换到其他资料提交时，可先执行 `git fetch origin <完整提交 SHA>`。下载源码 ZIP 重建时只核对工作区路径。要让新版的普通构建也固定到新资料，请同步更新 `build.py` 的 `DEFAULT_SOURCE_COMMIT` 和本页的提交号。

构建产物包括目录 `dist/` 与独立包 `microcortex-offline.zip`。在独立包中打开「资料索引」可检查目标地址的提交号。从「实验手册」下载 `labs.zip` 并解压后，可在解压根目录运行 `python textbook/labs/14-capstone.py`。程序会读取包内的 `projects/MicroCortex/model/model_microcortex.py`。

## 更新在线版

GitHub Pages 从 `gh-pages` 分支根目录发布。重建的 `textbook/web/dist/` 已提交到 `master` 后，在最新的 `master` 分支上运行以下命令，把同一份网页更新到在线地址。

```sh
git subtree push --prefix=textbook/web/dist origin gh-pages
```
